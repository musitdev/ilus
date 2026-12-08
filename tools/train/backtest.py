#!/usr/bin/env python3
"""Backtest a trained run with thresholds by rank (spec F16).

The models predict low probabilities (a weak signal): absolute thresholds
make them trade almost never. Here a model acts when its prediction is in
the top q % of its own predictions on the validation months of the asset:
open when p_open_buy / p_open_sell is in the top q_open %, close a long /
short when p_close_long / p_close_short is in the top q_close %. The pair
(q_open, q_close) is chosen on the validation months (best mean gain), then
used on the test months.

  python backtest.py --run runs/market
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

import train as t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="directory written by train.py")
    p.add_argument("--data", default=None, help="dataset (default: the one of the run)")
    p.add_argument("--open-tops", default="0.5,1,2,3,5,10", help="q_open values (%%)")
    p.add_argument("--close-tops", default="2,5,10,20,30", help="q_close values (%%)")
    p.add_argument("--min-gain", type=float, default=None, help="minimum predicted gain (%%)")
    p.add_argument("--stop", type=float, default=None, help="stop-loss %% (default: the run's, else 3)")
    p.add_argument("--assets", default=None, help="assets (default: the run's)")
    p.add_argument("--val", default=None, help="validation months FIRST:LAST (default: the run's)")
    p.add_argument("--test", default=None, help="test months FIRST:LAST (default: the run's)")
    p.add_argument("--threads", type=int, default=16)
    b = p.parse_args()

    import torch

    torch.set_num_threads(b.threads)
    with open(os.path.join(b.run, "report.json")) as f:
        rep = json.load(f)
    a = argparse.Namespace(**rep["args"])
    if b.min_gain is not None:
        a.min_gain = b.min_gain
    a.stop = b.stop if b.stop is not None else getattr(a, "stop", 3.0)
    splits = {k: tuple(v) for k, v in rep["splits"].items()}
    if b.val:
        splits["val"] = tuple(b.val.split(":"))
    if b.test:
        splits["test"] = tuple(b.test.split(":"))
    if b.assets:
        a.assets = b.assets
    in_split = lambda m, k: splits[k][0] <= m <= splits[k][1]
    cols = rep["inputs"]
    nz = np.load(os.path.join(b.run, "norm.npz"))
    norm = t.Norm(nz["mean"], nz["std"])

    market = t.market_series(t.load(b.data or a.data, a.assets.split(",")))
    mx = {s: norm(df[cols].to_numpy(np.float32)) for s, df in market.items()}
    preds = {}
    if os.path.exists(os.path.join(b.run, "tcn.pt")):
        model = t.build_tcn(len(cols), a.channels, a.levels, a.dropout)
        model.load_state_dict(torch.load(os.path.join(b.run, "tcn.pt")))
        model.eval()
        preds["tcn"] = {}
        for s, arr in mx.items():
            padded = np.concatenate([np.repeat(arr[:1], a.window - 1, 0), arr])
            out = []
            with torch.no_grad():
                for k in range(0, len(arr), 4096):
                    xb = t.windows(padded, range(k + a.window - 1, min(k + 4096, len(arr)) + a.window - 1), a.window)
                    logits, gains = model(torch.from_numpy(xb))
                    out.append(np.concatenate([torch.sigmoid(logits).numpy(), gains.numpy() * a.gain_scale], 1))
            preds["tcn"][s] = np.concatenate(out)
    files = sorted(glob.glob(os.path.join(b.run, "lightgbm_*.txt")))
    if files:
        import lightgbm as lgb

        m = {os.path.basename(f)[9:-4]: lgb.Booster(model_file=f) for f in files}
        preds["lightgbm"] = {s: np.stack([np.clip(m[n].predict(arr), 0, 1) if n in t.RAMPS else m[n].predict(arr)
                                          for n in t.RAMPS + t.GAINS], 1) for s, arr in mx.items()}
    if not preds:
        sys.exit("no model in the run")

    sel = {k: {s: df["month"].map(lambda mo: in_split(mo, k)).to_numpy() for s, df in market.items()} for k in splits}
    prices = {s: df[["open", "high", "low", "close"]].to_numpy() for s, df in market.items()}

    def thresholds(pr_val, q):
        """Per ramp column: the value above which the top q % of the
        validation predictions lie."""
        return np.percentile(pr_val[:, :4], 100.0 - q, axis=0)

    def run(name, split, qo, qc):
        res = {}
        for s in market:
            if not sel[split][s].any() or not sel["val"][s].any():
                continue
            pr = preds[name][s]
            to, tc = thresholds(pr[sel["val"][s]], qo), thresholds(pr[sel["val"][s]], qc)
            # Rescale: column j acts above its own threshold -> compare with 1.
            scaled = pr[sel[split][s]].copy()
            scaled[:, 0:2] = scaled[:, 0:2] / np.maximum(to[0:2], 1e-9)
            scaled[:, 2:4] = scaled[:, 2:4] / np.maximum(tc[2:4], 1e-9)
            res[s] = t.backtest(scaled, prices[s][sel[split][s]], a, 1.0, 1.0)
        return res

    q_open = [float(x) for x in b.open_tops.split(",")]
    q_close = [float(x) for x in b.close_tops.split(",")]
    out = {"chosen": {}, "validation": {}, "test": {}}
    for name in preds:
        grid = {(qo, qc): run(name, "val", qo, qc) for qo in q_open for qc in q_close}
        mean = {k: float(np.mean([g for g, _ in v.values()])) for k, v in grid.items() if v}
        best = max(mean, key=mean.get)
        out["chosen"][name] = {"top_open_pct": best[0], "top_close_pct": best[1], "validation_mean_gain": mean[best]}
        out["validation"][name] = {f"{o}/{c}": g for (o, c), g in mean.items()}
        out["test"][name] = {s: {"gain": g, "positions": n} for s, (g, n) in run(name, "test", *best).items()}
        print(f"{name}: top {best[0]} % to open, top {best[1]} % to close, chosen on validation "
              f"(mean gain {mean[best]:+.1f} %)", file=sys.stderr)
        for (qo, qc), g in sorted(mean.items()):
            if qc == best[1]:
                print(f"   validation open top {qo:>4} %: mean gain {g:+7.1f} %", file=sys.stderr)
    print(f"\nstop-loss {a.stop} %, leverage {a.leverage}, fee {a.fee} %")
    print(f"\n{'asset':<6} {'buy&hold':>9} {'random mean':>12} {'random best':>12} "
          + " ".join(f"{n + ' (pos)':>16}" for n in preds), file=sys.stderr)
    means = {n: [] for n in preds}
    for s in market:
        if not sel["test"][s].any():
            continue
        px = prices[s][sel["test"][s]]
        c = px[:, 3]
        rnd = [t.random_trader(px, a, seed)[0] for seed in range(50)]
        cells = []
        for n in preds:
            r = out["test"][n].get(s)
            cells.append(f"{r['gain']:+9.1f}% ({r['positions']:>3})" if r else f"{'-':>16}")
            if r:
                means[n].append(r["gain"])
        print(f"{s:<6} {(c[-1] / c[0] - 1) * 100 * a.leverage:+8.1f}% {np.mean(rnd):+11.1f}% {np.max(rnd):+11.1f}% "
              + " ".join(cells), file=sys.stderr)
    print("mean   " + " " * 35 + " ".join(f"{np.mean(v):+9.1f}%      " for v in means.values()), file=sys.stderr)
    with open(os.path.join(b.run, "backtest_rank.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
