#!/usr/bin/env python3
"""Train the trading network on the agents' features (spec F16).

Data: the files written by export_months (spec F15), one directory per
asset: DATA/<ASSET>/YYYY-MM_features.csv (inputs + targets, one row per
candle and agent) and DATA/<ASSET>/YYYY-MM.csv (labelled candles: the close
price, for the backtest).

**Market-only model**: the position inputs (pos_*) are not given to the
models. They learn when the market suits opening a long / a short and
closing a long / a short (the agents' ramps), whatever trade is open; the
decision uses the model's own position outside the network. Training and
trading then see the same inputs.

Steps:
  1. chronological split by month (--train / --val / --test), every asset
     and agent; the months of an (asset, agent) series are joined in time
     order (a window may read the end of the previous month);
  2. normalisation of the inputs with the mean / std of the training rows
     (clipped to +-5);
  3. baseline: LightGBM, one model per target, on the current candle;
  4. TCN (PyTorch): a window of the last W candles -> 4 ramps (sigmoid) and
     2 gains; loss = weighted soft BCE on the ramps + masked Huber on the
     gains, each candle weighted by the gain of its agent trade;
  5. evaluation on the test months: target errors, detection of the actions
     (peaks), gain heads, and a backtest per asset with the model's own
     position: flat -> open when an open ramp exceeds the open threshold and
     the predicted gain exceeds --min-gain; long (short) -> close when
     p_close_long (p_close_short) exceeds the close threshold. The two
     thresholds are chosen on the validation months;
  6. the models (tcn.pt, lightgbm_<target>.txt), the normalisation and a
     JSON report in --out (backtest.py reuses them).

  python train.py --data ../../data/dataset-2024 --out runs/market
"""

import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd

TARGETS = ["p_open_buy", "p_open_sell", "p_close_long", "p_close_short",
           "gain_long", "gain_short", "gain_mask", "weight"]
RAMPS = TARGETS[:4]
GAINS = TARGETS[4:6]
MASK, WEIGHT = 6, 7
POS = ["pos_flat", "pos_long", "pos_short", "pos_pnl", "pos_age"]


# ---------------------------------------------------------------- data


def load(data_dir, assets):
    """Per (asset, agent): one DataFrame of every month (time order) with the
    close. Without an `agent` column (one agent per month), agent 0."""
    out = {}
    for asset in assets:
        files = sorted(glob.glob(os.path.join(data_dir, asset, "*_features.csv")))
        if not files:
            print(f"  {asset}: no features, skipped", file=sys.stderr)
            continue
        parts = []
        for f in files:
            month = os.path.basename(f)[:7]
            df = pd.read_csv(f)
            if df.empty:
                continue
            if "agent" not in df.columns:
                df["agent"] = 0
            prices = pd.read_csv(os.path.join(data_dir, asset, f"{month}.csv"),
                                 usecols=["open_time_ms", "open", "high", "low", "close"])
            df = df.merge(prices, left_on="time_ms", right_on="open_time_ms", how="left").drop(columns="open_time_ms")
            df["month"] = month
            parts.append(df)
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)
        for agent, g in df.groupby("agent"):
            out[f"{asset}#{int(agent)}"] = g.drop(columns="agent").sort_values("time_ms").reset_index(drop=True)
    return out


def market_series(data):
    """Per asset: the candles of every month once (inputs and closes are the
    same for every agent; the targets of the lowest agent present)."""
    out = {}
    for asset in sorted({k.split("#")[0] for k in data}):
        keys = sorted((k for k in data if k.startswith(asset + "#")), key=lambda k: int(k.split("#")[1]))
        months, parts = set(), []
        for k in keys:
            df = data[k]
            new = df[~df["month"].isin(months)]
            months |= set(new["month"])
            parts.append(new)
        out[asset] = pd.concat(parts).sort_values("time_ms").reset_index(drop=True)
    return out


class Norm:
    """Mean / std of the training rows; clipped to +-5 standard deviations."""

    def __init__(self, mean, std):
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)

    @staticmethod
    def fit(x):
        std = x.std(axis=0)
        return Norm(x.mean(axis=0), np.where(std > 1e-9, std, 1.0))

    def __call__(self, x):
        return np.clip((x - self.mean) / self.std, -5, 5).astype(np.float32)


# ---------------------------------------------------------------- models


def build_tcn(n_in, channels, levels, dropout):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, c_in, c_out, dilation):
            super().__init__()
            self.pad = 2 * dilation  # causal: kernel 3
            self.c1 = nn.Conv1d(c_in, c_out, 3, dilation=dilation)
            self.c2 = nn.Conv1d(c_out, c_out, 3, dilation=dilation)
            self.drop = nn.Dropout(dropout)
            self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

        def forward(self, x):
            y = self.drop(torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0)))))
            y = self.drop(torch.relu(self.c2(nn.functional.pad(y, (self.pad, 0)))))
            return torch.relu(y + self.skip(x))

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            blocks, c = [], n_in
            for i in range(levels):
                blocks.append(Block(c, channels, 2**i))
                c = channels
            self.net = nn.Sequential(*blocks)
            self.ramps = nn.Linear(channels, len(RAMPS))
            self.gains = nn.Linear(channels, len(GAINS))

        def forward(self, x):  # x: (batch, window, inputs)
            h = self.net(x.transpose(1, 2))[:, :, -1]
            return self.ramps(h), self.gains(h)  # ramp logits, gains

    return TCN()


def windows(arr, idx, w):
    """(len(idx), w, inputs): the w rows ending at each index."""
    return np.stack([arr[i - w + 1 : i + 1] for i in idx])


def train_tcn(x, y, n_in, train_idx, val_idx, a):
    import torch

    torch.manual_seed(a.seed)
    model = build_tcn(n_in, a.channels, a.levels, a.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    def batch(samples):
        xb = np.stack([x[s][i - a.window + 1 : i + 1] for s, i in samples])
        yb = np.stack([y[s][i] for s, i in samples])
        return torch.from_numpy(xb), torch.from_numpy(yb.astype(np.float32))

    def loss_of(xb, yb):
        logits, gains = model(xb)
        ramps, g, mask, weight = yb[:, 0:4], yb[:, 4:6] / a.gain_scale, yb[:, MASK], yb[:, WEIGHT]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, ramps, reduction="none").mean(1)
        hub = torch.nn.functional.huber_loss(gains, g, reduction="none", delta=1.0).mean(1) * mask
        return ((bce + a.gain_weight * hub) * weight).sum() / weight.sum()

    best, best_state, bad = math.inf, None, 0
    for epoch in range(a.epochs):
        model.train()
        random.Random(a.seed + epoch).shuffle(train_idx)
        epoch_idx = train_idx[: a.epoch_samples] if a.epoch_samples else train_idx
        t0, total, n = time.time(), 0.0, 0
        for k in range(0, len(epoch_idx), a.batch):
            xb, yb = batch(epoch_idx[k : k + a.batch])
            opt.zero_grad()
            loss = loss_of(xb, yb)
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(xb), n + len(xb)
        model.eval()
        with torch.no_grad():
            vl, vn = 0.0, 0
            for k in range(0, len(val_idx), 4096):
                xb, yb = batch(val_idx[k : k + 4096])
                vl, vn = vl + loss_of(xb, yb).item() * len(xb), vn + len(xb)
        val = vl / max(vn, 1)
        print(f"  epoch {epoch + 1}: train {total / max(n, 1):.4f}  val {val:.4f}  ({time.time() - t0:.0f} s)", file=sys.stderr)
        if val < best - 1e-4:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


# ---------------------------------------------------------------- evaluation


def peaks_match(pred, true, thr, tol):
    """Actions (target == 1): recall = share with a prediction above thr in
    the tol candles *before or at* them (no credit for reacting late);
    precision = share of predicted onsets (crossing thr upward) followed by a
    true action within tol candles."""
    t_idx = np.flatnonzero(true >= 0.999)
    above = pred >= thr
    onsets = np.flatnonzero(above & ~np.concatenate([[False], above[:-1]]))
    rec = [bool(above[max(i - tol, 0) : i + 1].any()) for i in t_idx]
    prec = [bool(((t_idx >= i) & (t_idx <= i + tol)).any()) for i in onsets]
    return (float(np.mean(rec)) if rec else float("nan"), float(np.mean(prec)) if prec else float("nan"),
            int(len(t_idx)), int(len(onsets)))


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


def backtest(pred, prices, a, open_thr, close_thr):
    """Trade with the model's own position on precomputed predictions
    (columns: the 4 ramps, the 2 gains); prices: (open, high, low, close)
    per candle. The stop-loss (--stop %, 0: none) is checked on the high /
    low of each candle (filled at its level, or at the open on a gap), then
    the decision at the close. Price returns x leverage, fee per open /
    close. Returns (gain %, positions)."""
    equity, pos, entry, n_pos = 1.0, 0, 0.0, 0
    fee, stop = a.fee / 100.0, getattr(a, "stop", 0.0) / 100.0
    for i in range(len(prices)):
        o, h, l, c = prices[i]
        if pos and stop > 0:
            level = entry * (1 - stop) if pos == 1 else entry * (1 + stop)
            if (pos == 1 and l <= level) or (pos == -1 and h >= level):
                fill = min(level, o) if pos == 1 else max(level, o)
                equity *= max(1.0 + a.leverage * (fill / entry - 1.0) * pos - a.leverage * fee, 0.0)
                pos = 0
        p = pred[i]
        if pos == 0:
            side = 0
            if p[0] > open_thr and p[4] > a.min_gain and p[0] >= p[1]:
                side = 1
            elif p[1] > open_thr and p[5] > a.min_gain:
                side = -1
            if side:
                pos, entry, n_pos = side, c, n_pos + 1
                equity *= 1.0 - a.leverage * fee
        elif (pos == 1 and p[2] > close_thr) or (pos == -1 and p[3] > close_thr):
            equity *= max(1.0 + a.leverage * (c / entry - 1.0) * pos - a.leverage * fee, 0.0)
            pos = 0
    if pos:
        equity *= max(1.0 + a.leverage * (prices[-1][3] / entry - 1.0) * pos, 0.0)
    return (equity - 1.0) * 100.0, n_pos


def random_trader(prices, a, seed):
    """Random entries (1/32 per candle, random side) and exits (1/32), with
    the same stop-loss and fees as the backtest."""
    rng = random.Random(seed)
    pred_open = [rng.random() < 1 / 32 for _ in range(len(prices))]
    side = [rng.choice([1, -1]) for _ in range(len(prices))]
    close = [rng.random() < 1 / 32 for _ in range(len(prices))]
    pred = np.array([[float(pred_open[i] and side[i] == 1), float(pred_open[i] and side[i] == -1),
                      float(close[i]), float(close[i]), 1.0, 1.0] for i in range(len(prices))])
    return backtest(pred, prices, argparse.Namespace(**{**vars(a), "min_gain": 0.0}), 0.5, 0.5)


# ---------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="../../data/dataset-2024")
    p.add_argument("--assets", default="SOL,BTC,NEAR,SUI,XLM,ETH,AVAX")
    p.add_argument("--train", default="2024-01:2024-09", help="first:last month")
    p.add_argument("--val", default="2024-10:2024-10")
    p.add_argument("--test", default="2024-11:2024-12")
    p.add_argument("--out", default="runs/latest")
    p.add_argument("--drop-inputs", default="", help="more inputs not given to the models (the pos_* are never given)")
    p.add_argument("--window", type=int, default=64, help="candles seen by the TCN")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--levels", type=int, default=5, help="TCN blocks (receptive field 2^(levels+2))")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--epoch-samples", type=int, default=400000, help="training windows per epoch (0: all)")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gain-scale", type=float, default=5.0, help="gains (%%) divided by this in the loss")
    p.add_argument("--gain-weight", type=float, default=0.5, help="weight of the gain loss")
    p.add_argument("--thresholds", default="0.2,0.3,0.4,0.5,0.6,0.7",
                   help="open and close thresholds tried on the validation months")
    p.add_argument("--min-gain", type=float, default=0.0, help="backtest: minimum predicted gain (%%)")
    p.add_argument("--leverage", type=float, default=2.0)
    p.add_argument("--stop", type=float, default=3.0, help="backtest stop-loss in %% of the entry (0: none)")
    p.add_argument("--fee", type=float, default=0.05, help="%% per open / close")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-tcn", action="store_true", help="only the LightGBM baseline")
    a = p.parse_args()

    import torch
    import lightgbm as lgb

    torch.set_num_threads(a.threads)
    random.seed(a.seed)
    np.random.seed(a.seed)
    rng_of = lambda s: (s.split(":")[0], s.split(":")[1])
    splits = {k: rng_of(v) for k, v in (("train", a.train), ("val", a.val), ("test", a.test))}
    in_split = lambda m, k: splits[k][0] <= m <= splits[k][1]

    data = load(a.data, a.assets.split(","))
    if not data:
        sys.exit("no data")
    drop = POS + [c for c in a.drop_inputs.split(",") if c]
    cols = [c for c in next(iter(data.values())).columns
            if c not in TARGETS + ["time_ms", "open", "high", "low", "close", "month"] + drop]
    raw = {s: df[cols].to_numpy(np.float32) for s, df in data.items()}
    y = {s: df[TARGETS].to_numpy(np.float32) for s, df in data.items()}
    rows = {k: [(s, i) for s, df in data.items() for i in np.flatnonzero(df["month"].map(lambda m: in_split(m, k)).to_numpy())]
            for k in splits}
    for k, r in rows.items():
        print(f"{k}: {len(r)} rows ({splits[k][0]} .. {splits[k][1]})", file=sys.stderr)
    train_rows = np.concatenate([raw[s][[i for t, i in rows["train"] if t == s]] for s in data])
    norm = Norm.fit(train_rows)
    x = {s: norm(raw[s]) for s in data}
    report = {"inputs": cols, "splits": splits, "args": vars(a), "rows": {k: len(v) for k, v in rows.items()}}

    def stack(k, arr):
        return np.concatenate([arr[s][[i for t, i in rows[k] if t == s]] for s in data])

    # ---- LightGBM baseline (current candle only)
    xtr, ytr, xte, yte = stack("train", x), stack("train", y), stack("test", x), stack("test", y)
    gbm, gbm_report = {}, {}
    for j, name in enumerate(RAMPS + GAINS):
        mask = ytr[:, MASK] > 0 if name in GAINS else np.ones(len(ytr), bool)
        params = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63,
                  "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8,
                  "verbose": -1, "seed": a.seed, "num_threads": a.threads}
        gbm[name] = lgb.train(params, lgb.Dataset(xtr[mask], ytr[mask, j], weight=ytr[mask, WEIGHT]), num_boost_round=300)
        tmask = yte[:, MASK] > 0 if name in GAINS else np.ones(len(yte), bool)
        pred = gbm[name].predict(xte[tmask])
        gbm_report[name] = {"mae": float(np.mean(np.abs(pred - yte[tmask, j]))), "corr": corr(pred, yte[tmask, j])}
        print(f"  LightGBM {name:<13} test MAE {gbm_report[name]['mae']:.4f}  corr {gbm_report[name]['corr']:.3f}", file=sys.stderr)
    report["lightgbm"] = gbm_report

    # ---- TCN
    model = None
    if not a.no_tcn:
        w = a.window
        ok = lambda k: [(s, i) for s, i in rows[k] if i >= w - 1]
        model = train_tcn(x, y, len(cols), ok("train"), ok("val"), a)
        model.eval()

    # ---- predictions on the market series of each asset (no position input:
    # computed once for every candle)
    market = market_series(data)
    mx = {s: norm(df[cols].to_numpy(np.float32)) for s, df in market.items()}
    preds = {"lightgbm": {}, "tcn": {}}
    for s, arr in mx.items():
        preds["lightgbm"][s] = np.stack([np.clip(gbm[n].predict(arr), 0, 1) if n in RAMPS else gbm[n].predict(arr)
                                         for n in RAMPS + GAINS], 1)
        if model is not None:
            out = []
            with torch.no_grad():
                padded = np.concatenate([np.repeat(arr[:1], a.window - 1, 0), arr])
                for k in range(0, len(arr), 4096):
                    xb = windows(padded, range(k + a.window - 1, min(k + 4096, len(arr)) + a.window - 1), a.window)
                    logits, gains = model(torch.from_numpy(xb))
                    out.append(np.concatenate([torch.sigmoid(logits).numpy(), gains.numpy() * a.gain_scale], 1))
            preds["tcn"][s] = np.concatenate(out)
    if model is None:
        del preds["tcn"]

    # ---- metrics on the test rows of the market series
    for name, by_asset in preds.items():
        rep = report.setdefault(name, {})
        sel = {s: market[s]["month"].map(lambda m: in_split(m, "test")).to_numpy() for s in market}
        pr = np.concatenate([by_asset[s][sel[s]] for s in market])
        yt = np.concatenate([market[s][TARGETS].to_numpy(np.float32)[sel[s]] for s in market])
        for j, tname in enumerate(RAMPS):
            rec, prec, n_true, n_pred = peaks_match(pr[:, j], yt[:, j], 0.5, 2)
            rep.setdefault(tname, {}).update({"corr_market": corr(pr[:, j], yt[:, j]), "recall": rec, "precision": prec,
                                              "actions": n_true, "predicted": n_pred})
            print(f"  {name:<8} {tname:<13} corr {corr(pr[:, j], yt[:, j]):.3f}  actions {n_true}: "
                  f"recall {rec:.2f}  precision {prec:.2f} ({n_pred} predicted)", file=sys.stderr)
        m = yt[:, MASK] > 0
        for j, tname in ((4, "gain_long"), (5, "gain_short")):
            rep.setdefault(tname, {}).update({"corr_market": corr(pr[m, j], yt[m, j]),
                                              "sign_accuracy": float(np.mean(np.sign(pr[m, j]) == np.sign(yt[m, j])))})
            print(f"  {name:<8} {tname:<13} corr {corr(pr[m, j], yt[m, j]):.3f}  sign accuracy "
                  f"{rep[tname]['sign_accuracy']:.2f}", file=sys.stderr)

    # ---- backtests: thresholds chosen on the validation months
    thresholds = [float(t) for t in a.thresholds.split(",")]

    def run(split, name, ot, ct):
        res = {}
        for s, df in market.items():
            sel = df["month"].map(lambda m: in_split(m, split)).to_numpy()
            if sel.any():
                res[s] = backtest(preds[name][s][sel], df[["open", "high", "low", "close"]].to_numpy()[sel], a, ot, ct)
        return res

    bt = {"chosen": {}, "validation": {}, "test": {}}
    for name in preds:
        grid = {(ot, ct): run("val", name, ot, ct) for ot in thresholds for ct in thresholds}
        mean = {k: float(np.mean([g for g, _ in v.values()])) for k, v in grid.items() if v}
        best = max(mean, key=mean.get)
        bt["chosen"][name] = {"open": best[0], "close": best[1], "validation_mean_gain": mean[best]}
        bt["validation"][name] = {f"{o}/{c}": g for (o, c), g in mean.items()}
        bt["test"][name] = run("test", name, *best)
        print(f"  {name}: thresholds open {best[0]} / close {best[1]} chosen on validation "
              f"(mean gain {mean[best]:+.1f}%)", file=sys.stderr)
    table = {}
    for s, df in market.items():
        sel = df["month"].map(lambda m: in_split(m, "test")).to_numpy()
        if not sel.any():
            continue
        closes = df["close"].to_numpy()[sel]
        rnd = [random_trader(df[["open", "high", "low", "close"]].to_numpy()[sel], a, seed) for seed in range(50)]
        line = {"buy_and_hold": float((closes[-1] / closes[0] - 1) * 100 * a.leverage),
                "random_mean": float(np.mean([g for g, _ in rnd])), "random_best": float(np.max([g for g, _ in rnd])),
                "random_positions": float(np.mean([n for _, n in rnd]))}
        for name in preds:
            g, n = bt["test"][name].get(s, (float("nan"), 0))
            line[name], line[f"{name}_positions"] = g, n
        table[s] = line
        print(f"  test {s:<5}: " + ", ".join(f"{k} {v:+.1f}{'' if 'positions' in k else '%'}" for k, v in line.items()),
              file=sys.stderr)
    bt["table"] = table
    report["backtest"] = bt

    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "norm.npz"), mean=norm.mean, std=norm.std, inputs=np.array(cols))
    if model is not None:
        torch.save(model.state_dict(), os.path.join(a.out, "tcn.pt"))
    for name, m in gbm.items():
        m.save_model(os.path.join(a.out, f"lightgbm_{name}.txt"))
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"report, model and normalisation in {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
