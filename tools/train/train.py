#!/usr/bin/env python3
"""Train the trading network on the agents' features (spec F16).

Data: the files written by export_months (spec F15), one directory per
asset: DATA/<ASSET>/YYYY-MM_features.csv (inputs + targets) and
DATA/<ASSET>/YYYY-MM.csv (labelled candles: the close price, for the
backtest). The months of an asset are joined in time order (a window may read
the end of the previous month: the inputs only use the past).

Steps:
  1. chronological split by month (--train / --val / --test), every asset;
  2. normalisation of the inputs with the mean / std of the training rows
     (clipped to +-5);
  3. baseline: LightGBM, one model per target, on the current candle;
  4. TCN (PyTorch): a window of the last W candles -> 3 ramps (sigmoid) and
     2 gains; loss = weighted soft BCE on the ramps + masked Huber on the
     gains, each candle weighted by the gain of its agent trade;
  5. evaluation on the test months: target errors, detection of the actions
     (peaks), gain heads, and a backtest where the model trades with its own
     position (the position inputs are recomputed), against buy and hold and
     random traders;
  6. the model, the normalisation and a JSON report in --out.

  python train.py --data ../../data/dataset-2024 --out runs/first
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

TARGETS = ["p_open_buy", "p_open_sell", "p_close", "gain_long", "gain_short", "gain_mask", "weight"]
RAMPS = ["p_open_buy", "p_open_sell", "p_close"]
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
            prices = pd.read_csv(os.path.join(data_dir, asset, f"{month}.csv"), usecols=["open_time_ms", "close"])
            df = df.merge(prices, left_on="time_ms", right_on="open_time_ms", how="left").drop(columns="open_time_ms")
            df["month"] = month
            parts.append(df)
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)
        for agent, g in df.groupby("agent"):
            out[f"{asset}#{int(agent)}"] = g.drop(columns="agent").sort_values("time_ms").reset_index(drop=True)
    return out


def inputs_of(df, drop):
    return [c for c in df.columns if c not in TARGETS + ["time_ms", "close", "month", "agent"] + drop]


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
            self.ramps = nn.Linear(channels, 3)
            self.gains = nn.Linear(channels, 2)

        def forward(self, x):  # x: (batch, window, inputs)
            h = self.net(x.transpose(1, 2))[:, :, -1]
            return self.ramps(h), self.gains(h)  # ramp logits, gains

    return TCN()


def windows(arr, idx, w):
    """(len(idx), w, inputs): the w rows ending at each index."""
    return np.stack([arr[i - w + 1 : i + 1] for i in idx])


def train_tcn(data, train_idx, val_idx, a):
    import torch

    torch.manual_seed(a.seed)
    model = build_tcn(data["n_in"], a.channels, a.levels, a.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)

    def batch(samples):
        x = np.concatenate([windows(data["x"][s], [i], a.window) for s, i in samples])
        y = np.stack([data["y"][s][i] for s, i in samples])
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))

    def loss_of(xb, yb):
        logits, gains = model(xb)
        ramps, glong, gshort, mask, weight = yb[:, 0:3], yb[:, 3], yb[:, 4], yb[:, 5], yb[:, 6]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, ramps, reduction="none").mean(1)
        # Gains in % scaled to ~1: Huber, only where a later close exists.
        g = torch.stack([glong, gshort], 1) / a.gain_scale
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
            for k in range(0, len(val_idx), 2048):
                xb, yb = batch(val_idx[k : k + 2048])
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
    """Recall / precision of the actions: true actions (target == 1) with a
    prediction above thr within tol candles; predicted onsets (crossing thr
    upward) with a true action within tol candles."""
    t_idx = np.flatnonzero(true >= 0.999)
    above = pred >= thr
    onsets = np.flatnonzero(above & ~np.concatenate([[False], above[:-1]]))
    near = lambda i, pos: len(pos) > 0 and np.min(np.abs(pos - i)) <= tol
    recall = np.mean([near(i, np.flatnonzero(above)) for i in t_idx]) if len(t_idx) else float("nan")
    precision = np.mean([near(i, t_idx) for i in onsets]) if len(onsets) else float("nan")
    return float(recall), float(precision), int(len(t_idx)), int(len(onsets))


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


def backtest(df, raw, norm, col, predict, w, a, threshold):
    """Trade the rows of df with the model's own position: flat -> open long
    (short) when p_open_buy (sell) > thr and the predicted gain > min_gain;
    in position -> close when p_close > thr. Price returns x leverage, fee
    per open / close. Returns (gain %, positions)."""
    raw = raw.copy()
    equity, pos, entry, entry_i, last_close, n_pos = 1.0, 0, 0.0, 0, 0, 0
    fee = a.fee / 100.0
    closes = df["close"].to_numpy()
    for i in range(len(df)):
        # The position inputs of this candle: the model's own trade.
        values = {
            "pos_flat": float(pos == 0),
            "pos_long": float(pos == 1),
            "pos_short": float(pos == -1),
            "pos_pnl": (closes[i] / entry - 1.0) * pos if pos else 0.0,
            "pos_age": math.log1p(i - entry_i if pos else i - last_close),
        }
        for name, v in values.items():
            if name in col:  # unless dropped with --drop-inputs
                raw[i, col[name]] = v
        if i < w - 1:
            continue
        ramps, gains = predict(norm(raw[i - w + 1 : i + 1]))
        if pos == 0:
            side = 0
            if ramps[0] > threshold and gains[0] > a.min_gain:
                side = 1
            elif ramps[1] > threshold and gains[1] > a.min_gain:
                side = -1
            if side:
                pos, entry, entry_i, n_pos = side, closes[i], i, n_pos + 1
                equity *= 1.0 - a.leverage * fee
        elif ramps[2] > threshold:
            r = (closes[i] / entry - 1.0) * pos
            equity *= max(1.0 + a.leverage * r - a.leverage * fee, 0.0)
            pos, last_close = 0, i
    if pos:
        equity *= max(1.0 + a.leverage * (closes[-1] / entry - 1.0) * pos, 0.0)
    return (equity - 1.0) * 100.0, n_pos


def random_trader(closes, a, seed):
    rng, equity, pos, entry, n = random.Random(seed), 1.0, 0, 0.0, 0
    fee = a.fee / 100.0
    for c in closes:
        if pos == 0 and rng.random() < 1 / 32:
            pos, entry, n = rng.choice([1, -1]), c, n + 1
            equity *= 1.0 - a.leverage * fee
        elif pos and rng.random() < 1 / 32:
            equity *= max(1.0 + a.leverage * (c / entry - 1.0) * pos - a.leverage * fee, 0.0)
            pos = 0
    return (equity - 1.0) * 100.0, n


# ---------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="../../data/dataset-2024")
    p.add_argument("--assets", default="SOL,BTC,NEAR,SUI,XLM")
    p.add_argument("--train", default="2024-01:2024-09", help="first:last month")
    p.add_argument("--val", default="2024-10:2024-10")
    p.add_argument("--test", default="2024-11:2024-12")
    p.add_argument("--out", default="runs/latest")
    p.add_argument("--window", type=int, default=64, help="candles seen by the TCN")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--levels", type=int, default=5, help="TCN blocks (receptive field 2^(levels+2))")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gain-scale", type=float, default=5.0, help="gains (%%) divided by this in the loss")
    p.add_argument("--gain-weight", type=float, default=0.5, help="weight of the gain loss")
    p.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7,0.8",
                   help="backtest: ramp thresholds tried on the validation months (the best is used on test)")
    p.add_argument("--drop-inputs", default="", help="inputs not given to the models, e.g. pos_age")
    p.add_argument("--epoch-samples", type=int, default=400000, help="training windows per epoch (0: all)")
    p.add_argument("--min-gain", type=float, default=0.0, help="backtest: minimum predicted gain (%%)")
    p.add_argument("--leverage", type=float, default=2.0)
    p.add_argument("--fee", type=float, default=0.05, help="%% per open / close")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-tcn", action="store_true", help="only the LightGBM baseline")
    a = p.parse_args()

    import torch

    torch.set_num_threads(a.threads)
    random.seed(a.seed)
    np.random.seed(a.seed)
    months = lambda s: (s.split(":")[0], s.split(":")[1])
    splits = {k: months(v) for k, v in (("train", a.train), ("val", a.val), ("test", a.test))}
    in_split = lambda m, k: splits[k][0] <= m <= splits[k][1]

    data = load(a.data, a.assets.split(","))
    if not data:
        sys.exit("no data")
    drop = [c for c in a.drop_inputs.split(",") if c]
    cols = inputs_of(next(iter(data.values())), drop)
    col = {c: i for i, c in enumerate(cols)}
    raw = {s: df[cols].to_numpy(np.float32) for s, df in data.items()}
    y = {s: df[TARGETS].to_numpy(np.float32) for s, df in data.items()}
    rows = {k: [(s, i) for s, df in data.items() for i in np.flatnonzero(df["month"].map(lambda m: in_split(m, k)))] for k in splits}
    for k, r in rows.items():
        print(f"{k}: {len(r)} candles ({splits[k][0]} .. {splits[k][1]})", file=sys.stderr)
    norm = Norm.fit(np.concatenate([raw[s][[i for t, i in rows["train"] if t == s]] for s in data if any(t == s for t, _ in rows["train"])]))
    x = {s: norm(raw[s]) for s in data}
    report = {"inputs": cols, "splits": splits, "args": vars(a), "rows": {k: len(v) for k, v in rows.items()}}

    def stack(k, arr):
        return np.concatenate([arr[s][[i for t, i in rows[k] if t == s]] for s in data if any(t == s for t, _ in rows[k])])

    # ---- LightGBM baseline (current candle only)
    import lightgbm as lgb

    xtr, ytr, xte, yte = stack("train", x), stack("train", y), stack("test", x), stack("test", y)
    gbm, gbm_report = {}, {}
    for j, name in enumerate(TARGETS[:5]):
        mask = ytr[:, 5] > 0 if j >= 3 else np.ones(len(ytr), bool)
        params = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63,
                  "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8,
                  "verbose": -1, "seed": a.seed, "num_threads": a.threads}
        m = lgb.train(params, lgb.Dataset(xtr[mask], ytr[mask, j], weight=ytr[mask, 6]), num_boost_round=300)
        gbm[name] = m
        tmask = yte[:, 5] > 0 if j >= 3 else np.ones(len(yte), bool)
        pred = m.predict(xte[tmask])
        gbm_report[name] = {"mae": float(np.mean(np.abs(pred - yte[tmask, j]))), "corr": corr(pred, yte[tmask, j])}
        print(f"  LightGBM {name:<12} test MAE {gbm_report[name]['mae']:.4f}  corr {gbm_report[name]['corr']:.3f}", file=sys.stderr)
    report["lightgbm"] = gbm_report

    def gbm_predict(window):
        row = window[-1:]
        ramps = [float(np.clip(gbm[n].predict(row)[0], 0, 1)) for n in RAMPS]
        gains = [float(gbm[n].predict(row)[0]) for n in ("gain_long", "gain_short")]
        return ramps, gains

    # ---- TCN
    model = None
    if not a.no_tcn:
        w = a.window
        ok = lambda k: [(s, i) for s, i in rows[k] if i >= w - 1]
        model = train_tcn({"x": x, "y": y, "n_in": len(cols)}, ok("train"), ok("val"), a)
        model.eval()
        test_idx = ok("test")
        with torch.no_grad():
            preds = []
            for k in range(0, len(test_idx), 2048):
                xb = np.concatenate([windows(x[s], [i], w) for s, i in test_idx[k : k + 2048]])
                logits, gains = model(torch.from_numpy(xb))
                preds.append(np.concatenate([torch.sigmoid(logits).numpy(), gains.numpy() * a.gain_scale], 1))
        pr = np.concatenate(preds)
        yt = np.stack([y[s][i] for s, i in test_idx])
        tcn_report = {}
        for j, name in enumerate(TARGETS[:5]):
            m = yt[:, 5] > 0 if j >= 3 else np.ones(len(yt), bool)
            tcn_report[name] = {"mae": float(np.mean(np.abs(pr[m, j] - yt[m, j]))), "corr": corr(pr[m, j], yt[m, j])}
            print(f"  TCN      {name:<12} test MAE {tcn_report[name]['mae']:.4f}  corr {tcn_report[name]['corr']:.3f}", file=sys.stderr)
        m = yt[:, 5] > 0
        for j, name in ((3, "gain_long"), (4, "gain_short")):
            tcn_report[name]["sign_accuracy"] = float(np.mean(np.sign(pr[m, j]) == np.sign(yt[m, j])))
        for j, name in enumerate(RAMPS):
            rec, prec, n_true, n_pred = peaks_match(pr[:, j], yt[:, j], 0.5, 2)
            tcn_report[name].update({"recall": rec, "precision": prec, "actions": n_true, "predicted": n_pred})
            print(f"  TCN      {name:<12} actions {n_true}: recall {rec:.2f}  precision {prec:.2f} ({n_pred} predicted)", file=sys.stderr)
        report["tcn"] = tcn_report

        def tcn_predict(window):
            with torch.no_grad():
                logits, gains = model(torch.from_numpy(window[None]))
            return torch.sigmoid(logits)[0].numpy(), gains[0].numpy() * a.gain_scale

    # ---- backtests: thresholds chosen on the validation months, measured on
    # the test months; one series per asset (agent 0: the inputs of the
    # agents differ only by the position, recomputed by the backtest).
    models = {"lightgbm": (gbm_predict, 1)}
    if model is not None:
        models["tcn"] = (tcn_predict, a.window)
    thresholds = [float(t) for t in a.thresholds.split(",")]

    def run(split, name, thr):
        predict, w = models[name]
        out = {}
        for key, df in data.items():
            if not key.endswith("#0"):
                continue
            idx = [i for t, i in rows[split] if t == key]
            if not idx:
                continue
            lo, hi = max(idx[0] - a.window + 1, 0), idx[-1] + 1
            sub, sub_raw = df.iloc[lo:hi].reset_index(drop=True), raw[key][lo:hi]
            out[key.split("#")[0]] = backtest(sub, sub_raw, norm, col, predict, w, a, thr)
        return out

    bt = {"chosen_threshold": {}, "validation": {}, "test": {}}
    for name in models:
        val = {thr: run("val", name, thr) for thr in thresholds}
        mean = {thr: float(np.mean([g for g, _ in v.values()])) if v else -1e9 for thr, v in val.items()}
        best = max(mean, key=mean.get)
        bt["chosen_threshold"][name] = best
        bt["validation"][name] = {str(t): m for t, m in mean.items()}
        bt["test"][name] = run("test", name, best)
        print(f"  {name}: validation mean gain per threshold " + ", ".join(f"{t} {m:+.1f}%" for t, m in mean.items())
              + f" -> {best}", file=sys.stderr)
    for key, df in data.items():
        if not key.endswith("#0"):
            continue
        asset = key.split("#")[0]
        idx = [i for t, i in rows["test"] if t == key]
        if not idx:
            continue
        closes = df["close"].to_numpy()[idx[0] : idx[-1] + 1]
        rnd = [random_trader(closes, a, seed)[0] for seed in range(50)]
        line = {"buy_and_hold": float((closes[-1] / closes[0] - 1) * 100 * a.leverage),
                "random_mean": float(np.mean(rnd)), "random_best": float(np.max(rnd))}
        for name in models:
            g, n = bt["test"][name].get(asset, (float("nan"), 0))
            line[name] = g
            line[f"{name}_positions"] = n
        bt["test"][asset] = line
        print(f"  test {asset}: " + ", ".join(f"{k} {v:+.1f}{'' if 'positions' in k else '%'}" for k, v in line.items()), file=sys.stderr)
    report["backtest"] = bt

    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "norm.npz"), mean=norm.mean, std=norm.std, inputs=np.array(cols))
    if model is not None:
        torch.save(model.state_dict(), os.path.join(a.out, "tcn.pt"))
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"report, model and normalisation in {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
