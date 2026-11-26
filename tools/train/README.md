# tools/train: the trading network (spec F16)

Trains a network to imitate the best agent of each month, on the features
written by `export_months` (spec F15) for several assets
(`tools/dataset/build_2024.sh`).

- **Split by month**, every asset: train / validation / test (`--train`,
  `--val`, `--test`, e.g. `2024-01:2024-09`); normalisation fitted on the
  training rows only.
- **Baseline**: LightGBM, one model per target, on the current candle.
- **TCN** (PyTorch): a window of the last W candles (`--window 64`) → 3 ramps
  (open buy, open sell, close) and 2 gains (long, short); loss = weighted
  soft BCE on the ramps + masked Huber on the gains; each candle weighted by
  the gain of its agent trade; early stopping on the validation loss.
- **Evaluation** on the test months: target errors, detection of the actions
  (recall / precision within ±2 candles), gain heads (correlation, sign), and
  a **backtest** where the model trades with its own position (the position
  inputs are recomputed), fees and leverage included, against buy and hold
  and random traders.
- **Stop-loss** in the backtests (`--stop 3`), the same for the random traders.
- Output in `--out`: `report.json`, `tcn.pt`, `lightgbm_<target>.txt`, `norm.npz`.
- `backtest.py --run DIR`: backtest of a trained run with **thresholds by rank**
  (act when a prediction is in the top q % of the validation predictions of the
  asset), the pair (q_open, q_close) chosen on the validation months.

```sh
cd tools/train
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install numpy pandas lightgbm
python train.py --data ../../data/dataset-2024 --out runs/first
```
