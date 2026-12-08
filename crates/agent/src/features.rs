//! Training features of the network (spec F15): per 15m candle, the inputs
//! (past only) and the targets built from the trades of the month's best
//! agent.
//!
//! Computed in Rust so that the live bot uses the very same code (no gap
//! between training and serving). Values are `f64`: they are network inputs
//! and targets, not prices or amounts.
//!
//! **Inputs** ([`INPUTS`]): returns, candle shape, volatility, volume,
//! RSI, EMA distances and slope, OBV, time (cyclic hour / weekday / day of
//! year, weekend, US session), news (count, net sentiment, decayed
//! memories), the current trade (state, unrealised P&L, durations).
//!
//! **Targets** ([`TARGETS`]):
//! - `p_open_buy`, `p_open_sell`, `p_close_long`, `p_close_short`: linear
//!   ramps between consecutive actions. An open is 1 on its candle and falls
//!   to 0 at the close of its trade; before it, it rises from 0 at the
//!   previous close. A close is the mirror, in the column of the side of the
//!   trade it closes (the network can then be given no position input: it
//!   learns when the market suits opening or closing each side). With `ramp = Some(k)`, a ramp lasts at most k
//!   candles (0 beyond); `None`: the whole segment.
//! - `gain_long`, `gain_short`: price gain in % (minus the fees of an open
//!   and a close) of a trade opened at this close and closed at the agent's
//!   next close; `gain_mask` 0 when there is no later close.
//! - `weight`: weight of the candle in the loss: `1 + g / weight_scale`
//!   clamped to [`weight_min`, `weight_max`], `g` the gain (%) of the agent
//!   trade the candle belongs to (or of the next one when flat).

use std::fmt::Write as _;

use chrono::{DateTime, Datelike, Timelike, Utc};
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use trading::candle::Candle;
use trading::source::{Item, Mode};
use trading::transformer::Transformer;
use trading::transformer::ema::Ema;
use trading::transformer::rsi::Rsi;
use trading::transformer::volume::ObvEma;

use crate::Side;
use crate::account::{EventKind, TradeEvent};
use crate::news::NewsScore;

/// Names of the input columns, in order.
pub const INPUTS: [&str; 36] = [
    "ret_1",
    "ret_4",
    "ret_16",
    "ret_96",
    "body",
    "upper_wick",
    "lower_wick",
    "range",
    "volatility_96",
    "volume_20",
    "volume_96",
    "rsi",
    "ema9_dist",
    "ema21_dist",
    "ema50_dist",
    "ema200_dist",
    "ema21_slope",
    "obv_vs_ema",
    "obv_change_16",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "yearday_sin",
    "yearday_cos",
    "weekend",
    "us_session",
    "news_count",
    "news_net",
    "news_net_4h",
    "news_net_1d",
    "pos_flat",
    "pos_long",
    "pos_short",
    "pos_pnl",
    "pos_age",
];

/// Names of the target columns, in order.
pub const TARGETS: [&str; 8] = [
    "p_open_buy",
    "p_open_sell",
    "p_close_long",
    "p_close_short",
    "gain_long",
    "gain_short",
    "gain_mask",
    "weight",
];

/// Settings of the targets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TargetParams {
    /// Longest ramp in candles (`None`: the whole segment).
    pub ramp: Option<usize>,
    /// Fee in % of the position, per open and per close.
    pub fee_pct: f64,
    /// Gain (%) that adds 1 to the weight.
    pub weight_scale: f64,
    /// Lowest weight.
    pub weight_min: f64,
    /// Highest weight.
    pub weight_max: f64,
}

impl Default for TargetParams {
    /// Ramps of 8 candles (2 h), fee 0.05 %, weight 1 + gain / 5 % in [0.1, 5].
    fn default() -> Self {
        Self {
            ramp: Some(8),
            fee_pct: 0.05,
            weight_scale: 5.0,
            weight_min: 0.1,
            weight_max: 5.0,
        }
    }
}

/// Minimum relevance of a news item for the news inputs.
const NEWS_RELEVANCE: f64 = 0.5;

/// The features of one candle.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureRow {
    /// Open time of the candle.
    pub time: DateTime<Utc>,
    /// Inputs, in the order of [`INPUTS`].
    pub inputs: Vec<f64>,
    /// Targets, in the order of [`TARGETS`].
    pub targets: Vec<f64>,
}

fn f(d: Decimal) -> f64 {
    d.to_f64().unwrap_or(0.0)
}

/// Run a transformer over the candles: its value on each one.
fn run<T: Transformer<Input = Candle>>(mut t: T, candles: &[Candle]) -> Vec<Option<T::Value>> {
    candles
        .iter()
        .map(|c| {
            t.on_data(Item {
                data: c,
                mode: Mode::Replay,
            })
        })
        .collect()
}

/// One trade of the agent, as candle indices.
#[derive(Debug, Clone, Copy)]
struct Trade {
    side: Side,
    open: usize,
    /// `None`: still open at the end.
    close: Option<usize>,
    open_price: f64,
    close_price: Option<f64>,
}

impl Trade {
    /// Price gain in %, minus the fees of the open and the close.
    fn gain(&self, last_close: f64, fee_pct: f64) -> f64 {
        let exit = self.close_price.unwrap_or(last_close);
        let r = (exit / self.open_price - 1.0) * 100.0;
        match self.side {
            Side::Long => r - 2.0 * fee_pct,
            Side::Short => -r - 2.0 * fee_pct,
        }
    }
}

/// The agent's trades, with candle indices (events at a time without a
/// candle are ignored).
fn trades(candles: &[Candle], events: &[TradeEvent]) -> Vec<Trade> {
    let index = |t: DateTime<Utc>| candles.binary_search_by_key(&t, |c| c.open_time).ok();
    let mut out: Vec<Trade> = Vec::new();
    for e in events {
        let Some(i) = index(e.time) else { continue };
        match e.kind {
            EventKind::Open(side) => out.push(Trade {
                side,
                open: i,
                close: None,
                open_price: f(e.price),
                close_price: None,
            }),
            EventKind::Close(..) => {
                if let Some(t) = out.last_mut().filter(|t| t.close.is_none()) {
                    t.close = Some(i);
                    t.close_price = Some(f(e.price));
                }
            }
        }
    }
    out
}

/// `1 − distance / length`, the length capped by `ramp` (0 beyond).
fn ramp(distance: usize, segment: usize, cap: Option<usize>) -> f64 {
    let len = cap.map_or(segment, |k| segment.min(k)).max(1);
    if distance > len {
        0.0
    } else {
        1.0 - distance as f64 / len as f64
    }
}

/// The targets of every candle (indices of `candles`).
fn targets(candles: &[Candle], trades: &[Trade], p: &TargetParams) -> Vec<[f64; 8]> {
    let n = candles.len();
    let close = |i: usize| f(candles[i].close);
    let last = candles.last().map_or(0.0, |c| f(c.close));
    let mut out: Vec<[f64; 8]> = vec![[0.0; 8]; n];
    // Default weight: candles after the last trade.
    for row in out.iter_mut() {
        row[7] = 1.0;
    }
    for (k, t) in trades.iter().enumerate() {
        let end = t.close.unwrap_or(n - 1);
        let prev_close = k.checked_sub(1).and_then(|j| trades[j].close).unwrap_or(0);
        let next_open = trades.get(k + 1).map_or(n - 1, |u| u.open);
        let (open_col, close_col) = match t.side {
            Side::Long => (0, 2),
            Side::Short => (1, 3),
        };
        let weight =
            (1.0 + t.gain(last, p.fee_pct) / p.weight_scale).clamp(p.weight_min, p.weight_max);
        // Flat before the open: the open rises; the weight of this trade.
        for (i, row) in out.iter_mut().enumerate().take(t.open + 1).skip(prev_close) {
            row[open_col] = row[open_col].max(ramp(t.open - i, t.open - prev_close, p.ramp));
            row[7] = weight;
        }
        // In the trade: the open falls, the close rises.
        for (i, row) in out.iter_mut().enumerate().take(end + 1).skip(t.open) {
            row[open_col] = row[open_col].max(ramp(i - t.open, end - t.open, p.ramp));
            if t.close.is_some() {
                row[close_col] = row[close_col].max(ramp(end - i, end - t.open, p.ramp));
            }
            row[7] = weight;
        }
        // Flat after the close: the close falls.
        if let Some(c) = t.close {
            let stop = next_open.max(c);
            for (i, row) in out.iter_mut().enumerate().take(stop + 1).skip(c) {
                row[close_col] = row[close_col].max(ramp(i - c, stop - c, p.ramp));
            }
        }
    }
    // Gains of a trade opened at this close and closed at the agent's next close.
    let closes: Vec<(usize, f64)> = trades
        .iter()
        .filter_map(|t| Some((t.close?, t.close_price?)))
        .collect();
    let mut next = 0;
    for (i, row) in out.iter_mut().enumerate() {
        while closes.get(next).is_some_and(|&(c, _)| c <= i) {
            next += 1;
        }
        if let Some(&(_, exit)) = closes.get(next) {
            let r = (exit / close(i) - 1.0) * 100.0;
            row[4] = r - 2.0 * p.fee_pct;
            row[5] = -r - 2.0 * p.fee_pct;
            row[6] = 1.0;
        }
    }
    out
}

/// Cyclic encoding of `x` over `period`.
fn cyc(x: f64, period: f64) -> (f64, f64) {
    let a = std::f64::consts::TAU * x / period;
    (a.sin(), a.cos())
}

/// Features of the candles of `[from, to)`: inputs from `candles` (the
/// history before `from` warms the indicators up), the `news` and the
/// agent's `events`; targets from the agent's trades.
pub fn features(
    candles: &[Candle],
    news: &[NewsScore],
    events: &[TradeEvent],
    from: DateTime<Utc>,
    to: DateTime<Utc>,
    p: &TargetParams,
) -> Result<Vec<FeatureRow>, String> {
    let n = candles.len();
    let ema = |period| {
        Ema::new(period)
            .map(|e| run(e, candles))
            .map_err(|e| e.to_string())
    };
    let rsi = run(Rsi::new(14).map_err(|e| e.to_string())?, candles);
    let (e9, e21, e50, e200) = (ema(9)?, ema(21)?, ema(50)?, ema(200)?);
    let obv = run(ObvEma::new(20).map_err(|e| e.to_string())?, candles);
    let close: Vec<f64> = candles.iter().map(|c| f(c.close)).collect();
    let volume: Vec<f64> = candles.iter().map(|c| f(c.volume)).collect();
    let trades = trades(candles, events);
    let tgt = targets(candles, &trades, p);

    // News per candle (published during it) and decayed memories.
    let mut news_count = vec![0.0; n];
    let mut news_net = vec![0.0; n];
    let mut k = 0;
    for (i, c) in candles.iter().enumerate() {
        let end = c.open_time + chrono::TimeDelta::minutes(15);
        while news.get(k).is_some_and(|x| x.time < c.open_time) {
            k += 1;
        }
        while let Some(x) = news.get(k).filter(|x| x.time < end) {
            if f(x.relevance()) >= NEWS_RELEVANCE {
                news_count[i] += 1.0;
                news_net[i] += f(x.sentiment());
            }
            k += 1;
        }
    }
    let decay = |half_life: f64| {
        let a = 0.5f64.powf(1.0 / half_life);
        let mut s = 0.0;
        news_net
            .iter()
            .map(|&x| {
                s = s * a + x;
                s
            })
            .collect::<Vec<f64>>()
    };
    let (net_4h, net_1d) = (decay(16.0), decay(96.0));

    // Position of the agent at each candle, before the decision taken at
    // its close: in a trade opened before it and closed at it or later.
    let mut state: Vec<(Option<Side>, usize, f64, Option<usize>)> = Vec::with_capacity(n);
    let (mut j, mut last_close) = (0, None);
    for i in 0..n {
        while trades
            .get(j)
            .is_some_and(|t| t.close.is_some_and(|c| c < i))
        {
            last_close = trades[j].close;
            j += 1;
        }
        state.push(match trades.get(j) {
            Some(t) if t.open < i && t.close.is_none_or(|c| i <= c) => {
                (Some(t.side), t.open, t.open_price, last_close)
            }
            _ => (None, 0, 0.0, last_close),
        });
    }

    let ret = |i: usize, back: usize| {
        if i >= back && close[i - back] > 0.0 {
            (close[i] / close[i - back]).ln()
        } else {
            0.0
        }
    };
    let mean = |xs: &[f64], i: usize, len: usize| {
        if i >= len {
            Some(xs[i - len..i].iter().sum::<f64>() / len as f64)
        } else {
            None
        }
    };
    let dist = |e: &Option<Decimal>, i: usize| e.map_or(0.0, |e| close[i] / f(e) - 1.0);
    let abs_ret: Vec<f64> = (0..n).map(|i| ret(i, 1).abs()).collect();

    let mut rows = Vec::new();
    for i in 0..n {
        let c = &candles[i];
        if c.open_time < from || c.open_time >= to {
            continue;
        }
        let o = f(c.open).max(f64::MIN_POSITIVE);
        let (h, l, cl) = (f(c.high), f(c.low), close[i]);
        let vol_ratio = |len| {
            mean(&volume, i, len).map_or(0.0, |m: f64| ((volume[i] + 1e-9) / (m + 1e-9)).ln())
        };
        let mean_vol20 = mean(&volume, i, 20).unwrap_or(1.0).max(1e-9);
        let (obv_now, obv_ema) = obv[i]
            .and_then(|(a, b)| Some((f(a?), b.map(f))))
            .unwrap_or((0.0, None));
        let obv_back = if i >= 16 {
            obv[i - 16].and_then(|(a, _)| a.map(f)).unwrap_or(obv_now)
        } else {
            obv_now
        };
        let slope = match (e21[i], i.checked_sub(4).and_then(|j| e21[j])) {
            (Some(a), Some(b)) if f(b) > 0.0 => f(a) / f(b) - 1.0,
            _ => 0.0,
        };
        let t = c.open_time;
        let hour = f64::from(t.hour()) + f64::from(t.minute()) / 60.0;
        let (hs, hc) = cyc(hour, 24.0);
        let (ws, wc) = cyc(f64::from(t.weekday().num_days_from_monday()), 7.0);
        let (ys, yc) = cyc(f64::from(t.ordinal0()), 365.25);
        let weekend = f64::from(u8::from(t.weekday().num_days_from_monday() >= 5));
        let us = f64::from(u8::from((13.5..20.0).contains(&hour) && weekend == 0.0));
        let (pos, entry, entry_price, last_close) = state[i];
        let pnl = match pos {
            Some(Side::Long) if entry_price > 0.0 => cl / entry_price - 1.0,
            Some(Side::Short) if entry_price > 0.0 => 1.0 - cl / entry_price,
            _ => 0.0,
        };
        let age = match pos {
            Some(_) => i - entry,
            None => last_close.map_or(i, |lc| i - lc),
        };
        let inputs = vec![
            ret(i, 1),
            ret(i, 4),
            ret(i, 16),
            ret(i, 96),
            (cl - o) / o,
            (h - cl.max(o)) / o,
            (cl.min(o) - l) / o,
            (h - l) / o,
            mean(&abs_ret, i + 1, 96).unwrap_or(0.0),
            vol_ratio(20),
            vol_ratio(96),
            rsi[i].map_or(0.5, |r| f(r) / 100.0),
            dist(&e9[i], i),
            dist(&e21[i], i),
            dist(&e50[i], i),
            dist(&e200[i], i),
            slope,
            obv_ema.map_or(0.0, |e| (obv_now - e) / mean_vol20 / 20.0),
            (obv_now - obv_back) / mean_vol20 / 16.0,
            hs,
            hc,
            ws,
            wc,
            ys,
            yc,
            weekend,
            us,
            news_count[i],
            news_net[i],
            net_4h[i],
            net_1d[i],
            f64::from(u8::from(pos.is_none())),
            f64::from(u8::from(pos == Some(Side::Long))),
            f64::from(u8::from(pos == Some(Side::Short))),
            pnl,
            ((age as f64) + 1.0).ln(),
        ];
        rows.push(FeatureRow {
            time: t,
            inputs,
            targets: tgt[i].to_vec(),
        });
    }
    Ok(rows)
}

/// Rows of several agents as one CSV: `time_ms`, `agent`, the inputs, the
/// targets; each agent's rows in time order, the agents one after the other.
pub fn to_csv_agents(agents: &[(usize, Vec<FeatureRow>)]) -> String {
    let mut s = String::from("time_ms,agent");
    for name in INPUTS.iter().chain(TARGETS.iter()) {
        let _ = write!(s, ",{name}");
    }
    s.push('\n');
    for (agent, rows) in agents {
        for r in rows {
            let _ = write!(s, "{},{agent}", r.time.timestamp_millis());
            for x in r.inputs.iter().chain(&r.targets) {
                let _ = write!(s, ",{x:.6}");
            }
            s.push('\n');
        }
    }
    s
}

/// Rows as CSV: `time_ms`, the inputs, the targets.
pub fn to_csv(rows: &[FeatureRow]) -> String {
    let mut s = String::from("time_ms");
    for name in INPUTS.iter().chain(TARGETS.iter()) {
        let _ = write!(s, ",{name}");
    }
    s.push('\n');
    for r in rows {
        let _ = write!(s, "{}", r.time.timestamp_millis());
        for x in r.inputs.iter().chain(&r.targets) {
            let _ = write!(s, ",{x:.6}");
        }
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account::CloseReason;
    use chrono::{TimeDelta, TimeZone};
    use rust_decimal_macros::dec;

    /// 15m candles from Monday 2024-01-01 00:00 with closes `100 + x`.
    fn candles(n: usize, bump: impl Fn(usize) -> f64) -> Vec<Candle> {
        let t0 = Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap();
        (0..n)
            .map(|i| {
                let c = Decimal::try_from(100.0 + bump(i)).unwrap().round_dp(4);
                Candle {
                    open_time: t0 + TimeDelta::minutes(15 * i as i64),
                    open: c - dec!(0.1),
                    high: c + dec!(0.5),
                    low: c - dec!(0.5),
                    close: c,
                    volume: Decimal::from(100 + (i % 7) as i64 * 10),
                }
            })
            .collect()
    }

    fn ev(cs: &[Candle], i: usize, kind: EventKind) -> TradeEvent {
        TradeEvent {
            time: cs[i].open_time,
            kind,
            price: cs[i].close,
            equity: dec!(1000),
        }
    }

    /// Short opened at 10, closed at 20; long opened at 30, closed at 40.
    fn example(ramp: Option<usize>) -> (Vec<Candle>, Vec<[f64; 8]>) {
        let cs = candles(50, |i| (i as f64 * 0.3).sin());
        let events = [
            ev(&cs, 10, EventKind::Open(Side::Short)),
            ev(&cs, 20, EventKind::Close(Side::Short, CloseReason::Exit)),
            ev(&cs, 30, EventKind::Open(Side::Long)),
            ev(&cs, 40, EventKind::Close(Side::Long, CloseReason::Stop)),
        ];
        let p = TargetParams {
            ramp,
            ..TargetParams::default()
        };
        let t = targets(&cs, &trades(&cs, &events), &p);
        (cs, t)
    }

    const BUY: usize = 0;
    const SELL: usize = 1;
    const CLOSE_SHORT: usize = 3;
    const CLOSE_LONG: usize = 2;

    #[test]
    fn linear_ramps_between_consecutive_actions() {
        let (_, t) = example(None);
        // The short: 1 at its open, 0.5 halfway, 0 at its close.
        assert_eq!((t[10][SELL], t[15][SELL], t[20][SELL]), (1.0, 0.5, 0.0));
        // Before it (from the start): rising to 1.
        assert_eq!(t[5][SELL], 0.5);
        // The close: 0 at the open, 0.5 halfway, 1 at the close, then falling
        // to 0 at the next open.
        assert_eq!(
            (t[10][CLOSE_SHORT], t[15][CLOSE_SHORT], t[20][CLOSE_SHORT]),
            (0.0, 0.5, 1.0)
        );
        assert_eq!((t[25][CLOSE_SHORT], t[30][CLOSE_SHORT]), (0.5, 0.0));
        // The short's close is not a long's close; the long (30 -> 40) has its own.
        assert_eq!(
            (t[20][CLOSE_LONG], t[35][CLOSE_LONG], t[40][CLOSE_LONG]),
            (0.0, 0.5, 1.0)
        );
        // The next long rises from the close (20) to its open (30).
        assert_eq!((t[20][BUY], t[25][BUY], t[30][BUY]), (0.0, 0.5, 1.0));
        // In a trade, open + close = 1 without a cap.
        for row in &t[10..=20] {
            assert!((row[SELL] + row[CLOSE_SHORT] - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn ramps_capped_to_k_candles() {
        let (_, t) = example(Some(2));
        assert_eq!(
            (t[10][SELL], t[11][SELL], t[12][SELL], t[15][SELL]),
            (1.0, 0.5, 0.0, 0.0)
        );
        assert_eq!(
            (
                t[18][CLOSE_SHORT],
                t[19][CLOSE_SHORT],
                t[20][CLOSE_SHORT],
                t[21][CLOSE_SHORT]
            ),
            (0.0, 0.5, 1.0, 0.5)
        );
        assert_eq!((t[28][BUY], t[29][BUY], t[25][BUY]), (0.0, 0.5, 0.0));
    }

    #[test]
    fn gains_and_weights() {
        let (cs, t) = example(Some(8));
        let c = |i: usize| f(cs[i].close);
        // At 12: a trade closed at the next close (20).
        let r = (c(20) / c(12) - 1.0) * 100.0;
        assert!((t[12][4] - (r - 0.1)).abs() < 1e-9);
        assert!((t[12][5] - (-r - 0.1)).abs() < 1e-9);
        assert_eq!(t[12][6], 1.0);
        // After the last close: no later close, masked.
        assert_eq!(t[45][6], 0.0);
        // Weight of the short's candles: 1 + its gain / 5 (clamped).
        let g = -((c(20) / c(10) - 1.0) * 100.0) - 0.1;
        let w = (1.0 + g / 5.0).clamp(0.1, 5.0);
        assert!((t[15][7] - w).abs() < 1e-9);
        assert_eq!(t[45][7], 1.0, "after the last trade");
    }

    #[test]
    fn inputs_only_use_the_past() {
        let cs = candles(400, |i| (i as f64 * 0.07).sin() * 3.0);
        let events = [
            ev(&cs, 250, EventKind::Open(Side::Long)),
            ev(&cs, 300, EventKind::Close(Side::Long, CloseReason::Exit)),
        ];
        let news = [NewsScore {
            time: cs[260].open_time + TimeDelta::minutes(3),
            market_moving: dec!(0.9),
            about_solana: dec!(0),
            p_bullish: dec!(0.8),
            p_bearish: dec!(0.1),
            magnitude: dec!(1),
        }];
        let (from, to) = (cs[220].open_time, cs[399].open_time);
        let p = TargetParams::default();
        let a = features(&cs, &news, &events, from, to, &p).unwrap();
        // Change every candle after index 280 and add a late news item.
        let mut future = cs.clone();
        for c in future.iter_mut().skip(281) {
            c.close += dec!(7);
            c.high += dec!(9);
            c.volume *= dec!(3);
        }
        let mut more_news = news.to_vec();
        more_news.push(NewsScore {
            time: cs[290].open_time,
            ..news[0]
        });
        let b = features(&future, &more_news, &events, from, to, &p).unwrap();
        for (x, y) in a
            .iter()
            .zip(&b)
            .take_while(|(x, _)| x.time <= cs[280].open_time)
        {
            assert_eq!(x.inputs, y.inputs, "inputs at {} changed", x.time);
        }
        let changed = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x.inputs != y.inputs)
            .count();
        assert!(changed > 0, "the future does change later inputs");
        // Shapes and a few values.
        assert!(
            a.iter()
                .all(|r| r.inputs.len() == INPUTS.len() && r.targets.len() == TARGETS.len())
        );
        let col = |name: &str| INPUTS.iter().position(|n| *n == name).unwrap();
        let at = |i: usize| a.iter().find(|r| r.time == cs[i].open_time).unwrap();
        assert_eq!(at(260).inputs[col("news_count")], 1.0);
        assert_eq!(
            at(251).inputs[col("pos_long")],
            1.0,
            "in the trade after its open"
        );
        assert_eq!(
            at(250).inputs[col("pos_flat")],
            1.0,
            "flat before the decision at 250"
        );
        // 2024-01-01 is a Monday; 220 candles later: Wednesday, not the weekend.
        assert_eq!(at(250).inputs[col("weekend")], 0.0);
        let csv = to_csv(&a);
        assert_eq!(
            csv.lines().next().unwrap().split(',').count(),
            1 + INPUTS.len() + TARGETS.len()
        );
    }
}
