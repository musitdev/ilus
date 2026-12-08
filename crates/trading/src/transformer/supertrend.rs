//! Supertrend (spec F23): a trend line from the average true range.
//!
//! On each candle, with `src = (high + low) / 2`:
//! 1. true range = max(high − low, |high − previous close|, |low − previous
//!    close|) (high − low on the first candle);
//! 2. ATR over `period` candles: Wilder's average (seeded with the mean of
//!    the first `period` true ranges, then `(prev × (period − 1) + tr) /
//!    period`) or a simple moving average;
//! 3. basic bands: lower = src − multiplier × ATR, upper = src + multiplier
//!    × ATR;
//! 4. final bands, which only tighten while the trend holds: lower =
//!    max(basic lower, previous lower) when the previous close was above the
//!    previous lower band, else the basic lower; upper = min(basic upper,
//!    previous upper) when the previous close was below the previous upper
//!    band, else the basic upper;
//! 5. trend: starts up; turns up when the close breaks above the previous
//!    upper band, down when it breaks below the previous lower band;
//! 6. the line: the lower band in an uptrend, the upper band in a downtrend.
//!
//! Prices are `Decimal`. The value is `None` while the ATR warms up.

use std::collections::VecDeque;

use rust_decimal::Decimal;

use crate::candle::Candle;
use crate::condition::Signal;
use crate::error::{ModifierError, ParameterError};
use crate::modifier::NoModifier;
use crate::source::Item;
use crate::source::Timeframe;
use crate::transformer::Transformer;
use crate::transformer::aggregate::Aggregate;
use chrono::{DateTime, Utc};

/// How the ATR averages the true ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtrKind {
    /// Wilder's smoothing (the usual ATR).
    Wilder,
    /// Simple moving average.
    Simple,
}

/// Average true range over a number of candles.
#[derive(Debug, Clone)]
pub struct Atr {
    period: usize,
    kind: AtrKind,
    prev_close: Option<Decimal>,
    /// Last true ranges (simple average, and the Wilder seed).
    last: VecDeque<Decimal>,
    value: Option<Decimal>,
}

impl Atr {
    /// ATR over `period` (>= 1) candles.
    pub fn new(period: usize, kind: AtrKind) -> Result<Self, ParameterError> {
        if period == 0 {
            return Err(ParameterError::Invalid("ATR: period must be >= 1".into()));
        }
        Ok(Self {
            period,
            kind,
            prev_close: None,
            last: VecDeque::with_capacity(period + 1),
            value: None,
        })
    }

    /// Add a candle; the ATR once `period` true ranges are known.
    pub fn update(&mut self, c: &Candle) -> Option<Decimal> {
        let range = c.high - c.low;
        let tr = match self.prev_close.replace(c.close) {
            Some(p) => range.max((c.high - p).abs()).max((c.low - p).abs()),
            None => range,
        };
        let n = Decimal::from(self.period as u64);
        match (self.kind, self.value) {
            (AtrKind::Wilder, Some(prev)) => {
                self.value = Some((prev * (n - Decimal::ONE) + tr) / n);
            }
            _ => {
                self.last.push_back(tr);
                if self.last.len() > self.period {
                    self.last.pop_front();
                }
                if self.last.len() == self.period {
                    self.value = Some(self.last.iter().sum::<Decimal>() / n);
                }
            }
        }
        self.value
    }
}

/// The value of the Supertrend at a candle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupertrendValue {
    /// The trend: bullish (up) or bearish (down).
    pub trend: Signal,
    /// The line: the lower band in an uptrend, the upper band in a downtrend.
    pub line: Decimal,
    /// The final lower and upper bands.
    pub lower: Decimal,
    /// The final upper band.
    pub upper: Decimal,
    /// The ATR.
    pub atr: Decimal,
}

/// The Supertrend transformer.
#[derive(Debug, Clone)]
pub struct Supertrend {
    atr: Atr,
    multiplier: Decimal,
    prev_close: Option<Decimal>,
    /// Previous final bands and trend.
    prev: Option<(Decimal, Decimal, Signal)>,
}

impl Supertrend {
    /// Supertrend over an ATR of `period` (>= 1) and a `multiplier` (> 0).
    pub fn new(period: usize, multiplier: Decimal, kind: AtrKind) -> Result<Self, ParameterError> {
        if multiplier <= Decimal::ZERO {
            return Err(ParameterError::Invalid(
                "supertrend: multiplier must be > 0".into(),
            ));
        }
        Ok(Self {
            atr: Atr::new(period, kind)?,
            multiplier,
            prev_close: None,
            prev: None,
        })
    }
}

impl Transformer for Supertrend {
    type Input = Candle;
    type Value = SupertrendValue;
    type Modifier = NoModifier;

    fn name(&self) -> String {
        format!(
            "supertrend({}, {})",
            self.atr.period,
            self.multiplier.normalize()
        )
    }

    fn warm_up(&self) -> usize {
        self.atr.period + 1
    }

    fn on_data(&mut self, item: Item<'_, Candle>) -> Option<SupertrendValue> {
        let c = item.data;
        let prev_close = self.prev_close.replace(c.close);
        let atr = self.atr.update(c)?;
        let src = (c.high + c.low) / Decimal::TWO;
        let (basic_lower, basic_upper) = (src - self.multiplier * atr, src + self.multiplier * atr);
        let (lower, upper, trend) = match (self.prev, prev_close) {
            (Some((pl, pu, pt)), Some(pc)) => {
                let lower = if pc > pl {
                    basic_lower.max(pl)
                } else {
                    basic_lower
                };
                let upper = if pc < pu {
                    basic_upper.min(pu)
                } else {
                    basic_upper
                };
                let trend = match pt {
                    Signal::Bearish if c.close > pu => Signal::Bullish,
                    Signal::Bullish if c.close < pl => Signal::Bearish,
                    t => t,
                };
                (lower, upper, trend)
            }
            _ => (basic_lower, basic_upper, Signal::Bullish),
        };
        self.prev = Some((lower, upper, trend));
        Some(SupertrendValue {
            trend,
            line: if trend == Signal::Bullish {
                lower
            } else {
                upper
            },
            lower,
            upper,
            atr,
        })
    }

    fn on_modifier(&mut self, m: NoModifier) -> Result<(), ModifierError> {
        match m {}
    }
}

/// The Supertrend of a longer timeframe, fed with shorter candles (e.g. the
/// 4 h Supertrend on 15m candles): the candles are aggregated (complete
/// periods only) and the Supertrend is updated once per completed candle;
/// the value is the one of the last completed candle.
#[derive(Debug, Clone)]
pub struct SupertrendOn {
    aggregate: Option<Aggregate>,
    supertrend: Supertrend,
    ratio: usize,
    last: Option<DateTime<Utc>>,
    value: Option<SupertrendValue>,
}

impl SupertrendOn {
    /// The Supertrend of `to` candles from `from` candles (`to` = `from`:
    /// the Supertrend itself).
    pub fn new(
        from: Timeframe,
        to: Timeframe,
        supertrend: Supertrend,
    ) -> Result<Self, ParameterError> {
        let aggregate = if to == from {
            None
        } else {
            Some(Aggregate::new(from, to)?)
        };
        let ratio = (to.duration().num_seconds() / from.duration().num_seconds().max(1)).max(1);
        Ok(Self {
            aggregate,
            supertrend,
            ratio: usize::try_from(ratio).unwrap_or(1),
            last: None,
            value: None,
        })
    }
}

impl Transformer for SupertrendOn {
    type Input = Candle;
    type Value = SupertrendValue;
    type Modifier = NoModifier;

    fn name(&self) -> String {
        format!("{} x{}", self.supertrend.name(), self.ratio)
    }

    fn warm_up(&self) -> usize {
        (self.supertrend.warm_up() + 1) * self.ratio
    }

    fn on_data(&mut self, item: Item<'_, Candle>) -> Option<SupertrendValue> {
        let Some(agg) = self.aggregate.as_mut() else {
            return self.supertrend.on_data(item);
        };
        let done = agg.on_data(Item {
            data: item.data,
            mode: item.mode,
        })?;
        if self.last != Some(done.open_time) {
            self.last = Some(done.open_time);
            self.value = self.supertrend.on_data(Item {
                data: &done,
                mode: item.mode,
            });
        }
        self.value
    }

    fn on_modifier(&mut self, m: NoModifier) -> Result<(), ModifierError> {
        match m {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Mode;
    use chrono::{DateTime, TimeDelta, Utc};
    use rust_decimal_macros::dec;

    fn candle(i: i64, open: Decimal, high: Decimal, low: Decimal, close: Decimal) -> Candle {
        Candle {
            open_time: DateTime::<Utc>::UNIX_EPOCH + TimeDelta::minutes(15 * i),
            open,
            high,
            low,
            close,
            volume: dec!(1),
        }
    }

    fn feed<T: Transformer<Input = Candle>>(t: &mut T, cs: &[Candle]) -> Vec<Option<T::Value>> {
        cs.iter()
            .map(|c| {
                t.on_data(Item {
                    data: c,
                    mode: Mode::Replay,
                })
            })
            .collect()
    }

    #[test]
    fn true_range_and_atr() {
        // Ranges 2, then gaps: tr = max(h - l, |h - pc|, |l - pc|).
        let cs = [
            candle(0, dec!(10), dec!(11), dec!(9), dec!(10)), // tr 2
            candle(1, dec!(10), dec!(14), dec!(13), dec!(13)), // tr max(1, 4, 3) = 4
            candle(2, dec!(13), dec!(13), dec!(10), dec!(11)), // tr max(3, 0, 3) = 3
            candle(3, dec!(11), dec!(12), dec!(11), dec!(12)), // tr max(1, 1, 0) = 1
        ];
        let mut w = Atr::new(2, AtrKind::Wilder).unwrap();
        let out: Vec<Option<Decimal>> = cs.iter().map(|c| w.update(c)).collect();
        // Seed mean(2, 4) = 3, then (3 + 3) / 2 = 3, then (3 + 1) / 2 = 2.
        assert_eq!(out, vec![None, Some(dec!(3)), Some(dec!(3)), Some(dec!(2))]);
        let mut s = Atr::new(2, AtrKind::Simple).unwrap();
        let out: Vec<Option<Decimal>> = cs.iter().map(|c| s.update(c)).collect();
        assert_eq!(
            out,
            vec![None, Some(dec!(3)), Some(dec!(3.5)), Some(dec!(2))]
        );
        assert!(Atr::new(0, AtrKind::Wilder).is_err());
    }

    #[test]
    fn bands_ratchet_and_the_trend_flips_on_a_break() {
        // Constant range 2 (ATR 2 once warm), multiplier 1: bands src ± 2.
        let flat = |i: i64, mid: Decimal| candle(i, mid, mid + dec!(1), mid - dec!(1), mid);
        let mut st = Supertrend::new(2, dec!(1), AtrKind::Simple).unwrap();
        let cs = vec![
            flat(0, dec!(100)),
            flat(1, dec!(100)), // ATR 2: lower 98, upper 102, trend up
            flat(2, dec!(101)), // lower max(99, 98) = 99 (close 100 > 98); upper min(103, 102) = 102
            flat(3, dec!(102)), // lower 100; upper: close 101 < 102 -> min(104, 102) = 102
            flat(4, dec!(97)),  // close 97 < previous lower 100: trend down
            flat(5, dec!(96)),  // upper: close 97 < 102... min(98, 99) = 98
        ];
        let out = feed(&mut st, &cs);
        assert!(out[0].is_none());
        let v = |k: usize| out[k].unwrap();
        assert_eq!(
            (v(1).lower, v(1).upper, v(1).trend),
            (dec!(98), dec!(102), Signal::Bullish)
        );
        assert_eq!((v(2).lower, v(2).upper), (dec!(99), dec!(102)));
        assert_eq!(
            (v(3).lower, v(3).upper, v(3).trend),
            (dec!(100), dec!(102), Signal::Bullish)
        );
        assert_eq!(v(3).line, dec!(100), "uptrend: the lower band");
        // Candle 4: range 2 but a gap down (tr = max(2, |98 - 102|, |96 - 102|) = 6):
        // ATR (2 + 6) / 2 = 4; basic bands 97 ± 4.
        assert_eq!(v(4).atr, dec!(4));
        assert_eq!(v(4).trend, Signal::Bearish);
        assert_eq!(v(4).line, v(4).upper, "downtrend: the upper band");
        // The upper band only falls while the close stays below it.
        assert!(v(5).upper <= v(4).upper);
        assert!(Supertrend::new(10, dec!(0), AtrKind::Wilder).is_err());
        assert_eq!(st.warm_up(), 3);
    }

    #[test]
    fn supertrend_on_a_longer_timeframe_updates_once_per_candle() {
        // 15m candles, the 1h Supertrend: the same values as the Supertrend
        // fed with the 1h candles, repeated over the hour.
        let cs: Vec<Candle> = (0..80)
            .map(|i| {
                let m = Decimal::from(100 + (i / 4) % 7 * 3 - i % 4);
                candle(i, m, m + dec!(2), m - dec!(2), m + dec!(1))
            })
            .collect();
        let mut on = SupertrendOn::new(
            Timeframe::M15,
            Timeframe::H1,
            Supertrend::new(3, dec!(1), AtrKind::Wilder).unwrap(),
        )
        .unwrap();
        let fast = feed(&mut on, &cs);
        let hours: Vec<Candle> = cs
            .chunks(4)
            .map(|g| Candle {
                open_time: g[0].open_time,
                open: g[0].open,
                high: g.iter().map(|c| c.high).max().unwrap(),
                low: g.iter().map(|c| c.low).min().unwrap(),
                close: g[3].close,
                volume: g.iter().map(|c| c.volume).sum(),
            })
            .collect();
        let mut st = Supertrend::new(3, dec!(1), AtrKind::Wilder).unwrap();
        let slow = feed(&mut st, &hours);
        for (h, v) in slow.iter().enumerate() {
            // Known from the 15m candle closing the hour until the next one.
            for idx in (h * 4 + 3..h * 4 + 7).filter(|&i| i < cs.len()) {
                assert_eq!(fast[idx], *v, "hour {h}");
            }
        }
        assert!(fast[..3].iter().all(Option::is_none));
        assert_eq!(on.warm_up(), 20);
    }
}
