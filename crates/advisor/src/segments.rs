//! Neutral test sets from real data (spec F20): the history of one asset
//! cut into complete weeks (or `len_days` days), classified as rising,
//! falling or flat by their return, and split at random within each class
//! into test, calibration and training, the test and calibration sets
//! holding the same number of weeks of each class (neutral: a method can
//! only win there by picking the direction, not by following the trend of
//! the period).

use chrono::{DateTime, Datelike, Duration, TimeDelta, Utc};
use rust_decimal::prelude::ToPrimitive;
use trading::candle::Candle;

/// Move of a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Regime {
    /// Return ≤ −threshold.
    Down,
    /// Return within ±threshold.
    Flat,
    /// Return ≥ +threshold.
    Up,
}

/// Part of the data set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Split {
    /// Training.
    Train,
    /// Calibration (balanced).
    Calibration,
    /// Test (balanced).
    Test,
}

/// One segment of real data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    /// Open time of its first candle.
    pub start: DateTime<Utc>,
    /// End (excluded).
    pub end: DateTime<Utc>,
    /// Return of the segment (last close / first open − 1).
    pub ret: f64,
    /// Rising, falling or flat.
    pub regime: Regime,
    /// Training, calibration or test.
    pub split: Split,
}

fn f(d: rust_decimal::Decimal) -> f64 {
    d.to_f64().unwrap_or(0.0)
}

/// Complete segments of `len_days` days starting on Mondays 00:00 UTC (or
/// every `len_days` days from the first Monday) within `[from, to)`, with
/// no missing candle: (start, end, return).
pub fn cut(
    candles: &[Candle],
    from: DateTime<Utc>,
    to: DateTime<Utc>,
    len_days: i64,
) -> Vec<(DateTime<Utc>, DateTime<Utc>, f64)> {
    let step = TimeDelta::minutes(15);
    let per_segment = (len_days * 96) as usize;
    let mut start = from.date_naive();
    while start.weekday().num_days_from_monday() != 0 {
        start = start.succ_opt().unwrap_or(start);
    }
    let mut t = start.and_hms_opt(0, 0, 0).map_or(from, |x| x.and_utc());
    let mut out = Vec::new();
    while t + Duration::days(len_days) <= to {
        let end = t + Duration::days(len_days);
        if let Ok(i) = candles.binary_search_by_key(&t, |c| c.open_time) {
            let seg = candles.get(i..i + per_segment);
            let complete = seg.is_some_and(|s| {
                s.windows(2)
                    .all(|w| w[1].open_time - w[0].open_time == step)
                    && s.last().is_some_and(|c| c.open_time + step == end)
            });
            if let (true, Some(s)) = (complete, seg) {
                let (o, c) = (f(s[0].open), f(s[per_segment - 1].close));
                if o > 0.0 {
                    out.push((t, end, c / o - 1.0));
                }
            }
        }
        t = end;
    }
    out
}

/// Complete calendar months within `[from, to)` with no missing candle:
/// (start, end, return).
pub fn cut_months(
    candles: &[Candle],
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> Vec<(DateTime<Utc>, DateTime<Utc>, f64)> {
    let step = TimeDelta::minutes(15);
    let first = from.date_naive().with_day(1).unwrap_or(from.date_naive());
    let mut month = if first < from.date_naive() {
        first
            .checked_add_months(chrono::Months::new(1))
            .unwrap_or(first)
    } else {
        first
    };
    let mut out = Vec::new();
    while let Some(next) = month.checked_add_months(chrono::Months::new(1)) {
        let (Some(t), Some(end)) = (month.and_hms_opt(0, 0, 0), next.and_hms_opt(0, 0, 0)) else {
            break;
        };
        let (t, end) = (t.and_utc(), end.and_utc());
        if end > to {
            break;
        }
        let n = ((end - t).num_minutes() / 15) as usize;
        if let Ok(i) = candles.binary_search_by_key(&t, |c| c.open_time)
            && let Some(seg) = candles.get(i..i + n)
            && seg
                .windows(2)
                .all(|w| w[1].open_time - w[0].open_time == step)
            && seg.last().is_some_and(|c| c.open_time + step == end)
        {
            let (o, c) = (f(seg[0].open), f(seg[n - 1].close));
            if o > 0.0 {
                out.push((t, end, c / o - 1.0));
            }
        }
        month = next;
    }
    out
}

/// Candles of `minutes` (a multiple of 15) from sorted 15m candles: the
/// periods aligned on the clock (UTC), complete ones only (a period with a
/// missing candle is dropped).
pub fn aggregate(candles: &[Candle], minutes: i64) -> Vec<Candle> {
    let per = usize::try_from(minutes / 15).unwrap_or(1).max(1);
    if per == 1 {
        return candles.to_vec();
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < candles.len() {
        let start = candles[i].open_time;
        if start.timestamp().rem_euclid(minutes * 60) != 0 {
            i += 1;
            continue;
        }
        let Some(group) = candles.get(i..i + per) else {
            break;
        };
        let last = start + TimeDelta::minutes(minutes - 15);
        if group[per - 1].open_time != last {
            i += 1;
            continue;
        }
        out.push(Candle {
            open_time: start,
            open: group[0].open,
            high: group.iter().map(|c| c.high).max().unwrap_or(group[0].high),
            low: group.iter().map(|c| c.low).min().unwrap_or(group[0].low),
            close: group[per - 1].close,
            volume: group.iter().map(|c| c.volume).sum(),
        });
        i += per;
    }
    out
}

/// The mirror of `candles`: price → `c` / price (a rise becomes a fall of
/// the same log size; high and low swap), volume and times unchanged. The
/// mirrored series is continuous: its indicators can be computed as usual.
pub fn mirror(candles: &[Candle], c: rust_decimal::Decimal) -> Vec<Candle> {
    let inv = |x: rust_decimal::Decimal| if x.is_zero() { x } else { (c / x).round_dp(8) };
    candles
        .iter()
        .map(|k| Candle {
            open_time: k.open_time,
            open: inv(k.open),
            high: inv(k.low),
            low: inv(k.high),
            close: inv(k.close),
            volume: k.volume,
        })
        .collect()
}

/// A well-mixed non-zero state from any seed (splitmix64): nearby seeds
/// give unrelated draws.
fn mix(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) | 1
}

/// Deterministic pseudo-random generator (xorshift).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
    }
}

/// Classify `segments` with `threshold` (e.g. 0.05 = ±5 %) and split them:
/// per class, at random (`seed`), `test` segments to the test set and
/// `calibration` to the calibration set (the same numbers in every class,
/// capped by the smallest class), the others to training. Sorted by time.
pub fn split(
    segments: &[(DateTime<Utc>, DateTime<Utc>, f64)],
    threshold: f64,
    test: usize,
    calibration: usize,
    seed: u64,
) -> Vec<Segment> {
    let regime = |r: f64| {
        if r >= threshold {
            Regime::Up
        } else if r <= -threshold {
            Regime::Down
        } else {
            Regime::Flat
        }
    };
    let mut classes: [Vec<Segment>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for &(start, end, ret) in segments {
        let r = regime(ret);
        classes[r as usize].push(Segment {
            start,
            end,
            ret,
            regime: r,
            split: Split::Train,
        });
    }
    let smallest = classes.iter().map(Vec::len).min().unwrap_or(0);
    let n_test = test.min(smallest);
    let n_cal = calibration.min(smallest.saturating_sub(n_test));
    let mut rng = Rng(mix(seed));
    let mut out = Vec::new();
    for class in &mut classes {
        rng.shuffle(class);
        for (k, s) in class.iter_mut().enumerate() {
            s.split = if k < n_test {
                Split::Test
            } else if k < n_test + n_cal {
                Split::Calibration
            } else {
                Split::Train
            };
        }
        out.extend(class.iter().copied());
    }
    out.sort_by_key(|s| s.start);
    out
}

/// Split `segments` at random (`seed`): `test` to the test set,
/// `calibration` to the calibration set, the others to training (classes
/// recorded with `threshold`, not balanced). Sorted by time.
pub fn split_random(
    segments: &[(DateTime<Utc>, DateTime<Utc>, f64)],
    threshold: f64,
    test: usize,
    calibration: usize,
    seed: u64,
) -> Vec<Segment> {
    let mut v: Vec<Segment> = segments
        .iter()
        .map(|&(start, end, ret)| Segment {
            start,
            end,
            ret,
            regime: if ret >= threshold {
                Regime::Up
            } else if ret <= -threshold {
                Regime::Down
            } else {
                Regime::Flat
            },
            split: Split::Train,
        })
        .collect();
    let mut idx: Vec<usize> = (0..v.len()).collect();
    Rng(mix(seed)).shuffle(&mut idx);
    for (k, &i) in idx.iter().enumerate() {
        v[i].split = if k < test {
            Split::Test
        } else if k < test + calibration {
            Split::Calibration
        } else {
            Split::Train
        };
    }
    v
}

/// The segments as CSV: `start,end,return_pct,regime,split`.
pub fn to_csv(segments: &[Segment]) -> String {
    let mut s = String::from("start,end,return_pct,regime,split\n");
    for g in segments {
        s += &format!(
            "{},{},{:.4},{:?},{:?}\n",
            g.start.format("%Y-%m-%d %H:%M"),
            g.end.format("%Y-%m-%d %H:%M"),
            g.ret * 100.0,
            g.regime,
            g.split
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use rust_decimal::Decimal;

    fn candles(weeks: usize, weekly: impl Fn(usize) -> f64) -> Vec<Candle> {
        // Monday 2024-01-01; within each week a linear move of `weekly(w)`.
        let t0 = Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap();
        let mut price = 100.0;
        let mut out = Vec::new();
        for w in 0..weeks {
            let per = (1.0 + weekly(w)).powf(1.0 / 672.0);
            for k in 0..672 {
                let o = price;
                price *= per;
                let d = |x: f64| Decimal::try_from(x).unwrap().round_dp(8);
                out.push(Candle {
                    open_time: t0 + TimeDelta::minutes(15 * (w * 672 + k) as i64),
                    open: d(o),
                    high: d(o.max(price)),
                    low: d(o.min(price)),
                    close: d(price),
                    volume: d(1.0),
                });
            }
        }
        out
    }

    #[test]
    fn weeks_are_cut_classified_and_split_evenly() {
        // 30 weeks: +10 %, -10 %, +1 % in turn.
        let cs = candles(30, |w| [0.10, -0.10, 0.01][w % 3]);
        let (from, to) = (
            cs[0].open_time,
            cs.last().unwrap().open_time + TimeDelta::minutes(15),
        );
        let segs = cut(&cs, from, to, 7);
        assert_eq!(segs.len(), 30);
        assert!((segs[0].2 - 0.10).abs() < 1e-6 && (segs[1].2 + 0.10).abs() < 1e-6);
        let s = split(&segs, 0.05, 3, 2, 7);
        let count =
            |r: Regime, p: Split| s.iter().filter(|g| g.regime == r && g.split == p).count();
        for r in [Regime::Up, Regime::Down, Regime::Flat] {
            assert_eq!(
                (
                    count(r, Split::Test),
                    count(r, Split::Calibration),
                    count(r, Split::Train)
                ),
                (3, 2, 5)
            );
        }
        assert_eq!(s, split(&segs, 0.05, 3, 2, 7), "deterministic");
        assert!(to_csv(&s).lines().count() == 31);
        // Months: 30 weeks from 2024-01-01 hold 6 complete months.
        assert_eq!(cut_months(&cs, from, to).len(), 6);
        let r = split_random(&cut_months(&cs, from, to), 0.05, 2, 1, 3);
        assert_eq!(r.iter().filter(|g| g.split == Split::Test).count(), 2);
        assert_eq!(
            r.iter().filter(|g| g.split == Split::Calibration).count(),
            1
        );
        // The mirror: a +10 % week becomes a 1 / 1.1 − 1 week; log returns opposite.
        let m = mirror(&cs, Decimal::from(10000));
        let ms = cut(&m, from, to, 7);
        assert!(((1.0 + ms[0].2).ln() + (1.0 + segs[0].2).ln()).abs() < 1e-6);
        assert!(m[5].high >= m[5].low);
        // A missing candle drops its week.
        let mut gapped = cs.clone();
        gapped.remove(700);
        assert_eq!(cut(&gapped, from, to, 7).len(), 29);
    }

    #[test]
    fn aggregate_builds_complete_aligned_periods() {
        use rust_decimal::Decimal;
        let t0 = DateTime::<Utc>::UNIX_EPOCH + TimeDelta::minutes(45); // not aligned on 1 h
        let c = |i: i64, x: i64| Candle {
            open_time: t0 + TimeDelta::minutes(15 * i),
            open: Decimal::from(x),
            high: Decimal::from(x + 2),
            low: Decimal::from(x - 1),
            close: Decimal::from(x + 1),
            volume: Decimal::ONE,
        };
        // 01:00 .. 02:00 complete; 02:00 .. 03:00 misses 02:30.
        let mut v: Vec<Candle> = (0..10).map(|i| c(i, 10 + i)).collect();
        v.remove(7);
        let h = aggregate(&v, 60);
        assert_eq!(h.len(), 1);
        let k = &h[0];
        assert_eq!(
            k.open_time,
            DateTime::<Utc>::UNIX_EPOCH + TimeDelta::hours(1)
        );
        assert_eq!(
            (k.open, k.high, k.low, k.close),
            (
                Decimal::from(11),
                Decimal::from(16),
                Decimal::from(10),
                Decimal::from(15)
            )
        );
        assert_eq!(k.volume, Decimal::from(4));
        assert_eq!(aggregate(&v, 15).len(), v.len());
    }
}
