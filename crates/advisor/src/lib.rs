//! ilus advisor (spec F18): the user proposes a trade (long or short now,
//! optionally a target and a stop); the advisor answers, for short horizons:
//!
//! - **the probability that the market moves in the trade's direction**:
//!   P(return at the horizon, in the trade's direction, > the fees of an
//!   open and a close), from a calibrated logistic regression per horizon and
//!   side on the features of the candle (past only, `agent::features`,
//!   without the position and news inputs);
//! - **what to expect**: the favourable and adverse excursions (best and
//!   worst move within the horizon) at a few quantiles, learnt in units of
//!   volatility and scaled by the current volatility;
//! - with a target (and a stop): P(target reached, before the stop) within
//!   the horizon, from the historical paths scaled the same way.
//!
//! [`Advisor::train`] fits it on a training period and calibrates it on a
//! later one; [`Advisor::advise`] answers for one candle.

pub mod logistic;
pub mod rules;
pub mod segments;

use agent::Side;
use agent::features::{INPUTS, TargetParams, features};
use chrono::{DateTime, TimeDelta, Utc};
use rust_decimal::prelude::ToPrimitive;
use trading::candle::Candle;

use logistic::{Logistic, Platt, Standardizer};

/// Settings of the advisor.
#[derive(Debug, Clone, PartialEq)]
pub struct AdvisorParams {
    /// Horizons in 15m candles (e.g. 4 = 1 h).
    pub horizons: Vec<usize>,
    /// Fee in % of the position, per open and per close.
    pub fee_pct: f64,
    /// L2 penalty of the logistic regressions.
    pub l2: f64,
    /// Adam steps.
    pub epochs: usize,
    /// Adam rate.
    pub lr: f64,
    /// Quantiles of the excursions reported (e.g. 0.5, 0.75, 0.9).
    pub quantiles: Vec<f64>,
    /// One training candle out of `path_step` is used for the target / stop
    /// probabilities (speed).
    pub path_step: usize,
    /// Random (target, stop) pairs drawn per candle to train the target /
    /// stop model (0: no target / stop model, its answers are 0.5).
    pub hit_pairs: usize,
    /// Importance of each input: multiplies it after standardisation (an
    /// input with a larger factor costs less in the L2 penalty, so it is
    /// used more easily; 0 removes it). `None`: all 1.
    pub scales: Option<Vec<f64>>,
}

impl Default for AdvisorParams {
    /// 1 h, 4 h, 24 h; fee 0.05 %; quantiles 50 / 75 / 90 %.
    fn default() -> Self {
        Self {
            horizons: vec![4, 16, 96],
            fee_pct: 0.05,
            l2: 1e-3,
            epochs: 300,
            lr: 0.05,
            quantiles: vec![0.5, 0.75, 0.9],
            path_step: 4,
            hit_pairs: 3,
            scales: None,
        }
    }
}

/// The inputs of the advisor: the features without position and news.
pub fn input_columns() -> Vec<usize> {
    INPUTS
        .iter()
        .enumerate()
        .filter(|(_, n)| !n.starts_with("pos_") && !n.starts_with("news_"))
        .map(|(i, _)| i)
        .collect()
}

/// What happened after a candle, for one horizon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    /// Return of the close at the horizon.
    pub ret: f64,
    /// Highest high / close − 1 within the horizon.
    pub up: f64,
    /// 1 − lowest low / close within the horizon.
    pub down: f64,
}

impl Outcome {
    /// Return in the direction of `side`.
    pub fn ret_for(&self, side: Side) -> f64 {
        match side {
            Side::Long => self.ret,
            Side::Short => -self.ret,
        }
    }

    /// Favourable and adverse excursions for `side`.
    pub fn excursions(&self, side: Side) -> (f64, f64) {
        match side {
            Side::Long => (self.up, self.down),
            Side::Short => (self.down, self.up),
        }
    }
}

/// One candle of a dataset: its inputs, its volatility and its outcomes.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// Index of the candle in the candles given.
    pub index: usize,
    /// Open time.
    pub time: DateTime<Utc>,
    /// Inputs ([`input_columns`] of the features).
    pub inputs: Vec<f64>,
    /// Volatility: mean absolute 15m log return over the previous day.
    pub sigma: f64,
    /// Outcome per horizon (`None` past the data or across a gap).
    pub outcomes: Vec<Option<Outcome>>,
}

fn f(d: rust_decimal::Decimal) -> f64 {
    d.to_f64().unwrap_or(0.0)
}

/// The samples of the candles of `[from, to)` (the history before `from`
/// warms the indicators up).
pub fn samples(
    candles: &[Candle],
    from: DateTime<Utc>,
    to: DateTime<Utc>,
    horizons: &[usize],
) -> Result<Vec<Sample>, String> {
    samples_with(candles, from, to, horizons, true, None)
}

/// Like [`samples`], with the market inputs or not (`market`) and `extra`
/// inputs per candle time (e.g. the state of the rules, spec F19), appended;
/// candles without extra inputs are skipped when `extra` is given.
pub fn samples_with(
    candles: &[Candle],
    from: DateTime<Utc>,
    to: DateTime<Utc>,
    horizons: &[usize],
    market: bool,
    extra: Option<&std::collections::BTreeMap<DateTime<Utc>, Vec<f64>>>,
) -> Result<Vec<Sample>, String> {
    let cols = if market { input_columns() } else { Vec::new() };
    let vol = INPUTS
        .iter()
        .position(|n| *n == "volatility_96")
        .ok_or("no volatility input")?;
    let rows = features(candles, &[], &[], from, to, &TargetParams::default())?;
    let step = TimeDelta::minutes(15);
    let mut out = Vec::with_capacity(rows.len());
    for r in rows {
        let Ok(i) = candles.binary_search_by_key(&r.time, |c| c.open_time) else {
            continue;
        };
        let close = f(candles[i].close);
        let outcomes = horizons
            .iter()
            .map(|&h| {
                let end = candles.get(i + h)?;
                if end.open_time - candles[i].open_time != step * h as i32 || close <= 0.0 {
                    return None; // past the data, or a gap
                }
                let path = &candles[i + 1..=i + h];
                let hi = path.iter().map(|c| f(c.high)).fold(f64::MIN, f64::max);
                let lo = path.iter().map(|c| f(c.low)).fold(f64::MAX, f64::min);
                Some(Outcome {
                    ret: f(end.close) / close - 1.0,
                    up: hi / close - 1.0,
                    down: 1.0 - lo / close,
                })
            })
            .collect();
        let mut inputs: Vec<f64> = cols.iter().map(|&k| r.inputs[k]).collect();
        if let Some(extra) = extra {
            let Some(x) = extra.get(&r.time) else {
                continue;
            };
            inputs.extend_from_slice(x);
        }
        out.push(Sample {
            index: i,
            time: r.time,
            inputs,
            sigma: r.inputs[vol].max(1e-6),
            outcomes,
        });
    }
    Ok(out)
}

/// The three outcomes of a target / stop within a horizon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Odds {
    /// P(target reached first).
    pub target: f64,
    /// P(stop reached first).
    pub stop: f64,
    /// P(neither within the horizon).
    pub neither: f64,
    /// Mean return (%, in the trade's direction) at the horizon when neither
    /// was reached.
    pub neither_return_pct: f64,
}

impl Odds {
    /// Expected value per trade (% of the position, before leverage): the
    /// target, the stop or the return at the horizon, minus the fees of an
    /// open and a close (`fee_pct` each).
    pub fn expected_value(&self, target_pct: f64, stop_pct: f64, fee_pct: f64) -> f64 {
        self.target * target_pct - self.stop * stop_pct + self.neither * self.neither_return_pct
            - 2.0 * fee_pct
    }

    /// The win rate that breaks even (ignoring the "neither" case): (stop +
    /// fees) / (target + stop).
    pub fn breakeven(target_pct: f64, stop_pct: f64, fee_pct: f64) -> f64 {
        (stop_pct + 2.0 * fee_pct) / (target_pct + stop_pct)
    }
}

/// The answer for one horizon.
#[derive(Debug, Clone, PartialEq)]
pub struct HorizonAdvice {
    /// Horizon in candles.
    pub candles: usize,
    /// P(return in the trade's direction > the fees), calibrated.
    pub p_direction: f64,
    /// Favourable excursion (%) at each quantile of the settings.
    pub favourable: Vec<f64>,
    /// Adverse excursion (%) at each quantile of the settings.
    pub adverse: Vec<f64>,
    /// P(target reached before the stop) within the horizon, if a target
    /// was given (without a stop: P(target reached)), from the historical
    /// paths scaled by volatility (the usual chance, whatever the context).
    pub p_target: Option<f64>,
    /// P(target reached before the stop) **now**: from the target / stop
    /// model on the current inputs (a target and a stop given).
    pub p_target_now: Option<f64>,
}

/// The answer for a proposed trade.
#[derive(Debug, Clone, PartialEq)]
pub struct Advice {
    /// The candle (its close is the entry).
    pub time: DateTime<Utc>,
    /// Current volatility (mean absolute 15m return over a day, %).
    pub sigma_pct: f64,
    /// Per horizon.
    pub horizons: Vec<HorizonAdvice>,
}

/// Models and statistics of one horizon and side.
#[derive(Debug, Clone)]
struct SideModel {
    model: Logistic,
    platt: Platt,
    /// P(target before stop | inputs, target, stop): logistic on the inputs
    /// and the target / stop in units of volatility, calibrated.
    hit: Logistic,
    hit_platt: Platt,
    /// Sorted favourable / adverse excursions in units of volatility.
    favourable: Vec<f64>,
    adverse: Vec<f64>,
}

/// The trained advisor.
#[derive(Debug, Clone)]
pub struct Advisor {
    p: AdvisorParams,
    st: Standardizer,
    /// Per horizon: (long, short).
    models: Vec<(SideModel, SideModel)>,
    /// Training candles and samples (for the target / stop probabilities).
    candles: Vec<Candle>,
    paths: Vec<(usize, f64)>,
}

/// Smallest and largest target / stop in units of volatility drawn to train
/// the target / stop model (log-uniform).
const HIT_RANGE: (f64, f64) = (0.5, 16.0);

/// Deterministic pseudo-random numbers in [0, 1) (xorshift).
struct Xorshift(u64);

impl Xorshift {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Log-uniform in `HIT_RANGE`.
    fn z(&mut self) -> f64 {
        let (a, b) = (HIT_RANGE.0.ln(), HIT_RANGE.1.ln());
        (a + (b - a) * self.unit()).exp()
    }
}

/// Did the price reach the target before the stop (fractions of the entry)
/// within `horizon` candles after `i`? On a candle reaching both, the stop
/// counts first. `None`: not enough candles.
pub fn hit(
    candles: &[Candle],
    i: usize,
    side: Side,
    horizon: usize,
    target: f64,
    stop: Option<f64>,
) -> Option<bool> {
    let entry = f(candles.get(i)?.close);
    let path = candles.get(i + 1..=i + horizon)?;
    if entry <= 0.0 {
        return None;
    }
    for c in path {
        let (up, down) = (f(c.high) / entry - 1.0, 1.0 - f(c.low) / entry);
        let (fav, adv) = if side == Side::Long {
            (up, down)
        } else {
            (down, up)
        };
        if stop.is_some_and(|s| adv >= s) {
            return Some(false);
        }
        if fav >= target {
            return Some(true);
        }
    }
    Some(false)
}

/// Inputs of the target / stop model: the standardised inputs and the
/// target / stop in units of volatility (logs and their difference).
fn hit_inputs(x: &[f64], tz: f64, sz: f64) -> Vec<f64> {
    let mut v = x.to_vec();
    v.extend([tz.ln(), sz.ln(), tz.ln() - sz.ln()]);
    v
}

/// `x` times `scales` (element by element), unchanged without scales.
fn scale(mut x: Vec<f64>, scales: Option<&[f64]>) -> Vec<f64> {
    if let Some(s) = scales {
        for (v, k) in x.iter_mut().zip(s) {
            *v *= k;
        }
    }
    x
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let k = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[k.min(sorted.len() - 1)]
}

impl Advisor {
    /// Train on the samples of `train` and calibrate on those of
    /// `calibration` (both from [`samples`] with `p.horizons`); `candles` are
    /// the candles of the training samples (for the paths).
    pub fn train(
        candles: &[Candle],
        train: &[Sample],
        calibration: &[Sample],
        p: AdvisorParams,
    ) -> Result<Self, String> {
        if train.is_empty() || calibration.is_empty() {
            return Err("advisor: empty training or calibration set".into());
        }
        let st = Standardizer::fit(&train.iter().map(|s| s.inputs.clone()).collect::<Vec<_>>());
        let fee = 2.0 * p.fee_pct / 100.0;
        let prep = |v: &[f64]| scale(st.apply(v), p.scales.as_deref());
        let mut models = Vec::new();
        for h in 0..p.horizons.len() {
            let fit_side = |side: Side| -> SideModel {
                let rows: Vec<(&Sample, Outcome)> = train
                    .iter()
                    .filter_map(|s| Some((s, s.outcomes[h]?)))
                    .collect();
                let x: Vec<Vec<f64>> = rows.iter().map(|(s, _)| prep(&s.inputs)).collect();
                let y: Vec<f64> = rows
                    .iter()
                    .map(|(_, o)| f64::from(u8::from(o.ret_for(side) > fee)))
                    .collect();
                let model = Logistic::fit(&x, &y, p.l2, p.epochs, p.lr);
                let cal: Vec<(&Sample, Outcome)> = calibration
                    .iter()
                    .filter_map(|s| Some((s, s.outcomes[h]?)))
                    .collect();
                let scores: Vec<f64> = cal
                    .iter()
                    .map(|(s, _)| model.score(&prep(&s.inputs)))
                    .collect();
                let yc: Vec<f64> = cal
                    .iter()
                    .map(|(_, o)| f64::from(u8::from(o.ret_for(side) > fee)))
                    .collect();
                let platt = Platt::fit(&scores, &yc);
                let mut favourable: Vec<f64> = rows
                    .iter()
                    .map(|(s, o)| o.excursions(side).0 / s.sigma)
                    .collect();
                let mut adverse: Vec<f64> = rows
                    .iter()
                    .map(|(s, o)| o.excursions(side).1 / s.sigma)
                    .collect();
                favourable.sort_by(f64::total_cmp);
                adverse.sort_by(f64::total_cmp);
                // Target / stop model: random pairs on the paths.
                let horizon = p.horizons[h];
                let pairs = |set: &[Sample], seed: u64| -> (Vec<Vec<f64>>, Vec<f64>) {
                    let mut rng = Xorshift(seed);
                    let (mut x, mut y) = (Vec::new(), Vec::new());
                    for s in set.iter().step_by(p.path_step.max(1)) {
                        let xs = prep(&s.inputs);
                        for _ in 0..p.hit_pairs {
                            let (tz, sz) = (rng.z(), rng.z());
                            if let Some(ok) = hit(
                                candles,
                                s.index,
                                side,
                                horizon,
                                tz * s.sigma,
                                Some(sz * s.sigma),
                            ) {
                                x.push(hit_inputs(&xs, tz, sz));
                                y.push(f64::from(u8::from(ok)));
                            }
                        }
                    }
                    (x, y)
                };
                let seed = 0x9E37_79B9_7F4A_7C15 ^ (h as u64 * 2 + u64::from(side == Side::Short));
                let (hx, hy) = pairs(train, seed);
                let hit_model = Logistic::fit(&hx, &hy, p.l2, p.epochs, p.lr);
                let (cx, cy) = pairs(calibration, seed ^ 0xABCD);
                let hit_scores: Vec<f64> = cx.iter().map(|r| hit_model.score(r)).collect();
                let hit_platt = Platt::fit(&hit_scores, &cy);
                SideModel {
                    model,
                    platt,
                    hit: hit_model,
                    hit_platt,
                    favourable,
                    adverse,
                }
            };
            models.push((fit_side(Side::Long), fit_side(Side::Short)));
        }
        let paths = train
            .iter()
            .step_by(p.path_step.max(1))
            .map(|s| (s.index, s.sigma))
            .collect();
        Ok(Self {
            p,
            st,
            models,
            candles: candles.to_vec(),
            paths,
        })
    }

    /// Settings.
    pub fn params(&self) -> &AdvisorParams {
        &self.p
    }

    /// Standardised inputs times their importance.
    fn prep(&self, inputs: &[f64]) -> Vec<f64> {
        scale(self.st.apply(inputs), self.p.scales.as_deref())
    }

    /// The calibrated probabilities of a sample for `side` (per horizon).
    pub fn probabilities(&self, sample: &Sample, side: Side) -> Vec<f64> {
        let x = self.prep(&sample.inputs);
        self.models
            .iter()
            .map(|(l, s)| {
                let m = if side == Side::Long { l } else { s };
                m.platt.prob(m.model.score(&x))
            })
            .collect()
    }

    /// P(target reached, before the stop if any) within `horizon` candles,
    /// on the training paths, target and stop in units of volatility
    /// (`target_z`, `stop_z`). On a candle reaching both, the stop counts
    /// first.
    fn p_target(&self, side: Side, horizon: usize, target_z: f64, stop_z: Option<f64>) -> f64 {
        let (mut hits, mut n) = (0usize, 0usize);
        for &(i, sigma) in &self.paths {
            let Some(path) = self.candles.get(i + 1..=i + horizon) else {
                continue;
            };
            let entry = f(self.candles[i].close);
            if entry <= 0.0 {
                continue;
            }
            n += 1;
            for c in path {
                let (up, down) = (f(c.high) / entry - 1.0, 1.0 - f(c.low) / entry);
                let (fav, adv) = if side == Side::Long {
                    (up, down)
                } else {
                    (down, up)
                };
                if stop_z.is_some_and(|s| adv / sigma >= s) {
                    break;
                }
                if fav / sigma >= target_z {
                    hits += 1;
                    break;
                }
            }
        }
        if n == 0 { 0.0 } else { hits as f64 / n as f64 }
    }

    /// The three outcomes of a target / stop (in % of the entry) for `side`
    /// within horizon index `h`, on the training paths scaled by volatility
    /// (the reliable, calibrated estimate): target reached first, stop
    /// reached first (on a candle reaching both, the stop), neither; and the
    /// mean return (in the trade's direction, %) at the horizon when neither
    /// was reached.
    pub fn odds(
        &self,
        sample: &Sample,
        side: Side,
        h: usize,
        target_pct: f64,
        stop_pct: f64,
    ) -> Odds {
        let horizon = self.p.horizons[h];
        let (tz, sz) = (
            target_pct / 100.0 / sample.sigma,
            stop_pct / 100.0 / sample.sigma,
        );
        let (mut t, mut st, mut n, mut rest) = (0usize, 0usize, 0usize, 0.0f64);
        for &(i, sigma) in &self.paths {
            let Some(path) = self.candles.get(i + 1..=i + horizon) else {
                continue;
            };
            let entry = f(self.candles[i].close);
            if entry <= 0.0 {
                continue;
            }
            n += 1;
            let mut done = false;
            for c in path {
                let (up, down) = (f(c.high) / entry - 1.0, 1.0 - f(c.low) / entry);
                let (fav, adv) = if side == Side::Long {
                    (up, down)
                } else {
                    (down, up)
                };
                if adv / sigma >= sz {
                    st += 1;
                    done = true;
                    break;
                }
                if fav / sigma >= tz {
                    t += 1;
                    done = true;
                    break;
                }
            }
            if !done && let Some(last) = path.last() {
                let r = f(last.close) / entry - 1.0;
                let r = if side == Side::Long { r } else { -r };
                rest += r / sigma; // in volatility units
            }
        }
        let n_f = n.max(1) as f64;
        let neither = n - t - st;
        Odds {
            target: t as f64 / n_f,
            stop: st as f64 / n_f,
            neither: neither as f64 / n_f,
            neither_return_pct: if neither == 0 {
                0.0
            } else {
                rest / neither as f64 * sample.sigma * 100.0
            },
        }
    }

    /// Expected moves within horizon index `h` (%, at the quantiles of the
    /// settings): (up moves, down moves), in units of the current volatility
    /// of `sample` (reliable: calibrated on unseen periods).
    pub fn moves(&self, sample: &Sample, h: usize) -> (Vec<f64>, Vec<f64>) {
        let m = &self.models[h].0; // long: favourable = up, adverse = down
        let q = |v: &[f64]| {
            self.p
                .quantiles
                .iter()
                .map(|&q| quantile(v, q) * sample.sigma * 100.0)
                .collect()
        };
        (q(&m.favourable), q(&m.adverse))
    }

    /// P(target before stop) now: the target / stop model of horizon index
    /// `h` on `sample` (target and stop in % of the entry).
    pub fn p_hit(
        &self,
        sample: &Sample,
        side: Side,
        h: usize,
        target_pct: f64,
        stop_pct: f64,
    ) -> f64 {
        let (l, s) = &self.models[h];
        let m = if side == Side::Long { l } else { s };
        let sigma = sample.sigma;
        let x = hit_inputs(
            &self.prep(&sample.inputs),
            target_pct / 100.0 / sigma,
            stop_pct / 100.0 / sigma,
        );
        m.hit_platt.prob(m.hit.score(&x))
    }

    /// Advice for opening `side` at the close of `sample`'s candle, with an
    /// optional target and stop in % of the entry.
    pub fn advise(
        &self,
        sample: &Sample,
        side: Side,
        target_pct: Option<f64>,
        stop_pct: Option<f64>,
    ) -> Advice {
        let probs = self.probabilities(sample, side);
        let sigma = sample.sigma;
        let horizons = self
            .p
            .horizons
            .iter()
            .enumerate()
            .map(|(h, &candles)| {
                let (l, s) = &self.models[h];
                let m = if side == Side::Long { l } else { s };
                let q = |v: &[f64]| {
                    self.p
                        .quantiles
                        .iter()
                        .map(|&q| quantile(v, q) * sigma * 100.0)
                        .collect()
                };
                HorizonAdvice {
                    candles,
                    p_direction: probs[h],
                    favourable: q(&m.favourable),
                    adverse: q(&m.adverse),
                    p_target: target_pct.map(|t| {
                        self.p_target(
                            side,
                            candles,
                            t / 100.0 / sigma,
                            stop_pct.map(|s| s / 100.0 / sigma),
                        )
                    }),
                    p_target_now: match (target_pct, stop_pct) {
                        (Some(t), Some(st)) => Some(self.p_hit(sample, side, h, t, st)),
                        _ => None,
                    },
                }
            })
            .collect();
        Advice {
            time: sample.time,
            sigma_pct: sigma * 100.0,
            horizons,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use rust_decimal::Decimal;

    /// 15m candles with closes following `price(i)`, high / low ±0.5 %.
    fn candles(n: usize, price: impl Fn(usize) -> f64) -> Vec<Candle> {
        let t0 = Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap();
        (0..n)
            .map(|i| {
                let c = price(i);
                let d = |x: f64| Decimal::try_from(x).unwrap().round_dp(6);
                Candle {
                    open_time: t0 + TimeDelta::minutes(15 * i as i64),
                    open: d(c),
                    high: d(c * 1.005),
                    low: d(c * 0.995),
                    close: d(c),
                    volume: d(100.0 + (i % 5) as f64),
                }
            })
            .collect()
    }

    #[test]
    fn outcomes_excursions_and_gaps() {
        let cs = candles(500, |i| 100.0 + i as f64 * 0.1);
        let s = samples(&cs, cs[300].open_time, cs[400].open_time, &[4]).unwrap();
        assert_eq!(s.len(), 100);
        let o = s[0].outcomes[0].unwrap();
        // Rising 0.1 per candle from 130: +0.4 at the horizon.
        assert!((o.ret - 0.4 / 130.0).abs() < 1e-9);
        assert!((o.up - (130.4 * 1.005 / 130.0 - 1.0)).abs() < 1e-6);
        assert!((o.down - (1.0 - 130.1 * 0.995 / 130.0)).abs() < 1e-6);
        assert_eq!(o.excursions(Side::Short), (o.down, o.up));
        assert_eq!(s[0].inputs.len(), input_columns().len());
        // A gap: the horizon spanning it has no outcome.
        let mut gapped = cs.clone();
        gapped.remove(305);
        let g = samples(&gapped, gapped[300].open_time, gapped[302].open_time, &[4]).unwrap();
        // 300 -> 304 is before the gap; 301 -> 305 spans it (5 candles of time).
        assert!(g[0].outcomes[0].is_some());
        assert!(g[1].outcomes[0].is_none());
    }

    #[test]
    fn a_predictable_market_is_learnt_and_targets_follow_volatility() {
        // A wave: after a rise the rise goes on (a deterministic pattern).
        let cs = candles(6000, |i| 100.0 * (1.0 + 0.2 * ((i as f64) / 60.0).sin()));
        let t = |k: usize| cs[k].open_time;
        let train = samples(&cs, t(300), t(4000), &[4, 16]).unwrap();
        let cal = samples(&cs, t(4000), t(5000), &[4, 16]).unwrap();
        let test = samples(&cs, t(5000), t(5800), &[4, 16]).unwrap();
        let p = AdvisorParams {
            horizons: vec![4, 16],
            epochs: 150,
            ..AdvisorParams::default()
        };
        let adv = Advisor::train(&cs, &train, &cal, p).unwrap();
        let (mut ok, mut n) = (0, 0);
        for s in &test {
            let Some(o) = s.outcomes[0] else { continue };
            if o.ret.abs() > 0.002 {
                n += 1;
                ok += usize::from((adv.probabilities(s, Side::Long)[0] > 0.5) == (o.ret > 0.0));
            }
        }
        assert!(ok as f64 / n as f64 > 0.8, "{ok} / {n}");
        let a = adv.advise(&test[0], Side::Long, Some(1.0), Some(1.0));
        assert_eq!(a.horizons.len(), 2);
        let h = &a.horizons[1];
        assert!(
            h.favourable.windows(2).all(|w| w[0] <= w[1]),
            "quantiles increase"
        );
        assert!(h.p_target.is_some_and(|p| (0.0..=1.0).contains(&p)));
        // The three outcomes sum to 1; a wider stop is hit less often.
        let o = adv.odds(&test[0], Side::Long, 1, 1.0, 1.0);
        assert!((o.target + o.stop + o.neither - 1.0).abs() < 1e-9);
        let wide = adv.odds(&test[0], Side::Long, 1, 1.0, 5.0);
        assert!(wide.stop <= o.stop);
        let ev = o.expected_value(1.0, 1.0, 0.05);
        assert!((ev - (o.target - o.stop + o.neither * o.neither_return_pct - 0.1)).abs() < 1e-9);
        assert!((Odds::breakeven(2.0, 1.0, 0.05) - 1.1 / 3.0).abs() < 1e-12);
        let (up, down) = adv.moves(&test[0], 1);
        assert_eq!((up.len(), down.len()), (3, 3));
        // A target 10 times further is reached less often.
        let far = adv.advise(&test[0], Side::Long, Some(10.0), Some(1.0));
        assert!(far.horizons[1].p_target.unwrap() <= h.p_target.unwrap());
    }
}
