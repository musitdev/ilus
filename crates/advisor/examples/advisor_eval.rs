//! Validation of the advisor on a test period (spec F18).
//!
//! Trains on `--train`, calibrates on `--calibration`, then on every candle
//! of `--test` (never seen), for each horizon and side:
//! - **calibration**: predicted probability vs observed frequency by bins,
//!   Brier score against the training base rate (skill > 0: better than
//!   always saying the base rate), log loss;
//! - **discrimination**: AUC;
//! - **value**: mean return (in the trade's direction, minus fees) of the
//!   trades proposed when P > 0.55 / 0.60, against every candle;
//! - **excursions**: share of the test candles whose favourable move
//!   reached the predicted quantile (50 / 75 / 90 % → expected 50 / 25 / 10 %);
//! - **target / stop**: predicted P(target before stop) against the observed
//!   frequency, on a subsample.
//!
//! `cargo run --release -p advisor --example advisor_eval -- --candles data/candles/SOLUSDT-15m-2022-2025.csv
//! [--train 2022-01-01:2024-09-01] [--calibration 2024-09-01:2025-01-01] [--test 2025-01-01:2025-05-01]
//! [--target 1.5] [--stop 1]`

use advisor::{Advisor, AdvisorParams, Sample, samples};
use agent::Side;
use agent::candles::from_csv;
use chrono::{DateTime, NaiveDate, Utc};

fn period(s: &str) -> Result<(DateTime<Utc>, DateTime<Utc>), String> {
    let (a, b) = s.split_once(':').ok_or(format!("{s}: FROM:TO expected"))?;
    let d = |x: &str| -> Result<DateTime<Utc>, String> {
        Ok(NaiveDate::parse_from_str(x, "%Y-%m-%d")
            .map_err(|e| format!("{x}: {e}"))?
            .and_hms_opt(0, 0, 0)
            .ok_or("date")?
            .and_utc())
    };
    Ok((d(a)?, d(b)?))
}

/// AUC: probability that a positive scores above a negative (ties: half).
fn auc(pairs: &[(f64, bool)]) -> f64 {
    let mut v = pairs.to_vec();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut rank_sum, mut pos) = (0.0, 0usize);
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j < v.len() && v[j].0 == v[i].0 {
            j += 1;
        }
        let avg = (i + j + 1) as f64 / 2.0; // ranks i+1 .. j
        for item in &v[i..j] {
            if item.1 {
                rank_sum += avg;
                pos += 1;
            }
        }
        i = j;
    }
    let neg = v.len() - pos;
    if pos == 0 || neg == 0 {
        return f64::NAN;
    }
    (rank_sum - (pos * (pos + 1)) as f64 / 2.0) / (pos * neg) as f64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut file = None::<String>;
    let (mut train, mut cal, mut test) = (
        "2022-01-01:2024-09-01".to_string(),
        "2024-09-01:2025-01-01".to_string(),
        "2025-01-01:2025-05-01".to_string(),
    );
    let (mut target, mut stop) = (1.5f64, 1.0f64);
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--candles" => file = Some(v),
            "--train" => train = v,
            "--calibration" => cal = v,
            "--test" => test = v,
            "--target" => target = v.parse()?,
            "--stop" => stop = v.parse()?,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let candles = from_csv(&std::fs::read_to_string(file.ok_or("--candles needed")?)?)?;
    let p = AdvisorParams::default();
    let (tr, ca, te) = (period(&train)?, period(&cal)?, period(&test)?);
    let s_tr = samples(&candles, tr.0, tr.1, &p.horizons)?;
    let s_ca = samples(&candles, ca.0, ca.1, &p.horizons)?;
    let s_te = samples(&candles, te.0, te.1, &p.horizons)?;
    println!(
        "train {} samples ({train}), calibration {} ({cal}), test {} ({test})",
        s_tr.len(),
        s_ca.len(),
        s_te.len()
    );
    let t0 = std::time::Instant::now();
    let adv = Advisor::train(&candles, &s_tr, &s_ca, p.clone())?;
    println!("trained in {:.1} s\n", t0.elapsed().as_secs_f64());
    let fee = 2.0 * p.fee_pct / 100.0;

    for (h, &hz) in p.horizons.iter().enumerate() {
        for side in [Side::Long, Side::Short] {
            let base = {
                let v: Vec<bool> = s_tr
                    .iter()
                    .filter_map(|s| Some(s.outcomes[h]?.ret_for(side) > fee))
                    .collect();
                v.iter().filter(|x| **x).count() as f64 / v.len().max(1) as f64
            };
            let rows: Vec<(&Sample, f64, f64)> = s_te
                .iter()
                .filter_map(|s| {
                    let o = s.outcomes[h]?;
                    Some((s, adv.probabilities(s, side)[h], o.ret_for(side) - fee))
                })
                .collect();
            let n = rows.len() as f64;
            let obs = rows.iter().filter(|r| r.2 > 0.0).count() as f64 / n;
            let brier = rows
                .iter()
                .map(|r| (r.1 - f64::from(u8::from(r.2 > 0.0))).powi(2))
                .sum::<f64>()
                / n;
            let brier0 = rows
                .iter()
                .map(|r| (base - f64::from(u8::from(r.2 > 0.0))).powi(2))
                .sum::<f64>()
                / n;
            let logloss = rows
                .iter()
                .map(|r| {
                    let p = r.1.clamp(1e-6, 1.0 - 1e-6);
                    if r.2 > 0.0 { -p.ln() } else { -(1.0 - p).ln() }
                })
                .sum::<f64>()
                / n;
            let a = auc(&rows.iter().map(|r| (r.1, r.2 > 0.0)).collect::<Vec<_>>());
            let mean_ret = |min: f64| {
                let v: Vec<f64> = rows.iter().filter(|r| r.1 > min).map(|r| r.2).collect();
                (
                    v.iter().sum::<f64>() / v.len().max(1) as f64 * 100.0,
                    v.len(),
                )
            };
            let (all, n_all) = mean_ret(-1.0);
            let (r55, n55) = mean_ret(0.55);
            let (r60, n60) = mean_ret(0.60);
            println!(
                "=== {} h, {:?}: base rate {:.1}% (train) / {:.1}% (test), mean predicted {:.1}%",
                hz / 4,
                side,
                base * 100.0,
                obs * 100.0,
                rows.iter().map(|r| r.1).sum::<f64>() / n * 100.0
            );
            println!(
                "  Brier {brier:.4} vs base rate {brier0:.4} (skill {:+.1}%), log loss {logloss:.4}, AUC {a:.3}",
                (1.0 - brier / brier0) * 100.0
            );
            println!(
                "  mean return (net of fees): all candles {all:+.3}% ({n_all}), P > 0.55 {r55:+.3}% ({n55}), P > 0.60 {r60:+.3}% ({n60})"
            );
            // Calibration bins.
            let mut line = String::from("  calibration (predicted -> observed, count):");
            for lo in [0.0, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65] {
                let hi = if lo == 0.0 {
                    0.40
                } else if lo == 0.65 {
                    1.01
                } else {
                    lo + 0.05
                };
                let b: Vec<&(&Sample, f64, f64)> =
                    rows.iter().filter(|r| r.1 >= lo && r.1 < hi).collect();
                if !b.is_empty() {
                    let mp = b.iter().map(|r| r.1).sum::<f64>() / b.len() as f64;
                    let mo = b.iter().filter(|r| r.2 > 0.0).count() as f64 / b.len() as f64;
                    line += &format!(" {:.0}->{:.0}% ({})", mp * 100.0, mo * 100.0, b.len());
                }
            }
            println!("{line}");
            // Excursion quantiles: share of test candles reaching them.
            let mut reach = vec![0usize; p.quantiles.len()];
            for (s, _, _) in &rows {
                let o = s.outcomes[h].unwrap_or(advisor::Outcome {
                    ret: 0.0,
                    up: 0.0,
                    down: 0.0,
                });
                let a = adv.advise(s, side, None, None);
                let fav = o.excursions(side).0 * 100.0;
                for (k, q) in a.horizons[h].favourable.iter().enumerate() {
                    reach[k] += usize::from(fav >= *q);
                }
            }
            let cov: Vec<String> = p
                .quantiles
                .iter()
                .zip(&reach)
                .map(|(q, r)| {
                    format!(
                        "q{:.0} reached {:.0}% (expected {:.0}%)",
                        q * 100.0,
                        *r as f64 / n * 100.0,
                        (1.0 - q) * 100.0
                    )
                })
                .collect();
            println!("  favourable move: {}", cov.join(", "));
        }
    }

    // Target / stop on a subsample of the test candles, 4 h horizon.
    let h = p.horizons.iter().position(|&x| x == 16).unwrap_or(0);
    println!(
        "\n=== target +{target}% before stop -{stop}%, {} h (one test candle in 16)",
        p.horizons[h] / 4
    );
    for side in [Side::Long, Side::Short] {
        let mut bins: Vec<(f64, f64, usize)> = vec![(0.0, 0.0, 0); 5];
        for s in s_te.iter().step_by(16) {
            let pred = adv.advise(s, side, Some(target), Some(stop)).horizons[h]
                .p_target
                .unwrap_or(0.0);
            // Observed: walk the candles after s.
            let entry = s_te_close(&candles, s.index);
            let mut hit = false;
            for c in candles.iter().skip(s.index + 1).take(p.horizons[h]) {
                let up = to_f(c.high) / entry - 1.0;
                let down = 1.0 - to_f(c.low) / entry;
                let (fav, adv_) = if side == Side::Long {
                    (up, down)
                } else {
                    (down, up)
                };
                if adv_ * 100.0 >= stop {
                    break;
                }
                if fav * 100.0 >= target {
                    hit = true;
                    break;
                }
            }
            let k = ((pred * 5.0) as usize).min(4);
            bins[k].0 += pred;
            bins[k].1 += f64::from(u8::from(hit));
            bins[k].2 += 1;
        }
        let line: Vec<String> = bins
            .iter()
            .filter(|b| b.2 > 0)
            .map(|b| {
                format!(
                    "{:.0}->{:.0}% ({})",
                    b.0 / b.2 as f64 * 100.0,
                    b.1 / b.2 as f64 * 100.0,
                    b.2
                )
            })
            .collect();
        println!(
            "  {side:?}: predicted -> observed (count): {}",
            line.join(", ")
        );
    }
    // The target / stop model ("now") against the historical chance, with
    // random target / stop pairs (as the user would propose), and the
    // choice of the side.
    println!(
        "\n=== P(target before stop): now (model on the current inputs) vs usual (historical paths)"
    );
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut unit = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for (h, &hz) in p.horizons.iter().enumerate() {
        let mut rows = Vec::new(); // (now, usual, hit) for both sides
        let (mut chosen, mut other, mut n_pairs, mut clear, mut clear_win) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for s in s_te.iter().step_by(8) {
            // Target / stop: 0.5 .. 16 volatility units, in %.
            let z = |u: f64| (0.5f64.ln() + (16f64.ln() - 0.5f64.ln()) * u).exp();
            let (t, st) = (z(unit()) * s.sigma * 100.0, z(unit()) * s.sigma * 100.0);
            let mut res = [(0.0, false); 2];
            let mut ok = true;
            for (k, side) in [Side::Long, Side::Short].into_iter().enumerate() {
                let a = adv.advise(s, side, Some(t), Some(st));
                let now = a.horizons[h].p_target_now.unwrap_or(0.0);
                let usual = a.horizons[h].p_target.unwrap_or(0.0);
                let Some(hit) =
                    advisor::hit(&candles, s.index, side, hz, t / 100.0, Some(st / 100.0))
                else {
                    ok = false;
                    break;
                };
                rows.push((now, usual, hit));
                res[k] = (now, hit);
            }
            if !ok {
                continue;
            }
            n_pairs += 1;
            let (best, worst) = if res[0].0 >= res[1].0 {
                (res[0], res[1])
            } else {
                (res[1], res[0])
            };
            chosen += usize::from(best.1);
            other += usize::from(worst.1);
            if best.0 - worst.0 >= 0.10 {
                clear += 1;
                clear_win += usize::from(best.1);
                let _ = worst;
            }
        }
        let n = rows.len() as f64;
        let brier = |k: usize| {
            rows.iter()
                .map(|r| ((if k == 0 { r.0 } else { r.1 }) - f64::from(u8::from(r.2))).powi(2))
                .sum::<f64>()
                / n
        };
        let auc_of = |k: usize| {
            auc(&rows
                .iter()
                .map(|r| (if k == 0 { r.0 } else { r.1 }, r.2))
                .collect::<Vec<_>>())
        };
        println!(
            "  {} h: Brier now {:.4} vs usual {:.4} (skill {:+.1}%), AUC now {:.3} vs usual {:.3}",
            hz / 4,
            brier(0),
            brier(1),
            (1.0 - brier(0) / brier(1)) * 100.0,
            auc_of(0),
            auc_of(1)
        );
        let mut line = String::from("     calibration now (predicted -> observed, count):");
        for k in 0..10 {
            let (lo, hi) = (k as f64 / 10.0, (k + 1) as f64 / 10.0);
            let b: Vec<&(f64, f64, bool)> = rows.iter().filter(|r| r.0 >= lo && r.0 < hi).collect();
            if b.len() >= 20 {
                let mp = b.iter().map(|r| r.0).sum::<f64>() / b.len() as f64;
                let mo = b.iter().filter(|r| r.2).count() as f64 / b.len() as f64;
                line += &format!(" {:.0}->{:.0}% ({})", mp * 100.0, mo * 100.0, b.len());
            }
        }
        println!("{line}");
        println!(
            "     side with the higher P now: target reached {:.1}% of the time, the other side {:.1}% ({n_pairs} proposals); when it is 10 points higher: {:.1}% ({clear})",
            chosen as f64 / n_pairs.max(1) as f64 * 100.0,
            other as f64 / n_pairs.max(1) as f64 * 100.0,
            clear_win as f64 / clear.max(1) as f64 * 100.0
        );
    }
    Ok(())
}

fn to_f(d: rust_decimal::Decimal) -> f64 {
    use rust_decimal::prelude::ToPrimitive;
    d.to_f64().unwrap_or(0.0)
}

fn s_te_close(candles: &[trading::candle::Candle], i: usize) -> f64 {
    to_f(candles[i].close)
}
