//! Evaluation on real + mirrored months (spec F21): a test with no drift
//! and no selection.
//!
//! The candles of one asset and their mirror (price → C / price: every rise
//! a fall of the same log size) are cut into complete calendar months; the
//! months are split at random into test, calibration and training, each
//! month used twice (real and mirrored), so the training sees as much fall
//! as rise and the test has no drift. An outcome whose horizon goes past
//! the end of its month is not used. Per horizon, for each method, the
//! side-choice gap in **log returns** (chosen side − other side, points of
//! %): on real + mirror always long is exactly 0. Overall with a 95 %
//! interval and p (block bootstrap of the days), real and mirrored
//! separately, and per class of the month (rising ≥ +10 %, falling ≤ −10 %,
//! flat). Methods: the data model, the rules model (the agent's rule
//! states, weighted), market + rules, always long, 24 h momentum, price vs
//! EMA 50, the agent's raw vote.
//!
//! `cargo run --release -p advisor --example mirror_eval -- --candles data/candles/SOLUSDT-15m-all.csv
//! --rules runs/neuro-1/network.txt [--from 2020-09-01] [--to 2025-11-01] [--test 12]
//! [--calibration 8] [--threshold 10] [--seed 1] [--folds K]`
//!
//! `--folds K` (K ≥ 2): cross-validation over the months: they are split
//! into K groups; each group is tested by models trained on the others
//! (`--calibration` months of them calibrate), and every month is tested
//! once (real and mirrored).

use std::collections::BTreeMap;

use advisor::rules::{RuleInputs, read_rules, rule_inputs};
use advisor::segments::{Regime, Segment, Split, cut_months, mirror, split_random};
use advisor::{Advisor, AdvisorParams, Sample, input_columns, samples_with};
use agent::Side;
use agent::candles::from_csv;
use chrono::{DateTime, NaiveDate, TimeDelta, Utc};
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use trading::candle::Candle;

/// One series (real or mirrored) and its rule inputs.
struct Series {
    candles: Vec<Candle>,
    rules: RuleInputs,
    /// Months of this series (same dates as the real ones, own returns).
    months: Vec<Segment>,
}

/// A test sample: its series, the class of its month.
struct Row {
    series: usize,
    sample: Sample,
    regime: Regime,
}

fn bootstrap(daily: &[f64], draws: usize) -> (f64, f64, f64) {
    if daily.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let n = daily.len();
    let mut means: Vec<f64> = (0..draws)
        .map(|_| {
            (0..n)
                .map(|_| daily[(next() % n as u64) as usize])
                .sum::<f64>()
                / n as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    let q = |p: f64| means[((draws - 1) as f64 * p) as usize];
    (
        q(0.025),
        q(0.975),
        means.iter().filter(|m| **m <= 0.0).count() as f64 / draws as f64,
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut file, mut rules_file) = (None::<String>, None::<String>);
    let (mut from, mut to) = ("2020-09-01".to_string(), "2025-11-01".to_string());
    let (mut n_test, mut n_cal, mut threshold, mut seed) = (12usize, 8usize, 10.0f64, 1u64);
    let mut folds = 0usize;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--candles" => file = Some(v),
            "--rules" => rules_file = Some(v),
            "--from" => from = v,
            "--to" => to = v,
            "--test" => n_test = v.parse()?,
            "--calibration" => n_cal = v.parse()?,
            "--threshold" => threshold = v.parse()?,
            "--seed" => seed = v.parse()?,
            "--folds" => folds = v.parse()?,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let day = |x: &str| -> Result<DateTime<Utc>, String> {
        Ok(NaiveDate::parse_from_str(x, "%Y-%m-%d")
            .map_err(|e| format!("{x}: {e}"))?
            .and_hms_opt(0, 0, 0)
            .ok_or("date")?
            .and_utc())
    };
    let (from, to) = (day(&from)?, day(&to)?);
    let real: Vec<Candle> = from_csv(&std::fs::read_to_string(file.ok_or("--candles needed")?)?)?;
    let agent = read_rules(&std::fs::read_to_string(
        rules_file.ok_or("--rules needed")?,
    )?)?;
    let mirrored = mirror(&real, Decimal::from(10_000));
    let months = split_random(
        &cut_months(&real, from, to),
        threshold / 100.0,
        n_test,
        n_cal,
        seed,
    );
    let mut series = Vec::new();
    for candles in [real, mirrored] {
        let rules = rule_inputs(&agent, &candles, from, to)?;
        // The same months, with the returns (and classes) of this series.
        let own = cut_months(&candles, from, to);
        let ms = months
            .iter()
            .filter_map(|m| {
                let ret = own.iter().find(|o| o.0 == m.start)?.2;
                let regime = if ret >= threshold / 100.0 {
                    Regime::Up
                } else if ret <= -threshold / 100.0 {
                    Regime::Down
                } else {
                    Regime::Flat
                };
                Some(Segment { ret, regime, ..*m })
            })
            .collect();
        series.push(Series {
            candles,
            rules,
            months: ms,
        });
    }
    let count = |p: Split| months.iter().filter(|m| m.split == p).count();
    println!(
        "{} complete months ({} test, {} calibration, {} training), each real and mirrored",
        months.len(),
        count(Split::Test),
        count(Split::Calibration),
        count(Split::Train)
    );
    let tests: Vec<String> = months
        .iter()
        .filter(|m| m.split == Split::Test)
        .map(|m| format!("{} {:+.0}%", m.start.format("%Y-%m"), m.ret * 100.0))
        .collect();
    if folds > 1 {
        println!("cross-validation: {folds} folds, every month tested once (real and mirrored)");
    } else {
        println!("test months (real): {}", tests.join(", "));
    }

    let base = AdvisorParams {
        hit_pairs: 0,
        ..AdvisorParams::default()
    };
    let step = TimeDelta::minutes(15);
    // Samples of a part of a series (months assigned by `assign`), outcomes
    // inside their month.
    let part = |sr: &Series,
                assign: &BTreeMap<DateTime<Utc>, Split>,
                want: Split,
                market: bool,
                rules_in: bool|
     -> Result<Vec<(Sample, Regime)>, String> {
        let mut out = Vec::new();
        for m in sr
            .months
            .iter()
            .filter(|m| assign.get(&m.start) == Some(&want))
        {
            let ex = if rules_in {
                Some(&sr.rules.inputs)
            } else {
                None
            };
            for mut s in samples_with(&sr.candles, m.start, m.end, &base.horizons, market, ex)? {
                for (h, &hz) in base.horizons.iter().enumerate() {
                    if s.time + step * (hz as i32 + 1) > m.end {
                        s.outcomes[h] = None;
                    }
                }
                out.push((s, m.regime));
            }
        }
        Ok(out)
    };

    // Assignments: one random split, or K folds (every month tested once:
    // its fold is the test, `--calibration` months of the others calibrate,
    // the rest trains).
    let assignments: Vec<BTreeMap<DateTime<Utc>, Split>> = if folds > 1 {
        let mut order: Vec<usize> = (0..months.len()).collect();
        let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for i in (1..order.len()).rev() {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            order.swap(i, (st % (i as u64 + 1)) as usize);
        }
        (0..folds)
            .map(|f| {
                let mut a = BTreeMap::new();
                let mut cal_left = n_cal;
                for (rank, &i) in order.iter().enumerate() {
                    let split = if rank % folds == f {
                        Split::Test
                    } else if cal_left > 0 {
                        cal_left -= 1;
                        Split::Calibration
                    } else {
                        Split::Train
                    };
                    a.insert(months[i].start, split);
                }
                a
            })
            .collect()
    } else {
        vec![months.iter().map(|m| (m.start, m.split)).collect()]
    };
    let n_market = input_columns().len();
    let scales = series[0].rules.scales.clone();
    let configs: Vec<(&str, bool, bool, Option<Vec<f64>>)> = vec![
        ("data model", true, false, None),
        ("rules model", false, true, Some(scales.clone())),
        (
            "market + rules",
            true,
            true,
            Some(std::iter::repeat_n(1.0, n_market).chain(scales).collect()),
        ),
    ];
    // Test rows (market inputs: the candles and outcomes of every method) and,
    // per model, per horizon, per test row: the side chosen.
    let mut rows: Vec<Row> = Vec::new();
    let mut methods: Vec<(String, Vec<Vec<Option<Side>>>)> = configs
        .iter()
        .map(|c| (c.0.to_string(), vec![Vec::new(); base.horizons.len()]))
        .collect();
    for (fold, assign) in assignments.iter().enumerate() {
        let first_row = rows.len();
        for (k, sr) in series.iter().enumerate() {
            for (s, r) in part(sr, assign, Split::Test, true, false)? {
                rows.push(Row {
                    series: k,
                    sample: s,
                    regime: r,
                });
            }
        }
        for (ci, (name, market, rules_in, sc)) in configs.iter().enumerate() {
            let (mut tr, mut ca) = (Vec::new(), Vec::new());
            let mut tests: Vec<BTreeMap<DateTime<Utc>, Sample>> = Vec::new();
            for sr in &series {
                tr.extend(
                    part(sr, assign, Split::Train, *market, *rules_in)?
                        .into_iter()
                        .map(|(s, _)| s),
                );
                ca.extend(
                    part(sr, assign, Split::Calibration, *market, *rules_in)?
                        .into_iter()
                        .map(|(s, _)| s),
                );
                tests.push(
                    part(sr, assign, Split::Test, *market, *rules_in)?
                        .into_iter()
                        .map(|(s, _)| (s.time, s))
                        .collect(),
                );
            }
            eprintln!(
                "fold {}/{}: {name}: {} training, {} calibration candles (real + mirror)",
                fold + 1,
                assignments.len(),
                tr.len(),
                ca.len()
            );
            let p = AdvisorParams {
                scales: sc.clone(),
                ..base.clone()
            };
            let adv = Advisor::train(&series[0].candles, &tr, &ca, p)?;
            let n_h = base.horizons.len();
            for (h, picks) in methods[ci].1.iter_mut().enumerate().take(n_h) {
                for r in &rows[first_row..] {
                    let pick = tests[r.series].get(&r.sample.time).map(|s| {
                        if adv.probabilities(s, Side::Long)[h]
                            >= adv.probabilities(s, Side::Short)[h]
                        {
                            Side::Long
                        } else {
                            Side::Short
                        }
                    });
                    picks.push(pick);
                }
            }
        }
    }
    // Baselines, on each row's own series.
    let closes: Vec<Vec<f64>> = series
        .iter()
        .map(|sr| {
            sr.candles
                .iter()
                .map(|c| c.close.to_f64().unwrap_or(0.0))
                .collect()
        })
        .collect();
    let ema50: Vec<Vec<f64>> = closes
        .iter()
        .map(|c| {
            let k = 2.0 / 51.0;
            let mut e = vec![0.0; c.len()];
            for i in 0..c.len() {
                e[i] = if i == 0 {
                    c[0]
                } else {
                    c[i] * k + e[i - 1] * (1.0 - k)
                };
            }
            e
        })
        .collect();
    let side = |b: bool| if b { Side::Long } else { Side::Short };
    let pick = |f: &dyn Fn(&Row) -> Option<Side>| -> Vec<Vec<Option<Side>>> {
        (0..base.horizons.len())
            .map(|_| rows.iter().map(f).collect())
            .collect()
    };
    methods.push(("always long".into(), pick(&|_| Some(Side::Long))));
    methods.push((
        "24 h momentum".into(),
        pick(&|r| {
            let (c, i) = (&closes[r.series], r.sample.index);
            (i >= 96).then(|| side(c[i] >= c[i - 96]))
        }),
    ));
    methods.push((
        "price vs EMA 50".into(),
        pick(&|r| {
            Some(side(
                closes[r.series][r.sample.index] >= ema50[r.series][r.sample.index],
            ))
        }),
    ));
    methods.push((
        "agent vote".into(),
        pick(&|r| {
            series[r.series]
                .rules
                .inputs
                .get(&r.sample.time)
                .map(|v| side(v[agent::neural::RULES.len() * 4] >= 0.0))
        }),
    ));

    println!(
        "\ngap = log return of the chosen side − the other side, points of %; [95 %] p; * p < 0.05"
    );
    println!("(on real + mirror, always long is exactly 0)\n");
    for (h, &hz) in base.horizons.iter().enumerate() {
        println!("=== {} h", hz / 4);
        println!(
            "{:<16} {:>34} {:>8} {:>8} {:>8} {:>8} {:>8}",
            "method", "real + mirror", "real", "mirror", "rising", "falling", "flat"
        );
        for (name, per_h) in &methods {
            let mut cells = Vec::new();
            let filters: [&dyn Fn(&Row) -> bool; 6] = [
                &|_| true,
                &|r| r.series == 0,
                &|r| r.series == 1,
                &|r| r.regime == Regime::Up,
                &|r| r.regime == Regime::Down,
                &|r| r.regime == Regime::Flat,
            ];
            for (k, keep) in filters.iter().enumerate() {
                let mut days: BTreeMap<(usize, chrono::NaiveDate), (f64, f64)> = BTreeMap::new();
                let (mut gap, mut n) = (0.0f64, 0.0f64);
                for (r, sd) in rows.iter().zip(&per_h[h]) {
                    if !keep(r) {
                        continue;
                    }
                    let (Some(o), Some(sd)) = (r.sample.outcomes[h], sd) else {
                        continue;
                    };
                    let l = (1.0 + o.ret).ln();
                    let g = if *sd == Side::Long { 2.0 * l } else { -2.0 * l };
                    gap += g;
                    n += 1.0;
                    let d = days
                        .entry((r.series, r.sample.time.date_naive()))
                        .or_insert((0.0, 0.0));
                    d.0 += g;
                    d.1 += 1.0;
                }
                let mean = gap / n.max(1.0) * 100.0;
                if k == 0 {
                    let daily: Vec<f64> = days.values().map(|(g, c)| g / c).collect();
                    let (lo, hi, p) = bootstrap(&daily, 2000);
                    cells.push(format!(
                        "{mean:+.3} [{:+.3}, {:+.3}] p {p:.3}{}",
                        lo * 100.0,
                        hi * 100.0,
                        if p < 0.05 { "*" } else { " " }
                    ));
                } else {
                    cells.push(format!("{mean:+.3}"));
                }
            }
            println!(
                "{:<16} {:>34} {:>8} {:>8} {:>8} {:>8} {:>8}",
                name, cells[0], cells[1], cells[2], cells[3], cells[4], cells[5]
            );
        }
        println!();
    }
    Ok(())
}
