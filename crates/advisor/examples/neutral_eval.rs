//! Evaluation on a neutral set of real weeks (spec F20).
//!
//! The models are trained on the training weeks, calibrated on the
//! calibration weeks and measured on the test weeks (the same number of
//! rising, falling and flat weeks); an outcome whose horizon goes past the
//! end of its week is not used. Per horizon, for each method, the
//! side-choice gap (mean return of the side it picks minus the other side,
//! points of %) overall and per class, with a 95 % interval and p (share of
//! the draws ≤ 0) by a block bootstrap of the days. Methods: the data model
//! (market inputs), the rules model (the agent's rule states, weighted),
//! market + rules, and baselines without a model (always long, 24 h
//! momentum, price vs EMA 50, the agent's raw vote).
//!
//! `cargo run --release -p advisor --example neutral_eval -- --candles data/candles/SOLUSDT-15m-all.csv
//! --segments data/neutral/SOL-weeks.csv --rules runs/neuro-1/network.txt`

use std::collections::BTreeMap;

use advisor::rules::{read_rules, rule_inputs};
use advisor::segments::{Regime, Split};
use advisor::{Advisor, AdvisorParams, Sample, input_columns, samples_with};
use agent::Side;
use agent::candles::from_csv;
use chrono::{DateTime, NaiveDateTime, TimeDelta, Utc};
use rust_decimal::prelude::ToPrimitive;
use trading::candle::Candle;

/// A test sample with the class of its week.
struct Row<'a> {
    sample: &'a Sample,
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

/// A segment read back: start, end, class, part.
type SegmentRow = (DateTime<Utc>, DateTime<Utc>, Regime, Split);

/// The segments of the CSV written by `neutral_set`.
fn read_segments(text: &str) -> Result<Vec<SegmentRow>, String> {
    let t = |x: &str| -> Result<DateTime<Utc>, String> {
        Ok(NaiveDateTime::parse_from_str(x, "%Y-%m-%d %H:%M")
            .map_err(|e| format!("{x}: {e}"))?
            .and_utc())
    };
    text.lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            if f.len() < 5 {
                return Err(format!("{l}: 5 fields expected"));
            }
            let regime = match f[3] {
                "Up" => Regime::Up,
                "Down" => Regime::Down,
                _ => Regime::Flat,
            };
            let split = match f[4] {
                "Test" => Split::Test,
                "Calibration" => Split::Calibration,
                _ => Split::Train,
            };
            Ok((t(f[0])?, t(f[1])?, regime, split))
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut file, mut seg_file, mut rules_file) = (None::<String>, None::<String>, None::<String>);
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--candles" => file = Some(v),
            "--segments" => seg_file = Some(v),
            "--rules" => rules_file = Some(v),
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let candles: Vec<Candle> =
        from_csv(&std::fs::read_to_string(file.ok_or("--candles needed")?)?)?;
    let segs = read_segments(&std::fs::read_to_string(
        seg_file.ok_or("--segments needed")?,
    )?)?;
    let rules = read_rules(&std::fs::read_to_string(
        rules_file.ok_or("--rules needed")?,
    )?)?;
    let first = segs.iter().map(|s| s.0).min().ok_or("no segment")?;
    let last = segs.iter().map(|s| s.1).max().ok_or("no segment")?;
    let ri = rule_inputs(&rules, &candles, first, last)?;
    let base = AdvisorParams {
        hit_pairs: 0,
        ..AdvisorParams::default()
    };
    let step = TimeDelta::minutes(15);

    // Samples of a part, outcomes not crossing the end of their week.
    let part =
        |want: Split, market: bool, rules_in: bool| -> Result<Vec<(Sample, Regime)>, String> {
            let mut out = Vec::new();
            for &(start, end, regime, split) in &segs {
                if split != want {
                    continue;
                }
                let ex = if rules_in { Some(&ri.inputs) } else { None };
                for mut s in samples_with(&candles, start, end, &base.horizons, market, ex)? {
                    for (h, &hz) in base.horizons.iter().enumerate() {
                        if s.time + step * (hz as i32 + 1) > end {
                            s.outcomes[h] = None;
                        }
                    }
                    out.push((s, regime));
                }
            }
            Ok(out)
        };

    let n_market = input_columns().len();
    let configs: Vec<(&str, bool, bool, Option<Vec<f64>>)> = vec![
        ("data model", true, false, None),
        ("rules model", false, true, Some(ri.scales.clone())),
        (
            "market + rules",
            true,
            true,
            Some(
                std::iter::repeat_n(1.0, n_market)
                    .chain(ri.scales.clone())
                    .collect(),
            ),
        ),
    ];
    // Picks: per method, the side chosen for a test sample (by index in
    // the test set of the data model's samples; every config has the same
    // candles).
    let test_ref = part(Split::Test, true, false)?;
    let mut methods: Vec<(String, Vec<Vec<Option<Side>>>)> = Vec::new(); // per horizon, per test sample
    for (name, market, rules_in, scales) in &configs {
        let train = part(Split::Train, *market, *rules_in)?;
        let cal = part(Split::Calibration, *market, *rules_in)?;
        let test = part(Split::Test, *market, *rules_in)?;
        let p = AdvisorParams {
            scales: scales.clone(),
            ..base.clone()
        };
        let tr: Vec<Sample> = train.into_iter().map(|(s, _)| s).collect();
        let ca: Vec<Sample> = cal.into_iter().map(|(s, _)| s).collect();
        eprintln!(
            "{name}: {} training, {} calibration, {} test candles",
            tr.len(),
            ca.len(),
            test.len()
        );
        let adv = Advisor::train(&candles, &tr, &ca, p)?;
        let by_time: BTreeMap<DateTime<Utc>, &Sample> =
            test.iter().map(|(s, _)| (s.time, s)).collect();
        let per_h: Vec<Vec<Option<Side>>> = (0..base.horizons.len())
            .map(|h| {
                test_ref
                    .iter()
                    .map(|(r, _)| {
                        by_time.get(&r.time).map(|s| {
                            if adv.probabilities(s, Side::Long)[h]
                                >= adv.probabilities(s, Side::Short)[h]
                            {
                                Side::Long
                            } else {
                                Side::Short
                            }
                        })
                    })
                    .collect()
            })
            .collect();
        methods.push((name.to_string(), per_h));
    }
    // Baselines.
    let closes: Vec<f64> = candles
        .iter()
        .map(|c| c.close.to_f64().unwrap_or(0.0))
        .collect();
    let mut ema50 = vec![0.0; closes.len()];
    let k = 2.0 / 51.0;
    for i in 0..closes.len() {
        ema50[i] = if i == 0 {
            closes[0]
        } else {
            closes[i] * k + ema50[i - 1] * (1.0 - k)
        };
    }
    let agent_net = |t: &DateTime<Utc>| ri.inputs.get(t).map(|v| v[agent::neural::RULES.len() * 4]);
    let side = |b: bool| if b { Side::Long } else { Side::Short };
    let base_pick = |f: &dyn Fn(&Sample) -> Option<Side>| -> Vec<Vec<Option<Side>>> {
        (0..base.horizons.len())
            .map(|_| test_ref.iter().map(|(s, _)| f(s)).collect())
            .collect()
    };
    methods.push(("always long".into(), base_pick(&|_| Some(Side::Long))));
    methods.push((
        "24 h momentum".into(),
        base_pick(&|s| (s.index >= 96).then(|| side(closes[s.index] >= closes[s.index - 96]))),
    ));
    methods.push((
        "price vs EMA 50".into(),
        base_pick(&|s| Some(side(closes[s.index] >= ema50[s.index]))),
    ));
    methods.push((
        "agent vote".into(),
        base_pick(&|s| agent_net(&s.time).map(|n| side(n >= 0.0))),
    ));

    let rows: Vec<Row> = test_ref
        .iter()
        .map(|(s, r)| Row {
            sample: s,
            regime: *r,
        })
        .collect();
    println!(
        "\nNeutral test: {} weeks ({} candles), equal numbers of rising, falling and flat weeks",
        segs.iter().filter(|s| s.3 == Split::Test).count(),
        rows.len()
    );
    println!(
        "gap = return of the chosen side − the other side, points of % per horizon; [95 %] p; * p < 0.05\n"
    );
    for (h, &hz) in base.horizons.iter().enumerate() {
        println!("=== {} h", hz / 4);
        println!(
            "{:<18} {:>34} {:>10} {:>10} {:>10}",
            "method", "all weeks", "rising", "falling", "flat"
        );
        for (name, per_h) in &methods {
            let mut cells = Vec::new();
            for class in [
                None,
                Some(Regime::Up),
                Some(Regime::Down),
                Some(Regime::Flat),
            ] {
                let mut days: BTreeMap<chrono::NaiveDate, (f64, f64)> = BTreeMap::new();
                let (mut gap, mut n) = (0.0f64, 0.0f64);
                for (row, pick) in rows.iter().zip(&per_h[h]) {
                    if class.is_some_and(|c| c != row.regime) {
                        continue;
                    }
                    let (Some(o), Some(sd)) = (row.sample.outcomes[h], pick) else {
                        continue;
                    };
                    let other = if *sd == Side::Long {
                        Side::Short
                    } else {
                        Side::Long
                    };
                    let g = o.ret_for(*sd) - o.ret_for(other);
                    gap += g;
                    n += 1.0;
                    let d = days
                        .entry(row.sample.time.date_naive())
                        .or_insert((0.0, 0.0));
                    d.0 += g;
                    d.1 += 1.0;
                }
                let mean = gap / n.max(1.0) * 100.0;
                if class.is_none() {
                    let daily: Vec<f64> = days.values().map(|(g, k)| g / k).collect();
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
                "{:<18} {:>34} {:>10} {:>10} {:>10}",
                name, cells[0], cells[1], cells[2], cells[3]
            );
        }
        println!();
    }
    Ok(())
}
