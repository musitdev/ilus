//! Does the state of the agent's rules help predict the direction? (spec F19)
//!
//! The rules of an agent (default: the common weighted agent of a `neuro`
//! run, the best on average) run over the whole history; at each candle the
//! state of each rule (open ballot, its age, exit ballot, its age) and the
//! agent's weighted scores (sum of the open weights × open ballots, sum of
//! the exit weights of the exit-long / exit-short ballots) become inputs.
//! **The agent's weights give the importance of each rule**: each rule's
//! inputs are multiplied by its weight (open or exit) over the mean weight,
//! after standardisation (a heavier rule costs less in the L2 penalty).
//!
//! Models compared on the test period (never seen), with the advisor's
//! calibrated logistic regression, per horizon and side: market inputs only
//! (the advisor), rules only (weighted, and unweighted), market + rules.
//!
//! `cargo run --release -p advisor --example rules_eval -- --candles data/candles/SOLUSDT-15m-2022-2025.csv
//! --rules runs/neuro-1/network.txt [--train 2022-01-01:2024-09-01]
//! [--calibration 2024-09-01:2025-01-01] [--test 2025-01-01:2025-05-01]`

use std::collections::BTreeMap;

use advisor::{Advisor, AdvisorParams, Sample, input_columns, samples_with};
use agent::Side;
use agent::account::AccountParams;
use agent::candles::from_csv;
use agent::genome::AgentParams;
use agent::neural::RULES;
use agent::simulate::{SimConfig, rule_states};
use chrono::{DateTime, NaiveDate, Utc};
use rust_decimal::prelude::ToPrimitive;
use rust_decimal_macros::dec;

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

fn auc(pairs: &[(f64, bool)]) -> f64 {
    let mut v = pairs.to_vec();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut rank_sum, mut pos, mut i) = (0.0, 0usize, 0usize);
    while i < v.len() {
        let mut j = i;
        while j < v.len() && v[j].0 == v[i].0 {
            j += 1;
        }
        let avg = (i + j + 1) as f64 / 2.0;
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
    let (mut file, mut rules_file) = (None::<String>, "runs/neuro-1/network.txt".to_string());
    let (mut train, mut cal, mut test) = (
        "2022-01-01:2024-09-01".to_string(),
        "2024-09-01:2025-01-01".to_string(),
        "2025-01-01:2025-05-01".to_string(),
    );
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--candles" => file = Some(v),
            "--rules" => rules_file = v,
            "--train" => train = v,
            "--calibration" => cal = v,
            "--test" => test = v,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let candles = from_csv(&std::fs::read_to_string(file.ok_or("--candles needed")?)?)?;
    let text = std::fs::read_to_string(&rules_file)?;
    let genes: Vec<f64> = text
        .lines()
        .find_map(|l| l.strip_prefix("rules "))
        .ok_or("no `rules` line")?
        .split(',')
        .filter_map(|x| x.parse().ok())
        .collect();
    let rules = AgentParams::decode(&genes)?;
    println!("Agent: {rules}\n");
    let (tr, ca, te) = (period(&train)?, period(&cal)?, period(&test)?);

    // The state of the rules over the whole period.
    let cfg = SimConfig {
        from: tr.0,
        to: te.1,
        account: AccountParams {
            capital: dec!(1000),
            leverage: dec!(2),
            stop_pct: None,
            fee_pct: dec!(0.05),
        },
    };
    let t0 = std::time::Instant::now();
    let states = rule_states(&rules, &candles, &[], &cfg)?;
    println!(
        "rule states of {} candles in {:.0} s",
        states.len(),
        t0.elapsed().as_secs_f64()
    );
    let w = |x: rust_decimal::Decimal| x.to_f64().unwrap_or(0.0);
    let weights = [
        rules.div15,
        rules.ema,
        rules.trend,
        rules.patterns,
        rules.spike,
        rules.obv_cross,
        rules.obv_div,
        rules.news,
    ];
    let (open_w, exit_w): (Vec<f64>, Vec<f64>) =
        weights.iter().map(|x| (w(x.open), w(x.exit))).unzip();
    let all: Vec<f64> = open_w
        .iter()
        .chain(&exit_w)
        .copied()
        .filter(|x| *x > 0.0)
        .collect();
    let mean_w = all.iter().sum::<f64>() / all.len().max(1) as f64;
    // Inputs per candle: 4 per rule + net open score + exit-long / exit-short scores.
    let extra: BTreeMap<DateTime<Utc>, Vec<f64>> = states
        .iter()
        .map(|(t, x)| {
            let mut v: Vec<f64> = x[..RULES.len() * 4].to_vec();
            let (mut net, mut ex_l, mut ex_s) = (0.0, 0.0, 0.0);
            for r in 0..RULES.len() {
                net += open_w[r] * x[4 * r];
                ex_l += exit_w[r] * f64::from(u8::from(x[4 * r + 2] > 0.0));
                ex_s += exit_w[r] * f64::from(u8::from(x[4 * r + 2] < 0.0));
            }
            v.extend([net, ex_l, ex_s]);
            (*t, v)
        })
        .collect();
    let mut rule_scales = Vec::new();
    for r in 0..RULES.len() {
        let (o, e) = (open_w[r] / mean_w, exit_w[r] / mean_w);
        rule_scales.extend([o, o, e, e]);
    }
    rule_scales.extend([1.0, 1.0, 1.0]);
    println!(
        "importance (open / exit weight over the mean): {}\n",
        RULES
            .iter()
            .enumerate()
            .map(|(r, n)| format!("{n} {:.2}/{:.2}", open_w[r] / mean_w, exit_w[r] / mean_w))
            .collect::<Vec<_>>()
            .join(", ")
    );

    let n_market = input_columns().len();
    let configs: Vec<(&str, bool, bool, Option<Vec<f64>>)> = vec![
        ("market only (advisor)", true, false, None),
        (
            "rules only, weighted",
            false,
            true,
            Some(rule_scales.clone()),
        ),
        ("rules only, unweighted", false, true, None),
        (
            "market + rules (weighted)",
            true,
            true,
            Some(
                std::iter::repeat_n(1.0, n_market)
                    .chain(rule_scales.clone())
                    .collect(),
            ),
        ),
    ];
    let base = AdvisorParams {
        hit_pairs: 0,
        ..AdvisorParams::default()
    };
    let fee = 2.0 * base.fee_pct / 100.0;
    println!(
        "{:<28} {:>5} {:>6} | {:>6} {:>7} | {:>18}",
        "model", "hours", "side", "AUC", "skill", "side choice"
    );
    for (name, market, rules_in, scales) in configs {
        let ex = if rules_in { Some(&extra) } else { None };
        let s_tr = samples_with(&candles, tr.0, tr.1, &base.horizons, market, ex)?;
        let s_ca = samples_with(&candles, ca.0, ca.1, &base.horizons, market, ex)?;
        let s_te = samples_with(&candles, te.0, te.1, &base.horizons, market, ex)?;
        let p = AdvisorParams {
            scales,
            ..base.clone()
        };
        let adv = Advisor::train(&candles, &s_tr, &s_ca, p.clone())?;
        for (h, &hz) in p.horizons.iter().enumerate() {
            // Train base rate per side, test AUC and Brier skill.
            let mut cells = Vec::new();
            for side in [Side::Long, Side::Short] {
                let rate = {
                    let v: Vec<bool> = s_tr
                        .iter()
                        .filter_map(|s| Some(s.outcomes[h]?.ret_for(side) > fee))
                        .collect();
                    v.iter().filter(|x| **x).count() as f64 / v.len().max(1) as f64
                };
                let rows: Vec<(f64, bool)> = s_te
                    .iter()
                    .filter_map(|s: &Sample| {
                        Some((
                            adv.probabilities(s, side)[h],
                            s.outcomes[h]?.ret_for(side) > fee,
                        ))
                    })
                    .collect();
                let n = rows.len() as f64;
                let brier = rows
                    .iter()
                    .map(|(p, y)| (p - f64::from(u8::from(*y))).powi(2))
                    .sum::<f64>()
                    / n;
                let brier0 = rows
                    .iter()
                    .map(|(_, y)| (rate - f64::from(u8::from(*y))).powi(2))
                    .sum::<f64>()
                    / n;
                cells.push((auc(&rows), (1.0 - brier / brier0) * 100.0));
            }
            // Side choice: the side with the higher P, its mean net return
            // against the other side's.
            let (mut chosen, mut other, mut n) = (0.0, 0.0, 0.0);
            for s in &s_te {
                let Some(o) = s.outcomes[h] else { continue };
                let (pl, ps) = (
                    adv.probabilities(s, Side::Long)[h],
                    adv.probabilities(s, Side::Short)[h],
                );
                let (b, x) = if pl >= ps {
                    (Side::Long, Side::Short)
                } else {
                    (Side::Short, Side::Long)
                };
                chosen += o.ret_for(b) - fee;
                other += o.ret_for(x) - fee;
                n += 1.0;
            }
            for (k, side) in ["long", "short"].iter().enumerate() {
                let choice = if k == 0 {
                    format!("{:+.3}% vs {:+.3}%", chosen / n * 100.0, other / n * 100.0)
                } else {
                    String::new()
                };
                println!(
                    "{:<28} {:>5} {:>6} | {:>6.3} {:>+6.1}% | {:>18}",
                    if h == 0 && k == 0 { name } else { "" },
                    hz / 4,
                    side,
                    cells[k].0,
                    cells[k].1,
                    choice
                );
            }
        }
        println!();
    }
    println!(
        "AUC: 0.5 = chance. skill: Brier score better (> 0) or worse (< 0) than the training base rate."
    );
    println!(
        "side choice: mean return (net of fees) of the side with the higher probability vs the other side, per test candle."
    );
    Ok(())
}
