//! Train on real + mirrored months, test on a real bull and a real bear
//! period (spec F22).
//!
//! 1. Months of one asset, real and mirrored (`segments`); the test periods
//!    and their neighbouring months are excluded from every training.
//! 2. **Agent**: the rule parameters and weights evolved (`select::evolve`)
//!    on the training months, real + mirrored: fitness = mean month score.
//! 3. **Advisor**: the data model (market inputs) and the rules model (the
//!    new agent's rule states, weighted) trained on the same months, real +
//!    mirrored, calibrated on `--calibration` of them.
//! 4. **Test** on each real period (one simulation over the period):
//!    buy and hold, random traders, the old agent (`--old`, e.g. the common
//!    agent of a `neuro` run), the new agent, and the advisor as a strategy:
//!    every day at 00:00 UTC the side it favours at 24 h, closed after 24 h.
//!
//! `cargo run --release -p advisor --example bull_bear -- --candles data/candles/SOLUSDT-15m-all.csv
//! --old runs/neuro-1/network.txt [--bull 2023-10-01:2024-01-01] [--bear 2022-04-01:2022-07-01]
//! [--population 48] [--generations 40] [--calibration 8] [--seed 1] [--out runs/bull-bear]`

use std::collections::BTreeMap;

use advisor::rules::{read_rules, rule_inputs};
use advisor::segments::{cut_months, mirror};
use advisor::{Advisor, AdvisorParams, Sample, samples_with};
use agent::Side;
use agent::account::AccountParams;
use agent::candles::from_csv;
use agent::genome::{AgentParams, GENOME_LEN};
use agent::simulate::{SimConfig, SimResult, simulate, simulate_params};
use chrono::{DateTime, Months, NaiveDate, TimeDelta, Timelike, Utc};
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal_macros::dec;
use select::baseline::RandomTrader;
use select::month::{days, positions};
use select::score::{Activity, period_score};
use select::{EvolveConfig, Score, evolve};
use trading::candle::Candle;

/// Rule inputs of the real and the mirrored series.
type RulePair = [BTreeMap<DateTime<Utc>, Vec<f64>>; 2];

/// A trained advisor: name, model, market inputs or not, rule inputs.
type TrainedAdvisor = (&'static str, Advisor, bool, Option<RulePair>);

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

fn f(d: Decimal) -> f64 {
    d.to_f64().unwrap_or(0.0)
}

/// The advisor as a strategy on `[from, to)`: every day at 00:00 UTC the
/// side with the higher P at the 24 h horizon, closed 24 h later;
/// compounded gain (%) and the share of days the side was right.
fn advisor_strategy(
    adv: &Advisor,
    test: &[Sample],
    candles: &[Candle],
    account: &AccountParams,
) -> (f64, f64, usize) {
    let h = adv
        .params()
        .horizons
        .iter()
        .position(|&x| x == 96)
        .unwrap_or(0);
    let (lev, fee) = (f(account.leverage), f(account.fee_pct) / 100.0);
    let (mut equity, mut right, mut n) = (1.0f64, 0usize, 0usize);
    for s in test
        .iter()
        .filter(|s| s.time.hour() == 0 && s.time.minute() == 0)
    {
        let Some(end) = candles.get(s.index + 96) else {
            continue;
        };
        let (entry, exit) = (f(candles[s.index].close), f(end.close));
        if entry <= 0.0 {
            continue;
        }
        let long = adv.probabilities(s, Side::Long)[h] >= adv.probabilities(s, Side::Short)[h];
        let r = if long {
            exit / entry - 1.0
        } else {
            1.0 - exit / entry
        };
        equity *= (1.0 + lev * r - 2.0 * lev * fee).max(0.0);
        right += usize::from(r > 0.0);
        n += 1;
    }
    ((equity - 1.0) * 100.0, right as f64 / n.max(1) as f64, n)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut file, mut old_file) = (None::<String>, None::<String>);
    let (mut bull, mut bear) = (
        "2023-10-01:2024-01-01".to_string(),
        "2022-04-01:2022-07-01".to_string(),
    );
    let (mut population, mut generations, mut n_cal, mut seed) = (48usize, 40usize, 8usize, 1u64);
    let mut out = "runs/bull-bear".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--candles" => file = Some(v),
            "--old" => old_file = Some(v),
            "--bull" => bull = v,
            "--bear" => bear = v,
            "--population" => population = v.parse()?,
            "--generations" => generations = v.parse()?,
            "--calibration" => n_cal = v.parse()?,
            "--seed" => seed = v.parse()?,
            "--out" => out = v,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let real: Vec<Candle> = from_csv(&std::fs::read_to_string(file.ok_or("--candles needed")?)?)?;
    let mirrored = mirror(&real, Decimal::from(10_000));
    let (bull, bear) = (period(&bull)?, period(&bear)?);
    // Excluded from training: the test periods and one month on each side.
    let excluded = |t: DateTime<Utc>| {
        [bull, bear].iter().any(|&(a, b)| {
            let a = a.checked_sub_months(Months::new(1)).unwrap_or(a);
            let b = b.checked_add_months(Months::new(1)).unwrap_or(b);
            t >= a && t < b
        })
    };
    let first = real.first().ok_or("no candle")?.open_time + TimeDelta::days(25);
    let last = real.last().ok_or("no candle")?.open_time;
    let months: Vec<(DateTime<Utc>, DateTime<Utc>)> = cut_months(&real, first, last)
        .into_iter()
        .filter(|m| !excluded(m.0))
        .map(|m| (m.0, m.1))
        .collect();
    // Calibration months of the advisor: every k-th training month.
    let k = (months.len() / n_cal.max(1)).max(2);
    let is_cal = |i: usize| (i + seed as usize).is_multiple_of(k);
    println!(
        "{} training months (real + mirrored), {} of them for the advisor's calibration; tests: bull {} -> {}, bear {} -> {}",
        months.len(),
        (0..months.len()).filter(|&i| is_cal(i)).count(),
        bull.0.format("%Y-%m"),
        bull.1.format("%Y-%m"),
        bear.0.format("%Y-%m"),
        bear.1.format("%Y-%m")
    );
    let account = AccountParams {
        capital: dec!(1000),
        leverage: dec!(2),
        stop_pct: None,
        fee_pct: dec!(0.05),
    };
    let series = [&real, &mirrored];
    let activity = Activity::default();

    // ---- 2. Agent evolution on real + mirrored training months.
    let cases: Vec<(usize, SimConfig)> = months
        .iter()
        .flat_map(|&(from, to)| (0..2).map(move |s| (s, SimConfig { from, to, account })))
        .collect();
    println!(
        "\nevolving the agent on {} cases ({population} x {generations})...",
        cases.len()
    );
    let ecfg = EvolveConfig {
        population,
        generations,
        elite: (population / 4).clamp(1, 6),
        patience: 0,
        seed,
        ..EvolveConfig::default()
    };
    let t0 = std::time::Instant::now();
    let report = evolve(GENOME_LEN, &ecfg, |g: &[f64]| -> Result<Score, String> {
        let mut total = Decimal::ZERO;
        for (s, cfg) in &cases {
            let r = simulate(g, series[*s], cfg).map_err(|e| e.to_string())?;
            total += period_score(
                r.gain_pct(),
                positions(&r.account),
                days(cfg.from, cfg.to),
                &activity,
            );
        }
        Ok(Score {
            fitness: total / Decimal::from(cases.len() as u64),
            details: Vec::new(),
        })
    })?;
    let best = report.population.first().ok_or("empty population")?;
    let new_agent = AgentParams::decode(&best.genome)?;
    println!(
        "  done in {:.0} min, best mean month score {} (generation 0: {})",
        t0.elapsed().as_secs_f64() / 60.0,
        best.score.fitness.round_dp(1),
        report
            .best_per_generation
            .first()
            .copied()
            .unwrap_or_default()
            .round_dp(1)
    );
    println!("  new agent: {new_agent}");
    std::fs::create_dir_all(&out)?;
    let genes = |g: &[f64]| {
        g.iter()
            .map(|x| format!("{x:.6}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    std::fs::write(
        format!("{out}/agent.txt"),
        format!(
            "fitness {}\nrules {}\nrules_params \"{new_agent}\"\n",
            best.score.fitness,
            genes(&best.genome)
        ),
    )?;

    // ---- 3. Advisor (data, rules) on real + mirrored training months.
    let base = AdvisorParams {
        hit_pairs: 0,
        ..AdvisorParams::default()
    };
    let step = TimeDelta::minutes(15);
    let horizon_cut = |mut s: Sample, end: DateTime<Utc>| {
        for (h, &hz) in base.horizons.iter().enumerate() {
            if s.time + step * (hz as i32 + 1) > end {
                s.outcomes[h] = None;
            }
        }
        s
    };
    let mut advisors: Vec<TrainedAdvisor> = Vec::new();
    let rules_in = [
        rule_inputs(&new_agent, &real, first, last)?,
        rule_inputs(&new_agent, &mirrored, first, last)?,
    ];
    for (name, market, with_rules) in [
        ("advisor data", true, false),
        ("advisor rules", false, true),
    ] {
        let (mut tr, mut ca) = (Vec::new(), Vec::new());
        for (i, &(from, to)) in months.iter().enumerate() {
            for (s, sr) in series.iter().enumerate() {
                let ex = with_rules.then(|| &rules_in[s].inputs);
                let v: Vec<Sample> = samples_with(sr, from, to, &base.horizons, market, ex)?
                    .into_iter()
                    .map(|x| horizon_cut(x, to))
                    .collect();
                if is_cal(i) {
                    ca.extend(v)
                } else {
                    tr.extend(v)
                }
            }
        }
        let p = AdvisorParams {
            scales: with_rules.then(|| rules_in[0].scales.clone()),
            ..base.clone()
        };
        eprintln!(
            "{name}: {} training, {} calibration candles",
            tr.len(),
            ca.len()
        );
        let adv = Advisor::train(&real, &tr, &ca, p)?;
        advisors.push((
            name,
            adv,
            market,
            with_rules.then(|| [rules_in[0].inputs.clone(), rules_in[1].inputs.clone()]),
        ));
    }

    // ---- 4. Tests on the real periods.
    let old_agent = match &old_file {
        Some(fl) => Some(read_rules(&std::fs::read_to_string(fl)?)?),
        None => None,
    };
    for (label, (from, to)) in [("BULL", bull), ("BEAR", bear)] {
        let cfg = SimConfig { from, to, account };
        let month: Vec<&Candle> = real
            .iter()
            .filter(|c| c.open_time >= from && c.open_time < to)
            .collect();
        let (o, c) = (
            month.first().ok_or("no candle")?.open,
            month.last().ok_or("no candle")?.close,
        );
        // A 2x long loses at most its margin (liquidation).
        let bh = f((c / o - Decimal::ONE) * dec!(100) * account.leverage).max(-100.0);
        println!(
            "\n=== {label} {} -> {} (SOL {:+.1} %), 2x, fee 0.05 %",
            from.format("%Y-%m-%d"),
            to.format("%Y-%m-%d"),
            f((c / o - Decimal::ONE) * dec!(100))
        );
        println!("  {:<34} {:>10}", "buy & hold (x2)", format!("{bh:+.1} %"));
        let rnd: Vec<f64> = (0..50)
            .map(|s| {
                RandomTrader {
                    p_open: 1.0 / 32.0,
                    p_close: 1.0 / 32.0,
                    account: AccountParams {
                        stop_pct: Some(dec!(3)),
                        ..account
                    },
                }
                .run(&real, from, to, s)
                .map(|a| f(a.gain_pct))
            })
            .collect::<Result<_, _>>()?;
        println!(
            "  {:<34} {:>10}   best of 50 {:+.1} %",
            "random traders: mean of 50",
            format!("{:+.1} %", rnd.iter().sum::<f64>() / 50.0),
            rnd.iter().copied().fold(f64::MIN, f64::max)
        );
        let show = |name: &str, r: &SimResult| {
            println!(
                "  {:<34} {:>10}   {} positions, {} stops",
                name,
                format!("{:+.1} %", f(r.gain_pct())),
                positions(&r.account),
                r.account.stops
            )
        };
        if let Some(a) = &old_agent {
            show(
                "old agent (trained on real data)",
                &simulate_params(a, &real, &cfg)?,
            );
        }
        show(
            "new agent (real + mirror)",
            &simulate_params(&new_agent, &real, &cfg)?,
        );
        for (name, adv, market, rules) in &advisors {
            let ex = rules.as_ref().map(|r| &r[0]);
            let test = samples_with(&real, from, to, &adv.params().horizons, *market, ex)?;
            let (g, right, n) = advisor_strategy(adv, &test, &real, &account);
            println!(
                "  {:<34} {:>10}   {n} daily trades, right side {:.0} % of the days",
                format!("{name} (daily 24 h)"),
                format!("{g:+.1} %"),
                right * 100.0
            );
        }
    }
    Ok(())
}
