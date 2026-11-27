//! Does the Supertrend rule (spec F23) help evolve agents that trade better?
//!
//! Cross-validation over real + mirrored months (as F21): the complete
//! calendar months of one asset are shuffled into `--folds` groups; for each
//! group, two agents are evolved on the other months (real and mirrored, the
//! same seed, the same budget):
//! - **with** the Supertrend genes (39 genes);
//! - **without**: the same genome with the Supertrend weights forced to 0;
//!
//! then both are simulated on each month of the group (real and mirrored,
//! unseen by their evolution), with a reference: the fixed Supertrend rule
//! alone (4 h, ATR 10 × 3). Every month is tested once. Results: mean month
//! gain, share of winning months, mean month score, and the paired gap
//! (with − without) with its 95 % interval (normal, over the months).
//!
//! `cargo run --release -p advisor --example supertrend_ablation -- --candles data/candles/SOLUSDT-15m-all.csv
//! [--folds 3] [--population 48] [--generations 40] [--seed 1] [--fitness score|gain] [--out runs/supertrend]`
//!
//! `--fitness`: `score` (default) the mean month score (which penalizes
//! too few or too many positions), `gain` the mean month log gain
//! (100 × ln(1 + gain)), no activity requirement.

use advisor::segments::{cut_months, mirror};
use agent::account::AccountParams;
use agent::candles::from_csv;
use agent::genome::{AgentParams, GENES, GENOME_LEN};
use agent::simulate::{SimConfig, simulate, simulate_params};
use chrono::{DateTime, Utc};
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal_macros::dec;
use select::month::{days, positions};
use select::score::{Activity, period_score};
use select::{EvolveConfig, Score, evolve};
use trading::candle::Candle;
use trading::source::Timeframe;

/// Index of a gene by name.
fn gene(name: &str) -> Result<usize, String> {
    GENES
        .iter()
        .position(|g| g.name == name)
        .ok_or(format!("no gene {name}"))
}

/// One test result: gain %, score, positions.
#[derive(Debug, Clone, Copy, Default)]
struct Outcome {
    gain: f64,
    score: f64,
    positions: usize,
}

fn summary(name: &str, v: &[Outcome]) {
    let n = v.len().max(1) as f64;
    let mean = v.iter().map(|o| o.gain).sum::<f64>() / n;
    let mut g: Vec<f64> = v.iter().map(|o| o.gain).collect();
    g.sort_by(f64::total_cmp);
    let median = g.get(g.len() / 2).copied().unwrap_or(0.0);
    let wins = v.iter().filter(|o| o.gain > 0.0).count() as f64 / n;
    let score = v.iter().map(|o| o.score).sum::<f64>() / n;
    let pos = v.iter().map(|o| o.positions).sum::<usize>() as f64 / n;
    println!(
        "  {name:<34} {mean:>+8.2}% {median:>+8.2}% {:>7.0}% {score:>9.2} {pos:>8.1}",
        wins * 100.0
    );
}

fn gap(name: &str, a: &[Outcome], b: &[Outcome]) {
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x.gain - y.gain).collect();
    let n = d.len().max(2) as f64;
    let mean = d.iter().sum::<f64>() / n;
    let sd = (d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let half = 1.96 * sd / n.sqrt();
    println!(
        "  {name:<34} {mean:>+8.2} points per month, 95 % [{:+.2}, {:+.2}]{}",
        mean - half,
        mean + half,
        if mean - half > 0.0 {
            "  (better)"
        } else if mean + half < 0.0 {
            "  (worse)"
        } else {
            "  (no measurable difference)"
        }
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut file = None::<String>;
    let (mut folds, mut population, mut generations, mut seed) = (3usize, 48usize, 40usize, 1u64);
    let mut out = "runs/supertrend".to_string();
    let mut by_gain = false;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--candles" => file = Some(v),
            "--folds" => folds = v.parse()?,
            "--population" => population = v.parse()?,
            "--generations" => generations = v.parse()?,
            "--seed" => seed = v.parse()?,
            "--out" => out = v,
            "--fitness" => by_gain = v == "gain",
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    if folds < 2 {
        return Err("--folds: at least 2".into());
    }
    let real: Vec<Candle> = from_csv(&std::fs::read_to_string(file.ok_or("--candles needed")?)?)?;
    let mirrored = mirror(&real, Decimal::from(10_000));
    let series = [&real, &mirrored];
    // Months with the history of the slowest Supertrend (1 d, ATR 50).
    let max_warm = agent::simulate::history_wanted(&AgentParams::decode(&[1.0; GENOME_LEN])?);
    let first = real.get(max_warm).ok_or("not enough candles")?.open_time;
    let last = real.last().ok_or("no candle")?.open_time;
    let months: Vec<(DateTime<Utc>, DateTime<Utc>)> = cut_months(&real, first, last)
        .into_iter()
        .map(|m| (m.0, m.1))
        .collect();
    // Shuffle the months into folds (splitmix).
    let mut order: Vec<usize> = (0..months.len()).collect();
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in (1..order.len()).rev() {
        order.swap(i, (next() % (i as u64 + 1)) as usize);
    }
    let fold_of = |m: usize| order.iter().position(|&x| x == m).unwrap_or(0) % folds;
    let account = AccountParams {
        capital: dec!(1000),
        leverage: dec!(2),
        stop_pct: None,
        fee_pct: dec!(0.05),
    };
    let activity = Activity::default();
    let (st_open, st_exit) = (
        gene("supertrend.open_weight")?,
        gene("supertrend.exit_weight")?,
    );
    println!(
        "{} months {} -> {} (real + mirrored), {folds} folds; evolution {population} x {generations}, seed {seed}, fitness {}; 2x, fee 0.05 %",
        months.len(),
        months
            .first()
            .map(|m| m.0.format("%Y-%m").to_string())
            .unwrap_or_default(),
        months
            .last()
            .map(|m| m.0.format("%Y-%m").to_string())
            .unwrap_or_default(),
        if by_gain {
            "mean log gain"
        } else {
            "mean score"
        }
    );

    // The fixed Supertrend alone: 4 h, ATR 10 x 3, weight 1, thresholds
    // 0.25, stop 10 %, every other weight 0.
    let mut fixed = AgentParams::decode(&[0.0; GENOME_LEN])?;
    fixed.supertrend.open = dec!(1);
    fixed.supertrend.exit = dec!(1);
    fixed.supertrend_rule.timeframe = Timeframe::H4;
    fixed.supertrend_rule.period = 10;
    fixed.supertrend_rule.multiplier = dec!(3);
    fixed.stop_pct = dec!(10);

    let run = |p: &AgentParams,
               s: usize,
               from: DateTime<Utc>,
               to: DateTime<Utc>|
     -> Result<Outcome, String> {
        let r = simulate_params(p, series[s], &SimConfig { from, to, account })
            .map_err(|e| e.to_string())?;
        let n = positions(&r.account);
        Ok(Outcome {
            gain: r.gain_pct().to_f64().unwrap_or(0.0),
            score: period_score(r.gain_pct(), n, days(from, to), &activity)
                .to_f64()
                .unwrap_or(0.0),
            positions: n,
        })
    };

    let (mut with, mut without, mut alone) = (Vec::new(), Vec::new(), Vec::new());
    std::fs::create_dir_all(&out)?;
    let mut agents = String::new();
    for k in 0..folds {
        let train: Vec<(usize, SimConfig)> = (0..months.len())
            .filter(|&m| fold_of(m) != k)
            .flat_map(|m| {
                let (from, to) = months[m];
                (0..2).map(move |s| (s, SimConfig { from, to, account }))
            })
            .collect();
        let ecfg = EvolveConfig {
            population,
            generations,
            elite: (population / 4).clamp(1, 6),
            patience: 0,
            seed: seed + k as u64,
            ..EvolveConfig::default()
        };
        let mut best = Vec::new();
        for use_supertrend in [true, false] {
            let t0 = std::time::Instant::now();
            let genome = |g: &[f64]| -> Vec<f64> {
                let mut g = g.to_vec();
                if !use_supertrend {
                    g[st_open] = 0.0;
                    g[st_exit] = 0.0;
                }
                g
            };
            let report = evolve(GENOME_LEN, &ecfg, |g: &[f64]| -> Result<Score, String> {
                let g = genome(g);
                let mut total = Decimal::ZERO;
                for (s, cfg) in &train {
                    let r = simulate(&g, series[*s], cfg).map_err(|e| e.to_string())?;
                    total += if by_gain {
                        let g = r.gain_pct().to_f64().unwrap_or(0.0);
                        Decimal::from_f64_retain(100.0 * (1.0 + g / 100.0).max(1e-4).ln())
                            .unwrap_or_default()
                    } else {
                        period_score(
                            r.gain_pct(),
                            positions(&r.account),
                            days(cfg.from, cfg.to),
                            &activity,
                        )
                    };
                }
                Ok(Score {
                    fitness: total / Decimal::from(train.len() as u64),
                    details: Vec::new(),
                })
            })?;
            let top = report.population.first().ok_or("empty population")?;
            let p = AgentParams::decode(&genome(&top.genome))?;
            println!(
                "fold {k} {}: {:.0} min, training score {}\n  {p}",
                if use_supertrend {
                    "with Supertrend"
                } else {
                    "without"
                },
                t0.elapsed().as_secs_f64() / 60.0,
                top.score.fitness.round_dp(2)
            );
            agents.push_str(&format!(
                "fold {k} {} fitness {} rules {}\n",
                if use_supertrend { "with" } else { "without" },
                top.score.fitness,
                genome(&top.genome)
                    .iter()
                    .map(|x| format!("{x:.6}"))
                    .collect::<Vec<_>>()
                    .join(",")
            ));
            best.push(p);
        }
        for m in (0..months.len()).filter(|&m| fold_of(m) == k) {
            let (from, to) = months[m];
            for s in 0..2 {
                with.push(run(&best[0], s, from, to)?);
                without.push(run(&best[1], s, from, to)?);
                alone.push(run(&fixed, s, from, to)?);
            }
        }
    }
    std::fs::write(format!("{out}/agents.txt"), agents)?;

    println!(
        "\nTest on the unseen months, real + mirrored ({} month runs):",
        with.len()
    );
    println!(
        "  {:<34} {:>9} {:>9} {:>8} {:>9} {:>8}",
        "", "mean", "median", "winning", "score", "positions"
    );
    summary("agent with Supertrend", &with);
    summary("agent without Supertrend", &without);
    summary("Supertrend alone (4h, 10 x 3)", &alone);
    for (name, idx) in [("real months", 0usize), ("mirrored months", 1)] {
        let pick =
            |v: &[Outcome]| -> Vec<Outcome> { v.iter().skip(idx).step_by(2).copied().collect() };
        println!("  {name}:");
        summary("  with", &pick(&with));
        summary("  without", &pick(&without));
        summary("  Supertrend alone", &pick(&alone));
    }
    println!("\nPaired gap of the month gains:");
    gap("with - without", &with, &without);
    gap("with - Supertrend alone", &with, &alone);
    Ok(())
}
