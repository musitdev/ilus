//! Do our rules trade better on long timeframes (4 h, 1 d)? (spec F24)
//!
//! The agent (its rules and genes unchanged, the Supertrend off) runs on
//! candles of `--timeframes` built from the 15m ones (real and mirrored):
//! every period of a rule (RSI, EMAs, trend, volume mean, …) is then counted
//! in those candles. Cross-validation as in F21: the segments of
//! `--months` complete calendar months (real + mirrored) are shuffled into
//! `--folds` groups, an agent is evolved per group and timeframe on the
//! other segments, the same seed and budget, fitness the mean log gain of
//! the segments (no activity requirement: it is tuned for 15m), and tested on
//! the group. The same segments for every timeframe (they start after the
//! history of the slowest agent on the longest timeframe). Reference: the
//! Supertrend alone on the same candles (ATR 10 × 3).
//!
//! `cargo run --release -p advisor --example timeframe_eval -- --candles data/candles/SOLUSDT-15m-all.csv
//! [--timeframes 15m,4h,1d] [--months 1] [--folds 3] [--population 48] [--generations 40] [--seed 1]
//! [--leverage 2] [--out runs/timeframes]`

use advisor::segments::{aggregate, cut_months, mirror};
use agent::account::AccountParams;
use agent::candles::from_csv;
use agent::genome::{AgentParams, GENES, GENOME_LEN};
use agent::simulate::{SimConfig, history_needed, simulate, simulate_params};
use chrono::{DateTime, Utc};
use rust_decimal::Decimal;
use rust_decimal::prelude::{FromPrimitive, ToPrimitive};
use rust_decimal_macros::dec;
use select::month::positions;
use select::{EvolveConfig, Score, evolve};
use trading::candle::Candle;

/// One test result.
#[derive(Debug, Clone, Copy, Default)]
struct Outcome {
    gain: f64,
    positions: usize,
}

fn log_gain(g: f64) -> f64 {
    100.0 * (1.0 + g / 100.0).max(1e-4).ln()
}

fn summary(name: &str, v: &[Outcome]) {
    let n = v.len().max(2) as f64;
    let mean = v.iter().map(|o| o.gain).sum::<f64>() / n;
    let lg: Vec<f64> = v.iter().map(|o| log_gain(o.gain)).collect();
    let lmean = lg.iter().sum::<f64>() / n;
    let sd = (lg.iter().map(|x| (x - lmean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let half = 1.96 * sd / n.sqrt();
    let mut g: Vec<f64> = v.iter().map(|o| o.gain).collect();
    g.sort_by(f64::total_cmp);
    let median = g.get(g.len() / 2).copied().unwrap_or(0.0);
    let wins = v.iter().filter(|o| o.gain > 0.0).count() as f64 / n;
    let pos = v.iter().map(|o| o.positions).sum::<usize>() as f64 / n;
    println!(
        "  {name:<28} {mean:>+8.2}% {median:>+8.2}% {:>7.0}% {pos:>9.1}   {lmean:>+6.2} [{:+.2}, {:+.2}]{}",
        wins * 100.0,
        lmean - half,
        lmean + half,
        if lmean - half > 0.0 {
            "  > 0"
        } else if lmean + half < 0.0 {
            "  < 0"
        } else {
            ""
        }
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut file = None::<String>;
    let mut timeframes = "15m,4h,1d".to_string();
    let (mut seg_months, mut folds, mut population, mut generations, mut seed) =
        (1usize, 3usize, 48usize, 40usize, 1u64);
    let mut leverage = dec!(2);
    let mut out = "runs/timeframes".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--candles" => file = Some(v),
            "--timeframes" => timeframes = v,
            "--months" => seg_months = v.parse()?,
            "--folds" => folds = v.parse()?,
            "--population" => population = v.parse()?,
            "--generations" => generations = v.parse()?,
            "--seed" => seed = v.parse()?,
            "--leverage" => leverage = v.parse()?,
            "--out" => out = v,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    if folds < 2 || seg_months == 0 {
        return Err("--folds >= 2, --months >= 1".into());
    }
    let tfs: Vec<(String, i64)> = timeframes
        .split(',')
        .map(|t| match t.trim() {
            "15m" => Ok(("15m".to_string(), 15)),
            "1h" => Ok(("1h".to_string(), 60)),
            "4h" => Ok(("4h".to_string(), 240)),
            "1d" => Ok(("1d".to_string(), 1440)),
            x => Err(format!("timeframe {x}: 15m, 1h, 4h or 1d")),
        })
        .collect::<Result<_, _>>()?;
    let base: Vec<Candle> = from_csv(&std::fs::read_to_string(file.ok_or("--candles needed")?)?)?;
    let base_mirror = mirror(&base, Decimal::from(10_000));

    // The Supertrend off in every evolved genome.
    let st = [
        GENES
            .iter()
            .position(|g| g.name == "supertrend.open_weight")
            .ok_or("gene")?,
        GENES
            .iter()
            .position(|g| g.name == "supertrend.exit_weight")
            .ok_or("gene")?,
    ];
    let off = |g: &[f64]| -> Vec<f64> {
        let mut g = g.to_vec();
        for i in st {
            g[i] = 0.0;
        }
        g
    };
    // Segments after the history of the slowest agent on the longest timeframe.
    let slowest = history_needed(&AgentParams::decode(&off(&[1.0; GENOME_LEN]))?);
    let longest = tfs.iter().map(|t| t.1).max().unwrap_or(15);
    let first_ok = aggregate(&base, longest)
        .get(slowest + 1)
        .ok_or("not enough candles for the longest timeframe")?
        .open_time;
    let last = base.last().ok_or("no candle")?.open_time;
    let months: Vec<(DateTime<Utc>, DateTime<Utc>)> = cut_months(&base, first_ok, last)
        .into_iter()
        .map(|m| (m.0, m.1))
        .collect();
    let segments: Vec<(DateTime<Utc>, DateTime<Utc>)> = months
        .chunks(seg_months)
        .filter(|c| c.len() == seg_months && c.windows(2).all(|w| w[0].1 == w[1].0))
        .map(|c| (c[0].0, c[seg_months - 1].1))
        .collect();
    // Shuffle into folds (splitmix).
    let mut order: Vec<usize> = (0..segments.len()).collect();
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
        leverage,
        stop_pct: None,
        fee_pct: dec!(0.05),
    };
    println!(
        "{} segments of {seg_months} month(s) {} -> {} (real + mirrored), {folds} folds; evolution {population} x {generations}, seed {seed}, fitness mean log gain; {}x, fee 0.05 %",
        segments.len(),
        segments
            .first()
            .map(|m| m.0.format("%Y-%m").to_string())
            .unwrap_or_default(),
        segments
            .last()
            .map(|m| m.1.format("%Y-%m").to_string())
            .unwrap_or_default(),
        leverage.normalize()
    );
    // The Supertrend alone on the candles given (its timeframe gene 15m: no
    // aggregation), ATR 10 x 3, stop 10 %.
    let mut alone = AgentParams::decode(&[0.0; GENOME_LEN])?;
    alone.supertrend.open = dec!(1);
    alone.supertrend.exit = dec!(1);
    alone.supertrend_rule.period = 10;
    alone.supertrend_rule.multiplier = dec!(3);
    alone.stop_pct = dec!(10);

    std::fs::create_dir_all(&out)?;
    let mut agents = String::new();
    let mut results: Vec<(String, Vec<Outcome>, Vec<Outcome>)> = Vec::new();
    for (name, minutes) in &tfs {
        let series = [
            aggregate(&base, *minutes),
            aggregate(&base_mirror, *minutes),
        ];
        let run = |p: &AgentParams,
                   s: usize,
                   from: DateTime<Utc>,
                   to: DateTime<Utc>|
         -> Result<Outcome, String> {
            let r = simulate_params(p, &series[s], &SimConfig { from, to, account })
                .map_err(|e| e.to_string())?;
            Ok(Outcome {
                gain: r.gain_pct().to_f64().unwrap_or(0.0),
                positions: positions(&r.account),
            })
        };
        let (mut evolved, mut reference) = (Vec::new(), Vec::new());
        for k in 0..folds {
            let train: Vec<(usize, SimConfig)> = (0..segments.len())
                .filter(|&m| fold_of(m) != k)
                .flat_map(|m| {
                    let (from, to) = segments[m];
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
            let t0 = std::time::Instant::now();
            let report = evolve(GENOME_LEN, &ecfg, |g: &[f64]| -> Result<Score, String> {
                let g = off(g);
                let mut total = 0.0;
                for (s, cfg) in &train {
                    let r = simulate(&g, &series[*s], cfg).map_err(|e| e.to_string())?;
                    total += log_gain(r.gain_pct().to_f64().unwrap_or(0.0));
                }
                Ok(Score {
                    fitness: Decimal::from_f64(total / train.len() as f64).unwrap_or_default(),
                    details: Vec::new(),
                })
            })?;
            let top = report.population.first().ok_or("empty population")?;
            let p = AgentParams::decode(&off(&top.genome))?;
            println!(
                "{name} fold {k}: {:.1} min, training mean log gain {}\n  {p}",
                t0.elapsed().as_secs_f64() / 60.0,
                top.score.fitness.round_dp(2)
            );
            agents.push_str(&format!(
                "{name} fold {k} fitness {} rules {}\n",
                top.score.fitness,
                off(&top.genome)
                    .iter()
                    .map(|x| format!("{x:.6}"))
                    .collect::<Vec<_>>()
                    .join(",")
            ));
            for m in (0..segments.len()).filter(|&m| fold_of(m) == k) {
                let (from, to) = segments[m];
                for s in 0..2 {
                    evolved.push(run(&p, s, from, to)?);
                    reference.push(run(&alone, s, from, to)?);
                }
            }
        }
        results.push((name.clone(), evolved, reference));
    }
    std::fs::write(format!("{out}/agents.txt"), agents)?;

    println!(
        "\nTest on the unseen segments, real + mirrored (gains per segment of {seg_months} month(s)):"
    );
    println!(
        "  {:<28} {:>9} {:>9} {:>8} {:>9}   mean log gain, 95 %",
        "", "mean", "median", "winning", "positions"
    );
    for (name, evolved, reference) in &results {
        summary(&format!("{name} evolved agent"), evolved);
        summary(&format!("{name} Supertrend alone"), reference);
    }
    for (label, idx) in [("real", 0usize), ("mirrored", 1)] {
        println!("  {label} only:");
        for (name, evolved, reference) in &results {
            let pick = |v: &[Outcome]| -> Vec<Outcome> {
                v.iter().skip(idx).step_by(2).copied().collect()
            };
            summary(&format!("  {name} evolved agent"), &pick(evolved));
            summary(&format!("  {name} Supertrend alone"), &pick(reference));
        }
    }
    Ok(())
}
