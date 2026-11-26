//! Training data for the network (spec F12): per month, the best agent
//! evolved with all the rules, and its trades as labels of the candles.
//!
//! For each calendar month:
//! - evolve the agents on that month (month score: gain − activity
//!   penalty, target 1 – 2 positions per day) and keep the best genome;
//! - the best of N random traders (N = the genomes evaluated) gives the
//!   margin of the agent over luck (recorded, not a filter);
//! - write `OUT/YYYY-MM.csv` (the month's candles labelled with the agent's
//!   actions and position), `OUT/YYYY-MM_events.csv` (its trades),
//!   `OUT/YYYY-MM_features.csv` (the network's inputs and targets, F15;
//!   `--ramp K` candles, 0: whole segments) and a line of `OUT/months.csv`
//!   (scores, margin, genome, parameters).
//!
//! `cargo run --release -p select --example export_months -- --candles year.csv
//! [--news scores.csv] [--out dataset] [--months 12] [--start 2025-11-01] [--population 32]
//! [--generations 30] [--leverage 2] [--fee 0.05] [--ramp 8] [--market-news-only]`
//!
//! `--top N` (default 1): the N best agents with different trades (from
//! every genome evaluated); `--min-margin M`: only those whose margin over
//! the random trader of the same rank (the k-th best agent against the k-th
//! best of N random traders) is at least M. Their features go to the same file
//! (column `agent`, 0 = the best), their weight multiplied by
//! `1 + margin / 100` (at most 3) when N > 1; trades of the others in
//! `YYYY-MM_events_a<k>.csv`; one line per agent in `months.csv`. When no
//! agent is kept, the best one's rows are written with weight 0 (the
//! month's candles stay available as inputs, without effect on the loss).
//!
//! `--market-news-only`: for another asset than SOL, the relevance of a news
//! item is its market-moving probability only (the Solana news are noise).

use std::fmt::Write as _;
use std::path::PathBuf;

use agent::account::AccountParams;
use agent::candles::from_csv;
use agent::dataset::{events_csv, label, to_csv};
use agent::features::{TargetParams, features, to_csv_agents as features_csv_agents};
use agent::genome::GENES;
use agent::news::read_scores;
use agent::simulate::SimConfig;
use chrono::{DateTime, Months, NaiveDate, Utc};
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal_macros::dec;
use select::EvolveConfig;
use select::month::{evolve_month_top, positions, random_scores};
use select::score::Activity;
use trading::candle::Candle;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut candles_file = None::<String>;
    let mut news_file = None::<String>;
    let mut out = PathBuf::from("dataset");
    let mut months = 12u32;
    let mut start = NaiveDate::from_ymd_opt(2025, 11, 1).ok_or("date")?;
    let mut evolve_cfg = EvolveConfig {
        population: 32,
        generations: 30,
        elite: 4,
        patience: 0,
        ..EvolveConfig::default()
    };
    let mut account = AccountParams {
        capital: dec!(1000),
        leverage: dec!(2),
        stop_pct: None,
        fee_pct: dec!(0.05),
    };
    let mut target = TargetParams::default();
    let mut market_news_only = false;
    let mut top = 1usize;
    let mut min_margin = None::<Decimal>;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        if flag == "--market-news-only" {
            market_news_only = true;
            continue;
        }
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--candles" => candles_file = Some(v),
            "--news" => news_file = Some(v),
            "--out" => out = PathBuf::from(v),
            "--months" => months = v.parse()?,
            "--start" => start = NaiveDate::parse_from_str(&v, "%Y-%m-%d")?,
            "--population" => evolve_cfg.population = v.parse()?,
            "--generations" => evolve_cfg.generations = v.parse()?,
            "--leverage" => account.leverage = v.parse()?,
            "--fee" => account.fee_pct = v.parse()?,
            "--top" => top = v.parse::<usize>()?.max(1),
            "--min-margin" => min_margin = Some(v.parse()?),
            "--ramp" => {
                let k: usize = v.parse()?;
                target.ramp = (k > 0).then_some(k);
            }
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let candles = from_csv(&std::fs::read_to_string(
        candles_file.ok_or("--candles file.csv needed (see evolve --save)")?,
    )?)?;
    let mut news = match &news_file {
        Some(f) => read_scores(&std::fs::read_to_string(f)?)?,
        None => Vec::new(),
    };
    if market_news_only {
        // Another asset than SOL: the Solana news are noise, only the
        // market-moving probability counts as relevance.
        for n in &mut news {
            n.about_solana = Decimal::ZERO;
        }
    }
    let start: DateTime<Utc> = start.and_hms_opt(0, 0, 0).ok_or("date")?.and_utc();
    let activity = Activity::default();
    std::fs::create_dir_all(&out)?;

    let mut summary = String::from(
        "month,agent,score,gain_pct,positions,stops,liquidations,min_equity,random_same_rank_score,margin,evaluations",
    );
    for g in GENES {
        let _ = write!(summary, ",{}", g.name);
    }
    summary.push_str(",params\n");
    println!(
        "{:<8} {:>9} {:>9} {:>5} {:>6} {:>12} {:>9}",
        "month", "score", "gain", "pos", "stops", "random best", "margin"
    );
    for k in 0..months {
        let from = start.checked_add_months(Months::new(k)).ok_or("date")?;
        let to = from.checked_add_months(Months::new(1)).ok_or("date")?;
        let name = from.format("%Y-%m").to_string();
        let cfg = SimConfig { from, to, account };
        let ecfg = EvolveConfig {
            seed: u64::from(k) + 1,
            ..evolve_cfg
        };
        let agents = evolve_month_top(&candles, &news, &cfg, &ecfg, &activity, &[], top)?;
        let best = agents.first().ok_or("no agent")?;
        // Random traders, best first: the k-th agent is compared with the
        // k-th random trader (the same chances of luck).
        let rand = random_scores(
            &candles,
            from,
            to,
            account,
            &activity,
            best.evaluations,
            1000 + u64::from(k),
        )?;
        let rand_at = |rank: usize| rand.get(rank).copied().unwrap_or(Decimal::ZERO);
        let month: Vec<Candle> = candles
            .iter()
            .filter(|c| c.open_time >= from && c.open_time < to)
            .cloned()
            .collect();
        // The best agent: labelled candles and trades, as before.
        std::fs::write(
            out.join(format!("{name}.csv")),
            to_csv(&label(&month, &best.result.account.events)),
        )?;
        std::fs::write(
            out.join(format!("{name}_events.csv")),
            events_csv(&best.result.account.events),
        )?;
        // Features of every agent kept (margin over the best random trader
        // at least --min-margin), weighted by 1 + margin / 100 (at most 3).
        let mut parts = Vec::new();
        for (rank, agent) in agents.iter().enumerate() {
            let margin = agent.score - rand_at(rank);
            if min_margin.is_some_and(|m| margin < m) {
                continue;
            }
            let a = &agent.result.account;
            if rank > 0 {
                std::fs::write(
                    out.join(format!("{name}_events_a{rank}.csv")),
                    events_csv(&a.events),
                )?;
            }
            let factor = (1.0 + margin.to_f64().unwrap_or(0.0) / 100.0).clamp(0.1, 3.0);
            let mut rows = features(
                &candles,
                &news,
                &a.events,
                from,
                to,
                &TargetParams {
                    fee_pct: account.fee_pct.to_f64().unwrap_or(0.05),
                    ..target
                },
            )?;
            if top > 1 {
                for r in &mut rows {
                    if let Some(w) = r.targets.last_mut() {
                        *w *= factor;
                    }
                }
            }
            parts.push((rank, rows));
            let _ = write!(
                summary,
                "{name},{rank},{},{},{},{},{},{},{},{},{}",
                agent.score.round_dp(4),
                agent.result.gain_pct().round_dp(4),
                positions(a),
                a.stops,
                a.liquidations,
                a.min_equity.round_dp(2),
                rand_at(rank).round_dp(4),
                margin.round_dp(4),
                agent.evaluations
            );
            for g in &agent.genome {
                let _ = write!(summary, ",{g:.6}");
            }
            let _ = writeln!(summary, ",\"{}\"", agent.result.params);
        }
        let kept = parts.len();
        if parts.is_empty() {
            // No agent kept: the best one's rows with weight 0 (no effect on
            // the loss), so that the month's candles stay in the market
            // series (inputs and backtest).
            let mut rows = features(
                &candles,
                &news,
                &best.result.account.events,
                from,
                to,
                &TargetParams {
                    fee_pct: account.fee_pct.to_f64().unwrap_or(0.05),
                    ..target
                },
            )?;
            for r in &mut rows {
                if let Some(w) = r.targets.last_mut() {
                    *w = 0.0;
                }
            }
            parts.push((0, rows));
        }
        std::fs::write(
            out.join(format!("{name}_features.csv")),
            features_csv_agents(&parts),
        )?;
        let a = &best.result.account;
        println!(
            "{name:<8} {:>9} {:>+8}% {:>5} {:>6} {:>12} {:>+9}  agents kept {}/{}",
            best.score.round_dp(1),
            best.result.gain_pct().round_dp(1),
            positions(a),
            a.stops,
            rand_at(0).round_dp(1),
            (best.score - rand_at(0)).round_dp(1),
            kept,
            agents.len()
        );
    }
    std::fs::write(out.join("months.csv"), summary)?;
    println!(
        "\nWritten to {}: months.csv, YYYY-MM.csv (labelled candles), YYYY-MM_events.csv, YYYY-MM_features.csv",
        out.display()
    );
    Ok(())
}
