//! Every agent type on a period none of them was trained on (spec F17).
//!
//! On one asset (default SOL) and a list of months, each agent trades the
//! whole period in one simulation (positions carry over from a month to the
//! next) and month by month (capital restarting each month):
//! - buy and hold (× leverage);
//! - random traders (1.5 positions per day, random side, stop-loss 3 %):
//!   mean and best of 50;
//! - the hand-written agent (`backtest_agent`);
//! - the best agents of each month of a dataset (e.g. SOL 2024), applied
//!   to the new period: their mean, and the last one;
//! - the common weighted agent and the neural network of a `neuro` run.
//!
//! `cargo run --release -p select --example unseen -- --candles data/candles/SOLUSDT-15m-2025-01-04.csv
//! --months 2025-01:2025-04 --dataset data/dataset-2024/SOL --neuro runs/neuro-1/network.txt
//! [--news scores.csv] [--leverage 2] [--fee 0.05]`

use std::path::PathBuf;

use agent::Weights;
use agent::account::{AccountParams, AccountSummary, EventKind};
use agent::candles::from_csv;
use agent::decision::DecisionParams;
use agent::genome::{AgentParams, DivergenceGenes};
use agent::neural::Mlp;
use agent::news::{NewsParams, NewsScore, read_scores};
use agent::simulate::{SimConfig, SimResult, simulate_neural, simulate_params_with_news};
use chrono::{DateTime, Months, NaiveDate, Utc};
use rust_decimal::Decimal;
use rust_decimal_macros::dec;
use select::baseline::RandomTrader;
use trading::candle::Candle;

fn positions(a: &AccountSummary) -> usize {
    a.events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Open(_)))
        .count()
}

fn hand_params() -> AgentParams {
    let w = |open, exit| Weights { open, exit };
    let div = DivergenceGenes {
        rsi_low: dec!(30),
        rsi_high: dec!(70),
        lookahead: 3,
        exit_rsi_high: dec!(75),
        exit_rsi_low: dec!(30),
    };
    AgentParams {
        div15: w(dec!(2), dec!(1)),
        ema: w(dec!(1), dec!(1)),
        trend: w(dec!(1), dec!(1)),
        patterns: w(dec!(1), dec!(0.5)),
        spike: w(dec!(1), dec!(0.5)),
        obv_cross: w(dec!(1), dec!(1)),
        obv_div: w(dec!(1), dec!(0)),
        decision: DecisionParams {
            open_threshold: dec!(3),
            exit_threshold: dec!(2),
        },
        div15_rule: div,
        ema_fast: 9,
        ema_slow: 21,
        trend_period: 50,
        stop_pct: dec!(3),
        spike_period: 20,
        spike_factor: dec!(3),
        obv_ema: 20,
        obv_lookahead: 3,
        news: w(dec!(1), dec!(1)),
        news_rule: NewsParams {
            min_relevance: dec!(0.6),
            window: 8,
            threshold: dec!(1),
        },
        supertrend: Weights {
            open: dec!(0),
            exit: dec!(0),
        },
        supertrend_rule: agent::genome::SupertrendGenes {
            timeframe: trading::source::Timeframe::H4,
            period: 10,
            multiplier: dec!(3),
        },
    }
}

fn genes(text: &str) -> Vec<f64> {
    text.split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut candles_file, mut months, mut dataset, mut neuro, mut news_file) = (
        None::<String>,
        "2025-01:2025-04".to_string(),
        None::<PathBuf>,
        None::<PathBuf>,
        None::<String>,
    );
    let mut account = AccountParams {
        capital: dec!(1000),
        leverage: dec!(2),
        stop_pct: None,
        fee_pct: dec!(0.05),
    };
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--candles" => candles_file = Some(v),
            "--months" => months = v,
            "--dataset" => dataset = Some(PathBuf::from(v)),
            "--neuro" => neuro = Some(PathBuf::from(v)),
            "--news" => news_file = Some(v),
            "--leverage" => account.leverage = v.parse()?,
            "--fee" => account.fee_pct = v.parse()?,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let candles: Vec<Candle> = from_csv(&std::fs::read_to_string(
        candles_file.ok_or("--candles needed")?,
    )?)?;
    let news: Vec<NewsScore> = match &news_file {
        Some(f) => read_scores(&std::fs::read_to_string(f)?)?,
        None => Vec::new(),
    };
    let (a, b) = months.split_once(':').ok_or("--months FIRST:LAST")?;
    let day = |m: &str| -> Result<DateTime<Utc>, String> {
        Ok(NaiveDate::parse_from_str(&format!("{m}-01"), "%Y-%m-%d")
            .map_err(|e| e.to_string())?
            .and_hms_opt(0, 0, 0)
            .ok_or("date")?
            .and_utc())
    };
    let (start, last) = (day(a)?, day(b)?);
    let end = last.checked_add_months(Months::new(1)).ok_or("date")?;
    let mut periods = Vec::new();
    let mut t = start;
    while t < end {
        let u = t.checked_add_months(Months::new(1)).ok_or("date")?;
        periods.push((t, u));
        t = u;
    }

    // Agents: (name, params, network).
    let mut agents: Vec<(String, AgentParams, Option<Mlp>)> =
        vec![("hand-written".into(), hand_params(), None)];
    if let Some(dir) = &dataset {
        let text = std::fs::read_to_string(dir.join("months.csv"))?;
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().ok_or("empty months.csv")?.split(',').collect();
        let col = |n: &str| {
            header
                .iter()
                .position(|h| *h == n)
                .ok_or(format!("months.csv: no {n}"))
        };
        let (cm, ca, first) = (col("month")?, col("agent")?, col("evaluations")? + 1);
        // Genomes written before the Supertrend have fewer genes.
        let genes = header[first..]
            .iter()
            .take_while(|h| agent::genome::GENES.iter().any(|g| g.name == **h))
            .count();
        for line in lines {
            let f: Vec<&str> = line.split(',').collect();
            if f.get(ca) == Some(&"0") {
                let g: Vec<f64> = f[first..first + genes]
                    .iter()
                    .map(|x| x.parse().unwrap_or(0.5))
                    .collect();
                agents.push((format!("best of {}", f[cm]), AgentParams::decode(&g)?, None));
            }
        }
    }
    if let Some(file) = &neuro {
        let text = std::fs::read_to_string(file)?;
        let get = |k: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(&format!("{k} ")).map(str::to_string))
        };
        let hidden: usize = get("hidden").ok_or("network.txt: no hidden")?.parse()?;
        let rules = AgentParams::decode(&genes(&get("rules").ok_or("network.txt: no rules")?))?;
        let net = Mlp::from_genome(
            hidden,
            &genes(&get("network").ok_or("network.txt: no network")?),
        )?;
        agents.push(("common weighted (neuro rules)".into(), rules, None));
        agents.push(("neural network (neuro)".into(), rules, Some(net)));
    }

    let run = |p: &AgentParams, net: &Option<Mlp>, from, to| -> Result<SimResult, String> {
        let cfg = SimConfig { from, to, account };
        match net {
            Some(n) => simulate_neural(p, n, &candles, &news, &cfg),
            None => simulate_params_with_news(p, &candles, &news, &cfg),
        }
        .map_err(|e| e.to_string())
    };
    let month_names: Vec<String> = periods
        .iter()
        .map(|(f, _)| f.format("%Y-%m").to_string())
        .collect();
    println!(
        "{} {} -> {} (UTC), {}x, fee {}%, whole period in one simulation, then month by month (capital restarting)",
        if news.is_empty() {
            "without news,"
        } else {
            "with news,"
        },
        start.format("%Y-%m-%d"),
        end.format("%Y-%m-%d"),
        account.leverage.normalize(),
        account.fee_pct.normalize()
    );
    print!("\n{:<30} {:>13}", "agent", "whole period");
    for m in &month_names {
        print!(" {m:>9}");
    }
    println!();

    // Buy and hold.
    let bh = |from: DateTime<Utc>, to: DateTime<Utc>| -> Decimal {
        let month: Vec<&Candle> = candles
            .iter()
            .filter(|c| c.open_time >= from && c.open_time < to)
            .collect();
        match (month.first(), month.last()) {
            (Some(f), Some(l)) => (l.close / f.open - Decimal::ONE) * dec!(100) * account.leverage,
            _ => Decimal::ZERO,
        }
    };
    print!(
        "{:<30} {:>+12}%",
        "buy & hold (x leverage)",
        bh(start, end).round_dp(1)
    );
    for (f, t) in &periods {
        print!(" {:>+8}%", bh(*f, *t).round_dp(1));
    }
    println!();

    // Random traders: mean and best of 50 over the whole period.
    let rnd = |from, to, seed| -> Result<Decimal, String> {
        let t = RandomTrader {
            p_open: 1.0 / 32.0,
            p_close: 1.0 / 32.0,
            account: AccountParams {
                stop_pct: Some(dec!(3)),
                ..account
            },
        };
        Ok(t.run(&candles, from, to, seed)?.gain_pct)
    };
    let whole: Vec<Decimal> = (0..50)
        .map(|s| rnd(start, end, s))
        .collect::<Result<_, _>>()?;
    let mean = |v: &[Decimal]| v.iter().sum::<Decimal>() / Decimal::from(v.len().max(1) as u64);
    let best = |v: &[Decimal]| v.iter().copied().max().unwrap_or_default();
    let per_month: Vec<Vec<Decimal>> = periods
        .iter()
        .map(|(f, t)| {
            (0..50)
                .map(|s| rnd(*f, *t, s))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<_, _>>()?;
    print!(
        "{:<30} {:>+12}%",
        "random traders: mean of 50",
        mean(&whole).round_dp(1)
    );
    for m in &per_month {
        print!(" {:>+8}%", mean(m).round_dp(1));
    }
    println!();
    print!(
        "{:<30} {:>+12}%",
        "random traders: best of 50",
        best(&whole).round_dp(1)
    );
    for m in &per_month {
        print!(" {:>+8}%", best(m).round_dp(1));
    }
    println!();

    // The agents.
    let mut dataset_whole = Vec::new();
    let mut dataset_months: Vec<Vec<Decimal>> = vec![Vec::new(); periods.len()];
    for (name, p, net) in &agents {
        let w = run(p, net, start, end)?;
        let ms: Vec<SimResult> = periods
            .iter()
            .map(|(f, t)| run(p, net, *f, *t))
            .collect::<Result<_, _>>()?;
        if name.starts_with("best of") {
            dataset_whole.push(w.gain_pct());
            for (k, r) in ms.iter().enumerate() {
                dataset_months[k].push(r.gain_pct());
            }
            if !name.ends_with("-12") {
                continue; // only the last one is printed; the mean below
            }
        }
        print!(
            "{:<30} {:>+8}% ({:>3})",
            name,
            w.gain_pct().round_dp(1),
            positions(&w.account)
        );
        for r in &ms {
            print!(" {:>+8}%", r.gain_pct().round_dp(1));
        }
        println!();
    }
    if !dataset_whole.is_empty() {
        print!(
            "{:<30} {:>+12}%",
            format!("mean of the {} monthly bests", dataset_whole.len()),
            mean(&dataset_whole).round_dp(1)
        );
        for m in &dataset_months {
            print!(" {:>+8}%", mean(m).round_dp(1));
        }
        println!();
    }
    Ok(())
}
