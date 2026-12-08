//! Neuroevolution of the decision (spec F17): a small network replaces the
//! weighted sum of the votes; its weights are evolved on many assets and
//! months, then it is tested on months it never saw.
//!
//! 1. **Common rules**: among the agents of the dataset (the best
//!    `--candidates` per asset and training month, from `months.csv`), the
//!    rule settings whose weighted agent has the best mean month score over
//!    every asset × training month. Its rules (periods, levels, stop...) are
//!    kept; its weights and thresholds are replaced by the network.
//! 2. **Evolution of the network** (`select::evolve`): fitness = the mean
//!    month score of the network over every asset × training month.
//! 3. **Test**: the network and the common weighted agent on the validation
//!    and test months, against buy and hold (× leverage) and random traders.
//!
//! `cargo run --release -p select --example neuro -- --dataset data/dataset-2024
//! --candles-dir data/candles --news tools/news/data/scores-2024.csv
//! [--assets SOL,BTC,NEAR,SUI,XLM,ETH,AVAX] [--train 2024-01:2024-09]
//! [--val 2024-10:2024-10] [--test 2024-11:2024-12] [--hidden 16]
//! [--population 64] [--generations 60] [--candidates 3] [--seed 1]
//! [--leverage 2] [--fee 0.05] [--out runs/neuro]`

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use agent::account::{AccountParams, EventKind};
use agent::candles::from_csv;
use agent::genome::AgentParams;
use agent::neural::Mlp;
use agent::news::{NewsScore, read_scores};
use agent::simulate::{SimConfig, SimResult, simulate_neural, simulate_params_with_news};
use chrono::{DateTime, Months, NaiveDate, Utc};
use rust_decimal::Decimal;
use rust_decimal_macros::dec;
use select::month::{days, random_scores};
use select::score::{Activity, period_score};
use select::{EvolveConfig, Score, evolve};
use trading::candle::Candle;

/// One asset × month to simulate.
struct Case {
    asset: String,
    month: String,
    cfg: SimConfig,
}

/// Market data of an asset.
struct Market {
    candles: Vec<Candle>,
    news: Vec<NewsScore>,
}

fn positions(r: &SimResult) -> usize {
    r.account
        .events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Open(_)))
        .count()
}

fn score(r: &SimResult, c: &Case) -> Decimal {
    period_score(
        r.gain_pct(),
        positions(r),
        days(c.cfg.from, c.cfg.to),
        &Activity::default(),
    )
}

fn months(range: &str) -> Result<Vec<String>, String> {
    let (a, b) = range
        .split_once(':')
        .ok_or(format!("{range}: FIRST:LAST expected"))?;
    let parse = |m: &str| {
        NaiveDate::parse_from_str(&format!("{m}-01"), "%Y-%m-%d").map_err(|e| format!("{m}: {e}"))
    };
    let (mut d, last) = (parse(a)?, parse(b)?);
    let mut out = Vec::new();
    while d <= last {
        out.push(d.format("%Y-%m").to_string());
        d = d.checked_add_months(Months::new(1)).ok_or("date")?;
    }
    Ok(out)
}

fn cases(
    assets: &[String],
    months: &[String],
    account: AccountParams,
) -> Result<Vec<Case>, String> {
    let mut out = Vec::new();
    for asset in assets {
        for m in months {
            let from: DateTime<Utc> = NaiveDate::parse_from_str(&format!("{m}-01"), "%Y-%m-%d")
                .map_err(|e| e.to_string())?
                .and_hms_opt(0, 0, 0)
                .ok_or("date")?
                .and_utc();
            let to = from.checked_add_months(Months::new(1)).ok_or("date")?;
            out.push(Case {
                asset: asset.clone(),
                month: m.clone(),
                cfg: SimConfig { from, to, account },
            });
        }
    }
    Ok(out)
}

/// Run `f` on every case in parallel threads; results in case order.
fn parallel<T: Send>(
    cases: &[Case],
    f: impl Fn(&Case) -> Result<T, String> + Sync,
) -> Result<Vec<T>, String> {
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let chunk = cases.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let handles: Vec<_> = cases
            .chunks(chunk)
            .map(|c| s.spawn(|| c.iter().map(&f).collect::<Vec<_>>()))
            .collect();
        let mut out = Vec::new();
        for h in handles {
            for r in h.join().map_err(|_| "thread panicked".to_string())? {
                out.push(r?);
            }
        }
        Ok(out)
    })
}

fn mean(xs: &[Decimal]) -> Decimal {
    if xs.is_empty() {
        Decimal::ZERO
    } else {
        xs.iter().sum::<Decimal>() / Decimal::from(xs.len() as u64)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut dataset, mut candles_dir, mut news_file) = (
        PathBuf::from("data/dataset-2024"),
        PathBuf::from("data/candles"),
        None::<String>,
    );
    let mut assets = "SOL,BTC,NEAR,SUI,XLM,ETH,AVAX".to_string();
    let (mut train, mut val, mut test) = (
        "2024-01:2024-09".to_string(),
        "2024-10:2024-10".to_string(),
        "2024-11:2024-12".to_string(),
    );
    let (mut hidden, mut candidates) = (16usize, 3usize);
    let mut ecfg = EvolveConfig {
        population: 64,
        generations: 60,
        elite: 6,
        patience: 0,
        ..EvolveConfig::default()
    };
    let mut account = AccountParams {
        capital: dec!(1000),
        leverage: dec!(2),
        stop_pct: None,
        fee_pct: dec!(0.05),
    };
    let mut out = PathBuf::from("runs/neuro");
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--dataset" => dataset = PathBuf::from(v),
            "--candles-dir" => candles_dir = PathBuf::from(v),
            "--news" => news_file = Some(v),
            "--assets" => assets = v,
            "--train" => train = v,
            "--val" => val = v,
            "--test" => test = v,
            "--hidden" => hidden = v.parse()?,
            "--candidates" => candidates = v.parse()?,
            "--population" => ecfg.population = v.parse()?,
            "--generations" => ecfg.generations = v.parse()?,
            "--seed" => ecfg.seed = v.parse()?,
            "--leverage" => account.leverage = v.parse()?,
            "--fee" => account.fee_pct = v.parse()?,
            "--out" => out = PathBuf::from(v),
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let assets: Vec<String> = assets.split(',').map(str::to_string).collect();
    let scores = match &news_file {
        Some(f) => read_scores(&std::fs::read_to_string(f)?)?,
        None => Vec::new(),
    };
    let mut markets: BTreeMap<String, Market> = BTreeMap::new();
    for a in &assets {
        let file = candles_dir.join(format!("{a}USDT-15m-2024.csv"));
        let candles = from_csv(
            &std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?,
        )?;
        let mut news = scores.clone();
        if a != "SOL" {
            for n in &mut news {
                n.about_solana = Decimal::ZERO; // only the market-moving news count
            }
        }
        markets.insert(a.clone(), Market { candles, news });
    }
    let (train_m, val_m, test_m) = (months(&train)?, months(&val)?, months(&test)?);
    let train_cases = cases(&assets, &train_m, account)?;
    let m = |c: &Case| &markets[&c.asset];

    // ---- 1. Common rules: the best weighted agent on average.
    let mut genomes: Vec<Vec<f64>> = Vec::new();
    for a in &assets {
        let text = std::fs::read_to_string(dataset.join(a).join("months.csv"))?;
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().ok_or("empty months.csv")?.split(',').collect();
        let col = |n: &str| {
            header
                .iter()
                .position(|h| *h == n)
                .ok_or(format!("months.csv: no {n}"))
        };
        let (cm, ca, first_gene) = (col("month")?, col("agent")?, col("evaluations")? + 1);
        // Genomes written before the Supertrend have fewer genes.
        let genes = header[first_gene..]
            .iter()
            .take_while(|h| agent::genome::GENES.iter().any(|g| g.name == **h))
            .count();
        for line in lines {
            let f: Vec<&str> = line.split(',').collect();
            let agent: usize = f.get(ca).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX);
            if agent < candidates && f.get(cm).is_some_and(|mo| train_m.iter().any(|t| t == mo)) {
                let g: Vec<f64> = f[first_gene..first_gene + genes]
                    .iter()
                    .map(|x| x.parse().unwrap_or(0.5))
                    .collect();
                genomes.push(g);
            }
        }
    }
    println!(
        "{} candidate rule settings, {} assets x {} training months = {} cases",
        genomes.len(),
        assets.len(),
        train_m.len(),
        train_cases.len()
    );
    let mut best_rules: Option<(Decimal, AgentParams)> = None;
    for (k, g) in genomes.iter().enumerate() {
        let p = AgentParams::decode(g)?;
        let s = parallel(&train_cases, |c| {
            let r = simulate_params_with_news(&p, &m(c).candles, &m(c).news, &c.cfg)
                .map_err(|e| e.to_string())?;
            Ok(score(&r, c))
        })?;
        let avg = mean(&s);
        if best_rules.as_ref().is_none_or(|(b, _)| avg > *b) {
            println!(
                "  candidate {k}: mean score {} (best so far)",
                avg.round_dp(1)
            );
            best_rules = Some((avg, p));
        }
    }
    let (rules_score, rules) = best_rules.ok_or("no candidate")?;
    println!(
        "Common rules (weighted agent mean score {}): {rules}\n",
        rules_score.round_dp(1)
    );

    // ---- 2. Evolution of the network.
    let len = Mlp::genome_len(hidden);
    println!(
        "Network {} inputs -> {hidden} -> 4 ({len} weights), {} x {} generations",
        agent::neural::INPUTS,
        ecfg.population,
        ecfg.generations
    );
    let report = evolve(len, &ecfg, |genome: &[f64]| -> Result<Score, String> {
        let net = Mlp::from_genome(hidden, genome).map_err(|e| e.to_string())?;
        let mut s = Vec::with_capacity(train_cases.len());
        for c in &train_cases {
            let r = simulate_neural(&rules, &net, &m(c).candles, &m(c).news, &c.cfg)
                .map_err(|e| e.to_string())?;
            s.push(score(&r, c));
        }
        Ok(Score {
            fitness: mean(&s),
            details: Vec::new(),
        })
    })?;
    for (g, b) in report
        .best_per_generation
        .iter()
        .enumerate()
        .filter(|(g, _)| g % 5 == 0 || *g + 1 == report.generations)
    {
        println!("  generation {g:>3}: best mean score {}", b.round_dp(2));
    }
    let best = report.population.first().ok_or("empty population")?;
    let net = Mlp::from_genome(hidden, &best.genome)?;

    // ---- 3. Validation and test.
    let mut csv = String::from(
        "split,asset,month,buy_and_hold,random_mean,random_best,weighted,weighted_positions,network,network_positions\n",
    );
    for (split, ms) in [
        ("train", &train_m),
        ("validation", &val_m),
        ("test", &test_m),
    ] {
        let cs = cases(&assets, ms, account)?;
        let rows = parallel(&cs, |c| {
            let mk = m(c);
            let w = simulate_params_with_news(&rules, &mk.candles, &mk.news, &c.cfg)
                .map_err(|e| e.to_string())?;
            let n = simulate_neural(&rules, &net, &mk.candles, &mk.news, &c.cfg)
                .map_err(|e| e.to_string())?;
            let month: Vec<&Candle> = mk
                .candles
                .iter()
                .filter(|k| k.open_time >= c.cfg.from && k.open_time < c.cfg.to)
                .collect();
            let (first, last) = (
                month.first().ok_or("no candle")?,
                month.last().ok_or("no candle")?,
            );
            let bh = (last.close / first.open - Decimal::ONE) * dec!(100) * c.cfg.account.leverage;
            let rnd = random_scores(
                &mk.candles,
                c.cfg.from,
                c.cfg.to,
                c.cfg.account,
                &Activity::default(),
                50,
                7,
            )?;
            Ok((
                bh,
                mean(&rnd),
                rnd.first().copied().unwrap_or_default(),
                w,
                n,
            ))
        })?;
        println!("\n=== {split}");
        println!(
            "{:<6} {:<8} {:>10} {:>12} {:>12} {:>18} {:>18}",
            "asset",
            "month",
            "buy&hold",
            "random mean",
            "random best",
            "weighted (pos)",
            "network (pos)"
        );
        let (mut sw, mut sn, mut sb, mut sr) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (c, (bh, rm, rb, w, n)) in cs.iter().zip(&rows) {
            if split != "train" {
                println!(
                    "{:<6} {:<8} {:>+9}% {:>+11} {:>+11} {:>+10}% ({:>3}) {:>+10}% ({:>3})",
                    c.asset,
                    c.month,
                    bh.round_dp(1),
                    rm.round_dp(1),
                    rb.round_dp(1),
                    w.gain_pct().round_dp(1),
                    positions(w),
                    n.gain_pct().round_dp(1),
                    positions(n)
                );
            }
            let _ = writeln!(
                csv,
                "{split},{},{},{},{},{},{},{},{},{}",
                c.asset,
                c.month,
                bh.round_dp(2),
                rm.round_dp(2),
                rb.round_dp(2),
                w.gain_pct().round_dp(2),
                positions(w),
                n.gain_pct().round_dp(2),
                positions(n)
            );
            sw.push(w.gain_pct());
            sn.push(n.gain_pct());
            sb.push(*bh);
            sr.push(*rm);
        }
        println!(
            "mean gain: buy&hold {}%, random mean score {}, weighted {}%, network {}%",
            mean(&sb).round_dp(1),
            mean(&sr).round_dp(1),
            mean(&sw).round_dp(1),
            mean(&sn).round_dp(1)
        );
    }
    std::fs::create_dir_all(&out)?;
    std::fs::write(out.join("results.csv"), csv)?;
    let genes = |g: &[f64]| {
        g.iter()
            .map(|x| format!("{x:.6}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    std::fs::write(
        out.join("network.txt"),
        format!(
            "hidden {hidden}\nfitness {}\nnetwork {}\nrules {}\nrules_params \"{rules}\"\n",
            best.score.fitness,
            genes(&best.genome),
            genes(&rules.encode()),
        ),
    )?;
    println!("\nNetwork, rules and results in {}", out.display());
    Ok(())
}
