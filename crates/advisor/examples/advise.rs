//! Interactive trade advisor on live Binance data (spec F18).
//!
//! At start: the 15m candles of the symbol, from a cache file updated with
//! the candles closed since (fetched from Binance: network), the advisor
//! trained on the history but the last `--calibration-days` (default 120),
//! calibrated on those days, and its reliability measured on them (AUC of
//! the direction on those days: below 0.55 no measurable edge, 0.55 - 0.60 a
//! weak edge, from 0.60 an edge).
//!
//! Then type, answered on the last closed candle:
//!   TARGET% STOP%                      e.g. `2 1`: long and short compared
//!                                      (P(target before stop) now, direction
//!                                      probability), and how much that
//!                                      comparison was worth on the last days
//!   long | short [TARGET% [STOP%]]     one side in detail
//!   refresh | help | quit
//! or give it on the command line for one answer: `advise 2 1`.
//!
//! `cargo run --release -p advisor --example advise -- [--symbol SOLUSDT]
//! [--cache data/candles/SOLUSDT-15m-advisor.csv] [--since 2022-01-01]
//! [--calibration-days 120] [long|short [TARGET [STOP]]]`

use std::io::{BufRead, Write};
use std::path::PathBuf;

use advisor::{Advice, Advisor, AdvisorParams, Sample, samples};
use agent::Side;
use agent::candles::{fetch_binance, from_csv, to_csv};
use chrono::{DateTime, Duration, NaiveDate, TimeDelta, Utc};
use rust_decimal::prelude::ToPrimitive;
use trading::candle::Candle;
use trading::source::Timeframe;

/// Reliability of the direction, measured on the calibration days.
struct Reliability {
    /// Per horizon and side (long, short): AUC and base rate.
    auc: Vec<(f64, f64)>,
    base: Vec<(f64, f64)>,
    /// Per horizon, on the calibration days with random target / stop
    /// pairs: share of the proposals whose side with the higher P(target
    /// before stop) reached its target, share for the other side, count.
    choice: Vec<(f64, f64, usize)>,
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
        return 0.5;
    }
    (rank_sum - (pos * (pos + 1)) as f64 / 2.0) / (pos * neg) as f64
}

fn f(d: rust_decimal::Decimal) -> f64 {
    d.to_f64().unwrap_or(0.0)
}

/// Candles from the cache, updated with the ones closed since (Binance).
fn update(
    cache: &PathBuf,
    symbol: &str,
    since: DateTime<Utc>,
    candles: &mut Vec<Candle>,
) -> Result<usize, String> {
    let from = candles.last().map_or(since - Duration::days(31), |c| {
        c.open_time + TimeDelta::minutes(15)
    });
    let now = Utc::now();
    if now - from < TimeDelta::minutes(15) {
        return Ok(0);
    }
    let new = fetch_binance(symbol, Timeframe::M15, from, now)?;
    let n = new.len();
    candles.extend(
        new.into_iter()
            .filter(|c| c.open_time + TimeDelta::minutes(15) <= now),
    );
    candles.dedup_by_key(|c| c.open_time);
    if let Some(dir) = cache.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(cache, to_csv(candles)).map_err(|e| e.to_string())?;
    Ok(n)
}

fn print_advice(
    a: &Advice,
    side: Side,
    entry: f64,
    rel: &Reliability,
    p: &AdvisorParams,
    target: Option<f64>,
    stop: Option<f64>,
) {
    let sign = if side == Side::Long { 1.0 } else { -1.0 };
    println!(
        "\n{side:?} at {:.4} (close of the {} UTC candle), volatility {:.2} % per 15 min",
        entry,
        a.time.format("%Y-%m-%d %H:%M"),
        a.sigma_pct
    );
    if let Some(t) = target {
        print!("target {t}% ({:.4})", entry * (1.0 + sign * t / 100.0));
        match stop {
            Some(s) => println!(", stop {s}% ({:.4})", entry * (1.0 - sign * s / 100.0)),
            None => println!(", no stop"),
        }
    }
    let q: Vec<String> = p
        .quantiles
        .iter()
        .map(|q| format!("{:.0}%", q * 100.0))
        .collect();
    for (h, ha) in a.horizons.iter().enumerate() {
        let hours = ha.candles as f64 / 4.0;
        let (auc, base) = if side == Side::Long {
            (rel.auc[h].0, rel.base[h].0)
        } else {
            (rel.auc[h].1, rel.base[h].1)
        };
        println!("\n  within {hours} h:");
        let edge = if auc >= 0.60 {
            format!("edge measured (AUC {auc:.2} on the last days)")
        } else if auc >= 0.55 {
            format!("weak edge, use with caution (AUC {auc:.2} on the last days)")
        } else {
            format!(
                "NO measurable edge (AUC {auc:.2} on the last days, usually right {:.0}% of the time)",
                base * 100.0
            )
        };
        println!(
            "    moves your way (net of fees): {:.0}%  -- {edge}",
            ha.p_direction * 100.0
        );
        let fav: Vec<String> = ha
            .favourable
            .iter()
            .zip(&q)
            .map(|(x, q)| {
                format!(
                    "{q} chance >= {x:.2}% ({:.4})",
                    entry * (1.0 + sign * x / 100.0)
                )
            })
            .collect();
        let adv: Vec<String> = ha
            .adverse
            .iter()
            .zip(&q)
            .map(|(x, q)| {
                format!(
                    "{q} chance >= {x:.2}% ({:.4})",
                    entry * (1.0 - sign * x / 100.0)
                )
            })
            .collect();
        println!("    best move your way:     {}", fav.join(", "));
        println!("    worst move against you: {}", adv.join(", "));
        if let Some(pt) = ha.p_target {
            let what = if stop.is_some() {
                "target reached before the stop"
            } else {
                "target reached"
            };
            println!("    {what}: {:.0}%", pt * 100.0);
        }
    }
    println!();
}

fn parse_trade(words: &[&str]) -> Result<(Side, Option<f64>, Option<f64>), String> {
    let side = match words.first().map(|w| w.to_lowercase()) {
        Some(w) if w == "long" || w == "buy" => Side::Long,
        Some(w) if w == "short" || w == "sell" => Side::Short,
        _ => return Err("long | short [TARGET% [STOP%]]".into()),
    };
    let num = |k: usize| -> Result<Option<f64>, String> {
        words
            .get(k)
            .map(|w| {
                w.trim_end_matches('%')
                    .parse::<f64>()
                    .map_err(|_| format!("{w}: a number in % expected"))
            })
            .transpose()
    };
    let (target, stop) = (num(1)?, num(2)?);
    if target.is_some_and(|t| t <= 0.0) || stop.is_some_and(|s| s <= 0.0) {
        return Err("target and stop are positive % of the entry".into());
    }
    Ok((side, target, stop))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut symbol = "SOLUSDT".to_string();
    let mut cache = None::<PathBuf>;
    let mut since = NaiveDate::from_ymd_opt(2022, 1, 1).ok_or("date")?;
    let mut cal_days = 120i64;
    let mut trade: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--symbol" => symbol = args.next().ok_or("--symbol needs a value")?,
            "--cache" => cache = Some(PathBuf::from(args.next().ok_or("--cache needs a value")?)),
            "--since" => {
                since = NaiveDate::parse_from_str(
                    &args.next().ok_or("--since needs a value")?,
                    "%Y-%m-%d",
                )?
            }
            "--calibration-days" => {
                cal_days = args
                    .next()
                    .ok_or("--calibration-days needs a value")?
                    .parse()?
            }
            _ => trade.push(a),
        }
    }
    let cache =
        cache.unwrap_or_else(|| PathBuf::from(format!("data/candles/{symbol}-15m-advisor.csv")));
    let since = since.and_hms_opt(0, 0, 0).ok_or("date")?.and_utc();

    let mut candles = if cache.exists() {
        from_csv(&std::fs::read_to_string(&cache)?)?
    } else {
        Vec::new()
    };
    eprintln!(
        "{} cached candles; fetching the new ones from Binance...",
        candles.len()
    );
    let n = update(&cache, &symbol, since, &mut candles)?;
    let last = candles.last().ok_or("no candle")?.open_time;
    eprintln!(
        "{n} new candles, last closed candle {} UTC",
        last.format("%Y-%m-%d %H:%M")
    );

    // Train on the history but the last days, calibrate on them.
    let p = AdvisorParams::default();
    let cal_from = last - Duration::days(cal_days);
    let train = samples(&candles, since, cal_from, &p.horizons)?;
    let cal = samples(&candles, cal_from, last, &p.horizons)?;
    eprintln!(
        "training on {} candles, calibrating on {} (last {cal_days} days)...",
        train.len(),
        cal.len()
    );
    let adv = Advisor::train(&candles, &train, &cal, p.clone())?;
    let fee = 2.0 * p.fee_pct / 100.0;
    let mut rel = Reliability {
        auc: Vec::new(),
        base: Vec::new(),
        choice: Vec::new(),
    };
    for h in 0..p.horizons.len() {
        let mut both = [(0.0, 0.0); 2];
        for (k, side) in [Side::Long, Side::Short].into_iter().enumerate() {
            let pairs: Vec<(f64, bool)> = cal
                .iter()
                .filter_map(|s: &Sample| {
                    Some((
                        adv.probabilities(s, side)[h],
                        s.outcomes[h]?.ret_for(side) > fee,
                    ))
                })
                .collect();
            let base = pairs.iter().filter(|x| x.1).count() as f64 / pairs.len().max(1) as f64;
            both[k] = (auc(&pairs), base);
        }
        rel.auc.push((both[0].0, both[1].0));
        rel.base.push((both[0].1, both[1].1));
    }

    // How useful is the choice of the side, on the calibration days?
    let mut seed = 0x51ED_2701_A5A5_0F0Fu64;
    let mut unit = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for (h, &hz) in p.horizons.iter().enumerate() {
        let (mut best, mut other, mut n) = (0usize, 0usize, 0usize);
        for s in cal.iter().step_by(8) {
            let z = |u: f64| (0.5f64.ln() + (16f64.ln() - 0.5f64.ln()) * u).exp();
            let (t, st) = (z(unit()) * s.sigma * 100.0, z(unit()) * s.sigma * 100.0);
            let pl = adv.p_hit(s, Side::Long, h, t, st);
            let ps = adv.p_hit(s, Side::Short, h, t, st);
            let hl = advisor::hit(
                &candles,
                s.index,
                Side::Long,
                hz,
                t / 100.0,
                Some(st / 100.0),
            );
            let hs = advisor::hit(
                &candles,
                s.index,
                Side::Short,
                hz,
                t / 100.0,
                Some(st / 100.0),
            );
            if let (Some(hl), Some(hs)) = (hl, hs) {
                let (b, o) = if pl >= ps { (hl, hs) } else { (hs, hl) };
                best += usize::from(b);
                other += usize::from(o);
                n += 1;
            }
        }
        rel.choice.push((
            best as f64 / n.max(1) as f64,
            other as f64 / n.max(1) as f64,
            n,
        ));
    }

    let compare = |candles: &Vec<Candle>, target: f64, stop: f64| -> Result<(), String> {
        let t = candles.last().ok_or("no candle")?.open_time;
        let s = samples(candles, t, t + TimeDelta::minutes(15), &p.horizons)?;
        let sample = s.last().ok_or("no sample for the last candle")?;
        let entry = f(candles[sample.index].close);
        let long = adv.advise(sample, Side::Long, Some(target), Some(stop));
        let short = adv.advise(sample, Side::Short, Some(target), Some(stop));
        println!(
            "\ntarget {target}% / stop {stop}% from {entry:.4} (close of the {} UTC candle), volatility {:.2} % per 15 min",
            long.time.format("%Y-%m-%d %H:%M"),
            long.sigma_pct
        );
        println!(
            "  long:  target {:.4}, stop {:.4}      short: target {:.4}, stop {:.4}",
            entry * (1.0 + target / 100.0),
            entry * (1.0 - stop / 100.0),
            entry * (1.0 - target / 100.0),
            entry * (1.0 + stop / 100.0)
        );
        println!("\n              target before stop            moves your way (net of fees)");
        println!("              long    short   higher        long    short");
        for h in 0..p.horizons.len() {
            let (l, sh) = (&long.horizons[h], &short.horizons[h]);
            let (pl, ps) = (
                l.p_target_now.unwrap_or(0.0),
                sh.p_target_now.unwrap_or(0.0),
            );
            let higher = if (pl - ps).abs() < 0.005 {
                "equal".to_string()
            } else if pl > ps {
                format!("long +{:.0}", (pl - ps) * 100.0)
            } else {
                format!("short +{:.0}", (ps - pl) * 100.0)
            };
            println!(
                "  within {:>2} h  {:>4.0}%   {:>4.0}%   {:<12}  {:>4.0}%   {:>4.0}%",
                l.candles / 4,
                pl * 100.0,
                ps * 100.0,
                higher,
                l.p_direction * 100.0,
                sh.p_direction * 100.0
            );
        }
        println!(
            "\n  how much the comparison was worth on the last {cal_days} days (random targets / stops):"
        );
        for (h, (b, o, n)) in rel.choice.iter().enumerate() {
            let gap = (b - o) * 100.0;
            let verdict = if gap >= 5.0 {
                "a useful difference"
            } else if gap >= 2.0 {
                "a small difference, use with caution"
            } else {
                "no significant difference: the direction is yours to decide"
            };
            println!(
                "    {:>2} h: the side with the higher chance reached its target {:.0}% of the time, the other {:.0}% ({n} proposals): {verdict}",
                p.horizons[h] / 4,
                b * 100.0,
                o * 100.0
            );
        }
        println!();
        Ok(())
    };

    let answer = |candles: &Vec<Candle>, words: &[&str]| -> Result<(), String> {
        // `TARGET STOP`: both sides compared.
        if let (Some(t), Some(st)) = (words.first(), words.get(1)) {
            let num = |w: &str| w.trim_end_matches('%').parse::<f64>().ok();
            if let (Some(t), Some(st)) = (num(t), num(st)) {
                if t <= 0.0 || st <= 0.0 {
                    return Err("target and stop are positive % of the entry".into());
                }
                return compare(candles, t, st);
            }
        }

        let (side, target, stop) = parse_trade(words)?;
        let t = candles.last().ok_or("no candle")?.open_time;
        let s = samples(candles, t, t + TimeDelta::minutes(15), &p.horizons)?;
        let sample = s.last().ok_or("no sample for the last candle")?;
        let entry = f(candles[sample.index].close);
        print_advice(
            &adv.advise(sample, side, target, stop),
            side,
            entry,
            &rel,
            &p,
            target,
            stop,
        );
        Ok(())
    };

    if !trade.is_empty() {
        let words: Vec<&str> = trade.iter().map(String::as_str).collect();
        answer(&candles, &words)?;
        return Ok(());
    }
    println!(
        "{symbol} advisor ready. Type: TARGET% STOP% (e.g. 2 1), long | short [TARGET% [STOP%]], refresh, help, quit"
    );
    let stdin = std::io::stdin();
    loop {
        print!("> ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.first().copied() {
            None => continue,
            Some("quit" | "exit" | "q") => break,
            Some("help" | "h" | "?") => {
                println!(
                    "  TARGET% STOP%                    e.g. 2 1: long and short compared (target 2 %, stop 1 %)"
                );
                println!(
                    "  long | short [TARGET% [STOP%]]   one side in detail, e.g. long, short 2, long 2 1"
                );
                println!("  refresh                          fetch the candles closed since");
                println!("  quit");
            }
            Some("refresh") => match update(&cache, &symbol, since, &mut candles) {
                Ok(n) => println!(
                    "  {n} new candles, last {}",
                    candles
                        .last()
                        .map(|c| c.open_time.format("%Y-%m-%d %H:%M").to_string())
                        .unwrap_or_default()
                ),
                Err(e) => println!("  error: {e}"),
            },
            Some(_) => {
                if let Err(e) = update(&cache, &symbol, since, &mut candles) {
                    println!("  (could not refresh the candles: {e})");
                }
                if let Err(e) = answer(&candles, &words) {
                    println!("  {e}");
                }
            }
        }
    }
    Ok(())
}
