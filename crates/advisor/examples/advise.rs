//! Trade advisor on live Binance data (spec F18): **what is reliable**.
//!
//! The direction of the market is not predictable from these data (spec
//! F19 – F22): it is yours to decide. The advisor gives what has been
//! validated on unseen periods:
//! - the **expected moves** up and down within 1 h, 4 h and 24 h, at 50 /
//!   75 / 90 % chances, in % and in price (to choose realistic targets and
//!   stops);
//! - for a target and a stop, the **odds**: target reached first, stop
//!   reached first, neither within the horizon; the **expected value** per
//!   trade net of fees and the **breakeven** win rate.
//!
//! At start: the 15m candles of the symbol from a cache updated with the
//! closed candles since (Binance: network), the advisor trained on the
//! history but the last `--calibration-days` (120), and its reliability
//! checked on those days (are the move levels reached as often as
//! announced, are the odds right?).
//!
//! Commands, answered on the last closed candle:
//!   TARGET% STOP%      e.g. `2 1`: the odds of a target 2 % / stop 1 %, long and short
//!   moves              the expected moves up and down
//!   suggest [1|4|24]   a stop beyond the usual noise and targets, with their odds (default 4 h)
//!   reliability        the check on the last days
//!   refresh | help | quit
//! or on the command line for one answer: `advise 2 1`, `advise moves`.
//!
//! `cargo run --release -p advisor --example advise -- [--symbol SOLUSDT]
//! [--cache data/candles/SOLUSDT-15m-advisor.csv] [--since 2022-01-01]
//! [--calibration-days 120] [--leverage 2] [--fee 0.05] [COMMAND]`

use std::io::{BufRead, Write};
use std::path::PathBuf;

use advisor::{Advisor, AdvisorParams, Odds, Sample, samples};
use agent::Side;
use agent::candles::{fetch_binance, from_csv, to_csv};
use chrono::{DateTime, Duration, NaiveDate, TimeDelta, Utc};
use rust_decimal::prelude::ToPrimitive;
use trading::candle::Candle;
use trading::source::Timeframe;

/// Reliability measured on the calibration days.
struct Reliability {
    /// Per horizon: share of the days' candles whose up / down move reached
    /// each announced level (expected: 1 − quantile).
    up_reached: Vec<Vec<f64>>,
    down_reached: Vec<Vec<f64>>,
    /// Odds of random targets / stops: (predicted, observed, count) per bin
    /// of the predicted P(target first), all horizons.
    bins: Vec<(f64, f64, usize)>,
    /// Mean absolute gap between predicted and observed per bin (weighted).
    calibration_error: f64,
}

struct Ctx {
    adv: Advisor,
    rel: Reliability,
    cal_days: i64,
    leverage: f64,
    fee: f64,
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

/// Check the moves and the odds on the calibration samples.
fn reliability(adv: &Advisor, cal: &[Sample], candles: &[Candle]) -> Reliability {
    let p = adv.params();
    let mut up_reached = Vec::new();
    let mut down_reached = Vec::new();
    for h in 0..p.horizons.len() {
        let (mut up, mut down, mut n) = (
            vec![0usize; p.quantiles.len()],
            vec![0usize; p.quantiles.len()],
            0usize,
        );
        for s in cal.iter().step_by(4) {
            let Some(o) = s.outcomes[h] else { continue };
            let (u, d) = adv.moves(s, h);
            for k in 0..p.quantiles.len() {
                up[k] += usize::from(o.up * 100.0 >= u[k]);
                down[k] += usize::from(o.down * 100.0 >= d[k]);
            }
            n += 1;
        }
        up_reached.push(up.iter().map(|x| *x as f64 / n.max(1) as f64).collect());
        down_reached.push(down.iter().map(|x| *x as f64 / n.max(1) as f64).collect());
    }
    let mut seed = 0x51ED_2701_A5A5_0F0Fu64;
    let mut unit = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut bins = vec![(0.0, 0.0, 0usize); 5];
    for (h, &hz) in p.horizons.iter().enumerate() {
        for s in cal.iter().step_by(16) {
            let z = |u: f64| (0.5f64.ln() + (16f64.ln() - 0.5f64.ln()) * u).exp();
            let (t, st) = (z(unit()) * s.sigma * 100.0, z(unit()) * s.sigma * 100.0);
            let side = if unit() < 0.5 {
                Side::Long
            } else {
                Side::Short
            };
            let Some(hit) = advisor::hit(candles, s.index, side, hz, t / 100.0, Some(st / 100.0))
            else {
                continue;
            };
            let pr = adv.odds(s, side, h, t, st).target;
            let b = ((pr * 5.0) as usize).min(4);
            bins[b].0 += pr;
            bins[b].1 += f64::from(u8::from(hit));
            bins[b].2 += 1;
        }
    }
    let total: usize = bins.iter().map(|b| b.2).sum();
    let bins: Vec<(f64, f64, usize)> = bins
        .into_iter()
        .filter(|b| b.2 > 0)
        .map(|b| (b.0 / b.2 as f64, b.1 / b.2 as f64, b.2))
        .collect();
    let calibration_error = bins
        .iter()
        .map(|b| (b.0 - b.1).abs() * b.2 as f64)
        .sum::<f64>()
        / total.max(1) as f64;
    Reliability {
        up_reached,
        down_reached,
        bins,
        calibration_error,
    }
}

fn print_reliability(ctx: &Ctx) {
    let p = ctx.adv.params();
    println!(
        "\nReliability on the last {} days (unseen by the training):",
        ctx.cal_days
    );
    println!("  move levels reached (announced 50 / 25 / 10 %):");
    for (h, &hz) in p.horizons.iter().enumerate() {
        let fmt = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{:.0}", x * 100.0))
                .collect::<Vec<_>>()
                .join(" / ")
        };
        println!(
            "    {:>2} h: up {} %, down {} %",
            hz / 4,
            fmt(&ctx.rel.up_reached[h]),
            fmt(&ctx.rel.down_reached[h])
        );
    }
    let bins: Vec<String> = ctx
        .rel
        .bins
        .iter()
        .map(|(pr, ob, n)| format!("{:.0}->{:.0}% ({n})", pr * 100.0, ob * 100.0))
        .collect();
    println!(
        "  odds of target before stop, predicted -> observed: {}",
        bins.join(", ")
    );
    println!(
        "  mean error of the odds: {:.1} points ({})",
        ctx.rel.calibration_error * 100.0,
        if ctx.rel.calibration_error < 0.05 {
            "reliable"
        } else {
            "use with caution"
        }
    );
    println!(
        "  the direction (long or short) is not predictable from these data: it is your decision.\n"
    );
}

/// The sample of the last closed candle.
fn sample_now(ctx: &Ctx, candles: &[Candle]) -> Result<(Sample, f64), String> {
    let t = candles.last().ok_or("no candle")?.open_time;
    let s = samples(
        candles,
        t,
        t + TimeDelta::minutes(15),
        &ctx.adv.params().horizons,
    )?;
    let s = s
        .into_iter()
        .last()
        .ok_or("no sample for the last candle")?;
    let entry = f(candles[s.index].close);
    Ok((s, entry))
}

fn header(s: &Sample, entry: f64) {
    println!(
        "\nprice {entry:.4} (close of the {} UTC candle), volatility {:.2} % per 15 min",
        s.time.format("%Y-%m-%d %H:%M"),
        s.sigma * 100.0
    );
}

fn moves(ctx: &Ctx, candles: &[Candle]) -> Result<(), String> {
    let (s, entry) = sample_now(ctx, candles)?;
    header(&s, entry);
    let p = ctx.adv.params();
    let q: Vec<String> = p
        .quantiles
        .iter()
        .map(|q| format!("{:.0}%", q * 100.0))
        .collect();
    println!("expected moves (the highest / lowest price reached within the horizon):");
    for (h, &hz) in p.horizons.iter().enumerate() {
        let (up, down) = ctx.adv.moves(&s, h);
        let fmt = |v: &[f64], dir: f64| {
            v.iter()
                .zip(&q)
                .map(|(x, q)| {
                    format!(
                        "{q} chance {}{x:.2}% ({:.4})",
                        if dir > 0.0 { "+" } else { "-" },
                        entry * (1.0 + dir * x / 100.0)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!("  within {:>2} h  up:   {}", hz / 4, fmt(&up, 1.0));
        println!("              down: {}", fmt(&down, -1.0));
    }
    println!(
        "(for a long, the up moves are targets and the down moves the noise to keep the stop out of; the reverse for a short)\n"
    );
    Ok(())
}

fn odds_table(ctx: &Ctx, s: &Sample, entry: f64, target: f64, stop: f64) {
    let p = ctx.adv.params();
    println!(
        "  long:  target {:.4}, stop {:.4}      short: target {:.4}, stop {:.4}",
        entry * (1.0 + target / 100.0),
        entry * (1.0 - stop / 100.0),
        entry * (1.0 - target / 100.0),
        entry * (1.0 + stop / 100.0)
    );
    let be = Odds::breakeven(target, stop, ctx.fee);
    println!(
        "  breakeven: the target must come first {:.0}% of the time (risk / reward {:.2}, fees {}% x 2)",
        be * 100.0,
        target / stop,
        ctx.fee
    );
    println!(
        "\n              side    target first  stop first  neither   expected value per trade"
    );
    for (h, &hz) in p.horizons.iter().enumerate() {
        for (k, side) in [Side::Long, Side::Short].into_iter().enumerate() {
            let o = ctx.adv.odds(s, side, h, target, stop);
            let ev = o.expected_value(target, stop, ctx.fee);
            let label = if k == 0 {
                format!("within {:>2} h", hz / 4)
            } else {
                String::new()
            };
            println!(
                "  {label:<11} {:<6} {:>8.0}%   {:>8.0}%   {:>6.0}%    {:+.2}% ({:+.2}% at {}x)",
                format!("{side:?}").to_lowercase(),
                o.target * 100.0,
                o.stop * 100.0,
                o.neither * 100.0,
                ev,
                ev * ctx.leverage,
                ctx.leverage
            );
        }
    }
}

fn odds(ctx: &Ctx, candles: &[Candle], target: f64, stop: f64) -> Result<(), String> {
    let (s, entry) = sample_now(ctx, candles)?;
    header(&s, entry);
    println!("target {target}% / stop {stop}%");
    odds_table(ctx, &s, entry, target, stop);
    println!(
        "\n(long and short are close: the direction is not predictable from these data; the expected value is about minus\n the fees on average: the target / stop shapes the risk, your view of the direction is what can make it pay)\n"
    );
    Ok(())
}

fn suggest(ctx: &Ctx, candles: &[Candle], hours: usize) -> Result<(), String> {
    let p = ctx.adv.params();
    let h = p
        .horizons
        .iter()
        .position(|&x| x == hours * 4)
        .ok_or(format!("suggest: horizon {hours} h unknown (1, 4 or 24)"))?;
    let (s, entry) = sample_now(ctx, candles)?;
    header(&s, entry);
    let (up, down) = ctx.adv.moves(&s, h);
    let k75 = p
        .quantiles
        .iter()
        .position(|&q| (q - 0.75).abs() < 1e-9)
        .unwrap_or(1);
    // The stop beyond the usual noise: the 75 % adverse move (long: down).
    let stop = ((down[k75].max(up[k75])) * 20.0).ceil() / 20.0;
    println!(
        "suggestion within {hours} h: stop {stop:.2}% (beyond 75 % of the usual moves against you)"
    );
    for (k, q) in p.quantiles.iter().enumerate() {
        let target = (up[k].min(down[k]) * 20.0).round().max(1.0) / 20.0;
        println!(
            "\n  target {target:.2}% (the {:.0} % move level):",
            q * 100.0
        );
        let o = [Side::Long, Side::Short].map(|side| ctx.adv.odds(&s, side, h, target, stop));
        for (side, o) in [Side::Long, Side::Short].iter().zip(o) {
            let ev = o.expected_value(target, stop, ctx.fee);
            let px = if *side == Side::Long {
                entry * (1.0 + target / 100.0)
            } else {
                entry * (1.0 - target / 100.0)
            };
            let st = if *side == Side::Long {
                entry * (1.0 - stop / 100.0)
            } else {
                entry * (1.0 + stop / 100.0)
            };
            println!(
                "    {:<6} target {px:.4}, stop {st:.4}: target first {:.0}%, stop first {:.0}%, neither {:.0}%, expected {:+.2}% per trade",
                format!("{side:?}").to_lowercase(),
                o.target * 100.0,
                o.stop * 100.0,
                o.neither * 100.0,
                ev
            );
        }
    }
    println!(
        "\n(without an edge on the direction, every target / stop is worth about minus the fees on average: it only shapes\n the risk; choose the side yourself, your view of the direction is what can make the trade pay)\n"
    );
    Ok(())
}

fn answer(ctx: &Ctx, candles: &[Candle], words: &[&str]) -> Result<(), String> {
    let num = |w: &str| w.trim_end_matches('%').parse::<f64>().ok();
    match words {
        ["moves" | "m", ..] => moves(ctx, candles),
        ["suggest" | "s"] => suggest(ctx, candles, 4),
        ["suggest" | "s", h, ..] => suggest(
            ctx,
            candles,
            h.trim_end_matches('h')
                .parse()
                .map_err(|_| format!("{h}: 1, 4 or 24"))?,
        ),
        ["reliability" | "r", ..] => {
            print_reliability(ctx);
            Ok(())
        }
        [t, st, ..] => match (num(t), num(st)) {
            (Some(t), Some(st)) if t > 0.0 && st > 0.0 => odds(ctx, candles, t, st),
            _ => Err("TARGET% STOP% (positive), moves, suggest [1|4|24], reliability".into()),
        },
        _ => Err("TARGET% STOP%, moves, suggest [1|4|24], reliability, refresh, help, quit".into()),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut symbol = "SOLUSDT".to_string();
    let mut cache = None::<PathBuf>;
    let mut since = NaiveDate::from_ymd_opt(2022, 1, 1).ok_or("date")?;
    let (mut cal_days, mut leverage, mut fee) = (120i64, 2.0f64, 0.05f64);
    let mut command: Vec<String> = Vec::new();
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
            "--leverage" => leverage = args.next().ok_or("--leverage needs a value")?.parse()?,
            "--fee" => fee = args.next().ok_or("--fee needs a value")?.parse()?,
            _ => command.push(a),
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
    let p = AdvisorParams {
        hit_pairs: 0,
        fee_pct: fee,
        ..AdvisorParams::default()
    };
    let cal_from = last - Duration::days(cal_days);
    let train = samples(&candles, since, cal_from, &p.horizons)?;
    let cal = samples(&candles, cal_from, last, &p.horizons)?;
    eprintln!(
        "training on {} candles, checking on {} (last {cal_days} days)...",
        train.len(),
        cal.len()
    );
    let adv = Advisor::train(&candles, &train, &cal, p)?;
    let rel = reliability(&adv, &cal, &candles);
    let ctx = Ctx {
        adv,
        rel,
        cal_days,
        leverage,
        fee,
    };

    if !command.is_empty() {
        let words: Vec<&str> = command.iter().map(String::as_str).collect();
        answer(&ctx, &candles, &words)?;
        return Ok(());
    }
    print_reliability(&ctx);
    println!(
        "{symbol} advisor ready. Type: TARGET% STOP% (e.g. 2 1), moves, suggest [1|4|24], reliability, refresh, help, quit"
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
                    "  TARGET% STOP%      e.g. 2 1: odds of target 2 % / stop 1 %, long and short, expected value"
                );
                println!("  moves              expected moves up and down within 1 h / 4 h / 24 h");
                println!(
                    "  suggest [1|4|24]   a stop beyond the usual noise and targets with their odds (default 4 h)"
                );
                println!("  reliability        the check on the last days");
                println!("  refresh            fetch the candles closed since");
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
                if let Err(e) = answer(&ctx, &candles, &words) {
                    println!("  {e}");
                }
            }
        }
    }
    Ok(())
}
