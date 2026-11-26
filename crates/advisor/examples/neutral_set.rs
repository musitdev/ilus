//! Build a neutral data set of real weeks for one asset (spec F20).
//!
//! The candles are cut into complete weeks (Monday 00:00 UTC, no missing
//! candle), each classified by its return: rising (≥ +threshold), falling
//! (≤ −threshold) or flat; per class, `--test` weeks go to the test set and
//! `--calibration` weeks to the calibration set, at random (`--seed`), the
//! others to training. Writes the list of weeks and prints the statistics.
//!
//! `cargo run --release -p advisor --example neutral_set -- --candles data/candles/SOLUSDT-15m-all.csv
//! [--from 2020-09-07] [--to 2025-11-01] [--days 7] [--threshold 5] [--test 15]
//! [--calibration 10] [--seed 1] [--out data/neutral/SOL-weeks.csv]`

use advisor::segments::{Regime, Split, cut, split, to_csv};
use agent::candles::from_csv;
use chrono::{DateTime, NaiveDate, Utc};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut file = None::<String>;
    let (mut from, mut to) = ("2020-09-07".to_string(), "2025-11-01".to_string());
    let (mut days, mut threshold, mut test, mut cal, mut seed) =
        (7i64, 5.0f64, 15usize, 10usize, 1u64);
    let mut out = "data/neutral/SOL-weeks.csv".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--candles" => file = Some(v),
            "--from" => from = v,
            "--to" => to = v,
            "--days" => days = v.parse()?,
            "--threshold" => threshold = v.parse()?,
            "--test" => test = v.parse()?,
            "--calibration" => cal = v.parse()?,
            "--seed" => seed = v.parse()?,
            "--out" => out = v,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let day = |x: &str| -> Result<DateTime<Utc>, String> {
        Ok(NaiveDate::parse_from_str(x, "%Y-%m-%d")
            .map_err(|e| format!("{x}: {e}"))?
            .and_hms_opt(0, 0, 0)
            .ok_or("date")?
            .and_utc())
    };
    let candles = from_csv(&std::fs::read_to_string(file.ok_or("--candles needed")?)?)?;
    let raw = cut(&candles, day(&from)?, day(&to)?, days);
    let segs = split(&raw, threshold / 100.0, test, cal, seed);
    if let Some(dir) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&out, to_csv(&segs))?;

    println!(
        "{} complete segments of {days} days ({from} -> {to}), threshold ±{threshold} %",
        segs.len()
    );
    println!(
        "\n{:<12} {:>8} {:>13} {:>8}   mean return per segment",
        "", "rising", "falling", "flat"
    );
    for part in [Split::Train, Split::Calibration, Split::Test] {
        let n = |r: Regime| {
            segs.iter()
                .filter(|s| s.split == part && s.regime == r)
                .count()
        };
        let v: Vec<f64> = segs
            .iter()
            .filter(|s| s.split == part)
            .map(|s| s.ret * 100.0)
            .collect();
        let mean = v.iter().sum::<f64>() / v.len().max(1) as f64;
        println!(
            "{:<12} {:>8} {:>13} {:>8}   {:+.2} % ({} segments)",
            format!("{part:?}"),
            n(Regime::Up),
            n(Regime::Down),
            n(Regime::Flat),
            mean,
            v.len()
        );
    }
    for r in [Regime::Up, Regime::Down, Regime::Flat] {
        let v: Vec<f64> = segs
            .iter()
            .filter(|s| s.regime == r)
            .map(|s| s.ret * 100.0)
            .collect();
        println!(
            "  {r:?}: {} segments, mean {:+.1} %, from {:+.1} % to {:+.1} %",
            v.len(),
            v.iter().sum::<f64>() / v.len().max(1) as f64,
            v.iter().copied().fold(f64::INFINITY, f64::min),
            v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        );
    }
    let mut per_year = std::collections::BTreeMap::<String, usize>::new();
    for s in segs.iter().filter(|s| s.split == Split::Test) {
        *per_year
            .entry(s.start.format("%Y").to_string())
            .or_default() += 1;
    }
    let per_year: Vec<String> = per_year.iter().map(|(y, n)| format!("{y}: {n}")).collect();
    println!("\ntest weeks per year: {}", per_year.join(", "));
    println!("written to {out}");
    Ok(())
}
