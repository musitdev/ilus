//! Fetch the 15m candles of a Binance pair into a CSV file (the format of
//! `agent::candles`), e.g. for the training data of several assets.
//!
//! `cargo run --release -p agent --example fetch_candles -- --symbol BTCUSDT
//! --from 2023-12-01 --to 2025-01-01 --out data/BTC-2024.csv`

use agent::candles::{fetch_binance, to_csv};
use chrono::NaiveDate;
use trading::source::Timeframe;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut symbol, mut from, mut to, mut out) = (None, None, None, None);
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--symbol" => symbol = Some(v),
            "--from" => from = Some(NaiveDate::parse_from_str(&v, "%Y-%m-%d")?),
            "--to" => to = Some(NaiveDate::parse_from_str(&v, "%Y-%m-%d")?),
            "--out" => out = Some(v),
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let day = |d: Option<NaiveDate>, name: &str| -> Result<_, String> {
        d.and_then(|d| d.and_hms_opt(0, 0, 0))
            .map(|t| t.and_utc())
            .ok_or(format!("--{name} YYYY-MM-DD needed"))
    };
    let symbol = symbol.ok_or("--symbol needed (e.g. BTCUSDT)")?;
    let out = out.ok_or("--out file.csv needed")?;
    let candles = fetch_binance(&symbol, Timeframe::M15, day(from, "from")?, day(to, "to")?)?;
    let gaps = candles
        .windows(2)
        .filter(|w| w[1].open_time - w[0].open_time != Timeframe::M15.duration())
        .count();
    if let Some(dir) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&out, to_csv(&candles))?;
    println!("{symbol}: {} candles, {gaps} gaps -> {out}", candles.len());
    Ok(())
}
