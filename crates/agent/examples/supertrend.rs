//! Backtest of the Supertrend rule (spec F23) through the graph:
//!
//! ```text
//! candles ──> Supertrend (transformer) ──> SupertrendFlip (condition, every candle) ──> account (action)
//! ```
//!
//! Always in the market: a buy closes the short and opens a long, a sell the
//! reverse, at the close of the candle of the signal; leverage and fees of
//! the simulated account (optional stop-loss). Results per year and over the
//! whole period, against buy and hold (× leverage, at most −100 %), on the
//! real candles and on their mirror (price → C / price: does the rule follow
//! the trend both ways, or only profit from the rise?).
//!
//! `cargo run --release -p agent --example supertrend -- --candles data/candles/SOLUSDT-15m-all.csv
//! [--timeframe 15m|1h|4h|1d] [--period 10] [--multiplier 3] [--sma] [--leverage 2] [--fee 0.05]
//! [--stop P] [--from 2021-01-01] [--to 2025-11-01]`

use std::sync::{Arc, Mutex};

use agent::Side;
use agent::account::{Account, AccountParams};
use agent::candles::from_csv;
use chrono::{DateTime, Datelike, NaiveDate, TimeDelta, Utc};
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use trading::action::{Action, ActionContext};
use trading::candle::Candle;
use trading::condition::Condition;
use trading::condition::supertrend::{SupertrendCandle, SupertrendFlip, SupertrendSignal};
use trading::error::{ActionError, ModifierError};
use trading::executor::{Clock, Executor};
use trading::graph::Graph;
use trading::modifier::NoModifier;
use trading::source::mock::MockSource;
use trading::source::{Item, Timeframe};
use trading::transformer::supertrend::{AtrKind, Supertrend};
use trading::trigger::{Detection, TriggerEvent, TriggerEventType, TriggerValue};

/// Every candle, with the Supertrend signal of that candle if any.
#[derive(Debug)]
struct Tick(Option<SupertrendSignal>);
impl TriggerValue for Tick {}

struct Ticked(SupertrendFlip);

impl Condition for Ticked {
    type Input = SupertrendCandle;
    type Value = Tick;
    type Modifier = NoModifier;
    fn warm_up(&self) -> usize {
        self.0.warm_up()
    }
    fn on_data(&mut self, item: Item<'_, SupertrendCandle>) -> Option<Detection<Tick>> {
        let signal = self.0.on_data(item).map(|d| d.value);
        Some(Detection {
            event_type: TriggerEventType::Other("tick"),
            value: Tick(signal),
        })
    }
    fn on_modifier(&mut self, m: NoModifier) -> Result<Option<Detection<Tick>>, ModifierError> {
        match m {}
    }
}

/// The account, always on the side of the trend.
struct FlipTrader(Arc<Mutex<Account>>);

impl Action for FlipTrader {
    type Value = Tick;
    type Input = SupertrendCandle;
    fn run(
        &mut self,
        event: TriggerEvent<'_, Tick, SupertrendCandle>,
        _: &mut ActionContext,
    ) -> Result<(), ActionError> {
        let mut a = self
            .0
            .lock()
            .map_err(|_| ActionError::Failed("lock".into()))?;
        let c = &event.data.data;
        a.candle(c);
        if let Some(s) = event.value.0 {
            let side = match s.signal {
                trading::condition::Signal::Bullish => Side::Long,
                trading::condition::Signal::Bearish => Side::Short,
            };
            if a.position() != Some(side) {
                a.exit(c);
                a.open(side, c);
            }
        }
        Ok(())
    }
}

/// Candles of `minutes` (multiple of 15) from 15m candles: complete periods only.
fn aggregate(candles: &[Candle], minutes: i64) -> Vec<Candle> {
    if minutes == 15 {
        return candles.to_vec();
    }
    let per = (minutes / 15) as usize;
    let mut out = Vec::new();
    let mut i = 0;
    while i < candles.len() {
        let start = candles[i].open_time;
        if start.timestamp() % (minutes * 60) != 0 {
            i += 1;
            continue;
        }
        let Some(group) = candles.get(i..i + per) else {
            break;
        };
        let complete = group
            .last()
            .is_some_and(|c| c.open_time == start + TimeDelta::minutes(minutes - 15));
        if complete {
            out.push(Candle {
                open_time: start,
                open: group[0].open,
                high: group.iter().map(|c| c.high).max().unwrap_or(group[0].high),
                low: group.iter().map(|c| c.low).min().unwrap_or(group[0].low),
                close: group[per - 1].close,
                volume: group.iter().map(|c| c.volume).sum(),
            });
            i += per;
        } else {
            i += 1;
        }
    }
    out
}

/// Run the rule on `candles` over `[from, to)`: (gain %, positions).
#[allow(clippy::too_many_arguments)]
fn backtest(
    candles: &[Candle],
    timeframe: Timeframe,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
    period: usize,
    multiplier: Decimal,
    kind: AtrKind,
    account: AccountParams,
) -> Result<(f64, usize), String> {
    let start = candles.partition_point(|c| c.open_time < from);
    let end = candles.partition_point(|c| c.open_time < to);
    let warm = (period * 10).min(start);
    let items = candles[start - warm..end].to_vec();
    let acc = Arc::new(Mutex::new(Account::new(account)?));
    let mut g = Graph::new();
    let src = g.source(MockSource::replay("asset", timeframe, items).with_bootstrap(warm));
    let st = g.transform(
        Supertrend::new(period, multiplier, kind).map_err(|e| e.to_string())?,
        &src,
    );
    let c = g.condition("supertrend", Ticked(SupertrendFlip::default()), &st);
    g.action(FlipTrader(acc.clone()), &c);
    Executor::new(g)
        .with_clock(Clock::Simulated(DateTime::<Utc>::UNIX_EPOCH))
        .with_tick(std::time::Duration::ZERO)
        .run()
        .map_err(|e| e.to_string())?;
    let s = acc.lock().map_err(|_| "lock")?.summary();
    let positions = s
        .events
        .iter()
        .filter(|e| matches!(e.kind, agent::account::EventKind::Open(_)))
        .count();
    Ok((s.gain_pct.to_f64().unwrap_or(0.0), positions))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut file = None::<String>;
    let (mut tf, mut period, mut multiplier, mut kind) = (
        "15m".to_string(),
        10usize,
        Decimal::from(3),
        AtrKind::Wilder,
    );
    let (mut leverage, mut fee, mut stop) = (Decimal::from(2), Decimal::new(5, 2), None::<Decimal>);
    let (mut from, mut to) = ("2021-01-01".to_string(), "2025-11-01".to_string());
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        if flag == "--sma" {
            kind = AtrKind::Simple;
            continue;
        }
        let v = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--candles" => file = Some(v),
            "--timeframe" => tf = v,
            "--period" => period = v.parse()?,
            "--multiplier" => multiplier = v.parse()?,
            "--leverage" => leverage = v.parse()?,
            "--fee" => fee = v.parse()?,
            "--stop" => stop = Some(v.parse()?),
            "--from" => from = v,
            "--to" => to = v,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let (minutes, timeframe) = match tf.as_str() {
        "15m" => (15, Timeframe::M15),
        "1h" => (60, Timeframe::H1),
        "4h" => (240, Timeframe::H4),
        "1d" => (1440, Timeframe::D1),
        _ => return Err("--timeframe: 15m, 1h, 4h or 1d".into()),
    };
    let day = |x: &str| -> Result<DateTime<Utc>, String> {
        Ok(NaiveDate::parse_from_str(x, "%Y-%m-%d")
            .map_err(|e| format!("{x}: {e}"))?
            .and_hms_opt(0, 0, 0)
            .ok_or("date")?
            .and_utc())
    };
    let (from, to) = (day(&from)?, day(&to)?);
    let base = from_csv(&std::fs::read_to_string(file.ok_or("--candles needed")?)?)?;
    let real = aggregate(&base, minutes);
    let mirror: Vec<Candle> = real
        .iter()
        .map(|k| {
            let inv = |x: Decimal| {
                if x.is_zero() {
                    x
                } else {
                    (Decimal::from(10_000) / x).round_dp(8)
                }
            };
            Candle {
                open: inv(k.open),
                high: inv(k.low),
                low: inv(k.high),
                close: inv(k.close),
                ..k.clone()
            }
        })
        .collect();
    let account = AccountParams {
        capital: Decimal::from(1000),
        leverage,
        stop_pct: stop,
        fee_pct: fee,
    };
    println!(
        "Supertrend ATR {period} ({:?}) x {multiplier}, {tf} candles, always in the market (flip = reverse), {}x, fee {}%{}",
        kind,
        leverage.normalize(),
        fee.normalize(),
        stop.map_or(String::new(), |s| format!(", stop {s}%"))
    );
    let bh = |cs: &[Candle], a: DateTime<Utc>, b: DateTime<Utc>| -> f64 {
        let v: Vec<&Candle> = cs
            .iter()
            .filter(|c| c.open_time >= a && c.open_time < b)
            .collect();
        match (v.first(), v.last()) {
            (Some(o), Some(c)) => ((c.close / o.open - Decimal::ONE).to_f64().unwrap_or(0.0)
                * 100.0
                * leverage.to_f64().unwrap_or(1.0))
            .max(-100.0),
            _ => 0.0,
        }
    };
    println!(
        "\n{:<10} {:>14} {:>22} {:>14} {:>22}",
        "period", "real: B&H", "real: Supertrend (pos)", "mirror: B&H", "mirror: Supertrend (pos)"
    );
    let mut periods: Vec<(String, DateTime<Utc>, DateTime<Utc>)> = Vec::new();
    let mut y = from.year();
    while let (Some(a), Some(b)) = (
        NaiveDate::from_ymd_opt(y, 1, 1).and_then(|d| d.and_hms_opt(0, 0, 0)),
        NaiveDate::from_ymd_opt(y + 1, 1, 1).and_then(|d| d.and_hms_opt(0, 0, 0)),
    ) {
        let (a, b) = (a.and_utc().max(from), b.and_utc().min(to));
        if a >= to {
            break;
        }
        periods.push((y.to_string(), a, b));
        y += 1;
    }
    periods.push(("all".to_string(), from, to));
    for (name, a, b) in periods {
        let (g, n) = backtest(&real, timeframe, a, b, period, multiplier, kind, account)?;
        let (gm, nm) = backtest(&mirror, timeframe, a, b, period, multiplier, kind, account)?;
        println!(
            "{:<10} {:>+13.1}% {:>+13.1}% ({:>5}) {:>+13.1}% {:>+13.1}% ({:>5})",
            name,
            bh(&real, a, b),
            g,
            n,
            bh(&mirror, a, b),
            gm,
            nm
        );
    }
    Ok(())
}
