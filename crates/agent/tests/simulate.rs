//! `simulate` (spec F10) on two months of real SOL/USDT 15m candles
//! (tests/data, no network).

use std::str::FromStr;

use agent::Side;
use agent::account::{AccountParams, CloseReason, EventKind};
use agent::genome::{AgentParams, GENOME_LEN, GENOME_LEN_V1};
use agent::simulate::{SimConfig, SimError, history_needed, simulate};
use chrono::{DateTime, TimeZone, Utc};
use rust_decimal::Decimal;
use rust_decimal_macros::dec;
use trading::candle::Candle;

const DATA: &str = include_str!("data/solusdt_15m_2026-09-24_2026-11-24.csv");

fn load() -> Vec<Candle> {
    DATA.lines()
        .skip(1)
        .map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            let d = |i: usize| Decimal::from_str(f[i]).unwrap();
            Candle {
                open_time: DateTime::from_timestamp_millis(f[0].parse().unwrap()).unwrap(),
                open: d(1),
                high: d(2),
                low: d(3),
                close: d(4),
                volume: d(5),
            }
        })
        .collect()
}

fn config(leverage: Decimal, stop: Option<Decimal>, fee: Decimal) -> SimConfig {
    SimConfig {
        from: Utc.with_ymd_and_hms(2026, 9, 28, 0, 0, 0).unwrap(),
        to: Utc.with_ymd_and_hms(2026, 11, 24, 0, 0, 0).unwrap(),
        account: AccountParams {
            capital: dec!(1000),
            leverage,
            stop_pct: stop,
            fee_pct: fee,
        },
    }
}

/// A genome that trades: moderate weights and thresholds.
fn trading_genome() -> Vec<f64> {
    let mut g = vec![0.5; GENOME_LEN_V1];
    g[14] = 0.2; // open threshold ~2.25
    g[15] = 0.1; // exit threshold ~1.25
    g
}

#[test]
fn every_trade_is_accounted_for() {
    let candles = load();
    let cfg = config(dec!(2), Some(dec!(3)), dec!(0.05));
    let r = simulate(&trading_genome(), &candles, &cfg).unwrap();
    let a = &r.account;
    assert!(a.trades >= 20, "the genome trades: {} events", a.trades);
    assert_eq!(a.trades, a.events.len());

    // Opens and closes alternate, on the same side, inside the period.
    let mut open: Option<Side> = None;
    for e in &a.events {
        assert!(e.time >= cfg.from && e.time < cfg.to, "{e:?}");
        match e.kind {
            EventKind::Open(s) => assert_eq!(open.replace(s), None, "{e:?}"),
            EventKind::Close(s, _) => assert_eq!(open.take(), Some(s), "{e:?}"),
        }
    }
    let stops = a
        .events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Close(_, CloseReason::Stop)))
        .count();
    assert_eq!(stops as u32, a.stops);

    // Recompute the equity from the events alone (2x, fee 0.05 %).
    let (lev, fee) = (dec!(2), dec!(0.0005));
    let mut equity = dec!(1000);
    let mut pos: Option<(Side, Decimal, Decimal, Decimal)> = None; // side, entry, qty, margin
    for e in &a.events {
        match e.kind {
            EventKind::Open(s) => {
                let margin = equity / (Decimal::ONE + lev * fee);
                pos = Some((s, e.price, margin * lev / e.price, margin));
                assert_eq!(e.equity, margin);
            }
            EventKind::Close(_, _) => {
                let (s, entry, qty, margin) = pos.take().unwrap();
                let pnl = match s {
                    Side::Long => qty * (e.price - entry),
                    Side::Short => qty * (entry - e.price),
                };
                equity = (margin + pnl - qty * e.price * fee).max(Decimal::ZERO);
                assert_eq!(e.equity, equity, "{e:?}");
            }
        }
    }
    if pos.is_none() {
        assert_eq!(a.final_equity, equity);
    }
    assert_eq!(
        r.gain_pct(),
        (a.final_equity - dec!(1000)) / dec!(1000) * dec!(100)
    );
    println!(
        "{}\n{} events, gain {}%",
        r.params,
        a.trades,
        r.gain_pct().round_dp(2)
    );
}

#[test]
fn deterministic() {
    let candles = load();
    let cfg = config(dec!(3), Some(dec!(2)), dec!(0.05));
    let a = simulate(&trading_genome(), &candles, &cfg).unwrap();
    let b = simulate(&trading_genome(), &candles, &cfg).unwrap();
    assert_eq!(a, b);
}

#[test]
fn zero_weights_never_trade() {
    let candles = load();
    let mut g = vec![0.5; GENOME_LEN_V1];
    for w in g.iter_mut().take(14) {
        *w = 0.0;
    }
    let r = simulate(&g, &candles, &config(dec!(2), None, dec!(0.05))).unwrap();
    assert_eq!(r.account.trades, 0);
    assert_eq!(r.gain_pct(), dec!(0));
}

#[test]
fn errors_on_short_history_and_bad_genome() {
    let candles = load();
    let g = vec![1.0; GENOME_LEN_V1]; // trend EMA 300: 301 candles needed
    assert_eq!(history_needed(&AgentParams::decode(&g).unwrap()), 301);
    let mut cfg = config(dec!(2), None, dec!(0));
    cfg.from = Utc.with_ymd_and_hms(2026, 9, 25, 0, 0, 0).unwrap(); // 96 candles before
    assert!(matches!(
        simulate(&g, &candles, &cfg),
        Err(SimError::History {
            needed: 301,
            got: 96
        })
    ));
    assert!(matches!(
        simulate(&[0.5; 3], &candles, &config(dec!(2), None, dec!(0))),
        Err(SimError::Genome(_))
    ));
    let mut cfg = config(dec!(2), None, dec!(0));
    cfg.account.leverage = dec!(0);
    assert!(matches!(
        simulate(&trading_genome(), &candles, &cfg),
        Err(SimError::Invalid(_))
    ));
}

#[test]
fn a_news_item_opens_on_the_candle_it_was_published_in() {
    use agent::Weights;
    use agent::news::{NewsParams, NewsScore};
    use agent::simulate::simulate_params_with_news;

    let candles = load();
    // An agent that only listens to the news (every other weight at 0).
    let mut p = AgentParams::decode(&[0.0; GENOME_LEN_V1]).unwrap();
    p.news = Weights {
        open: dec!(5),
        exit: dec!(5),
    };
    p.decision.open_threshold = dec!(1);
    p.news_rule = NewsParams {
        min_relevance: dec!(0.5),
        window: 1,
        threshold: dec!(0.5),
    };
    let published = Utc.with_ymd_and_hms(2026, 10, 5, 10, 7, 0).unwrap();
    let bullish = NewsScore {
        time: published,
        market_moving: dec!(0.9),
        about_solana: dec!(0.2),
        p_bullish: dec!(0.8),
        p_bearish: dec!(0.1),
        magnitude: dec!(1.5),
    };
    let cfg = config(dec!(2), None, dec!(0));
    let r = simulate_params_with_news(&p, &candles, &[bullish], &cfg).unwrap();
    let first = r.account.events.first().expect("the news opens a position");
    assert_eq!(first.kind, EventKind::Open(Side::Long));
    // The 10:00 candle (10:00 - 10:15) holds the news: decided at its close.
    assert_eq!(
        first.time,
        Utc.with_ymd_and_hms(2026, 10, 5, 10, 0, 0).unwrap()
    );

    // An irrelevant news item (relevance 0.2 < 0.5) or no news: no trade.
    let irrelevant = NewsScore {
        market_moving: dec!(0.2),
        ..bullish
    };
    let r = simulate_params_with_news(&p, &candles, &[irrelevant], &cfg).unwrap();
    assert_eq!(r.account.trades, 0);
    let r = simulate_params_with_news(&p, &candles, &[], &cfg).unwrap();
    assert_eq!(r.account.trades, 0);
}

#[test]
fn the_neural_decision_trades_one_candle_after_the_votes() {
    use agent::neural::{INPUTS, Mlp, WEIGHT_RANGE};
    use agent::simulate::{simulate_neural, simulate_params};

    let candles = load();
    let cfg = config(dec!(2), None, dec!(0));
    let p = AgentParams::decode(&trading_genome()).unwrap();
    // Weighted decision with only the 15m divergence: its opens.
    let mut only_div = p;
    only_div.ema.open = dec!(0);
    only_div.trend.open = dec!(0);
    only_div.patterns.open = dec!(0);
    only_div.spike.open = dec!(0);
    only_div.obv_cross.open = dec!(0);
    only_div.obv_div.open = dec!(0);
    only_div.news.open = dec!(0);
    only_div.div15.open = dec!(10);
    only_div.decision.open_threshold = dec!(1);

    // A network following the divergence's open ballot (input 0).
    let hidden = 2;
    let w = |x: f64| (x / WEIGHT_RANGE + 1.0) / 2.0;
    let mut g = vec![0.5; Mlp::genome_len(hidden)];
    g[0] = w(3.0);
    let (base, m) = (hidden * (INPUTS + 1), hidden + 1);
    g[base + m - 1] = w(0.1); // hold bias
    g[base + m] = w(3.0); // long
    g[base + 2 * m] = w(-3.0); // short
    let net = Mlp::from_genome(hidden, &g).unwrap();
    let r = simulate_neural(&p, &net, &candles, &[], &cfg).unwrap();
    assert!(r.account.trades > 0, "it trades on the divergence");
    // Its first open is one candle after the weighted decision's first open
    // (same rules, the network reads the ballots of the previous candle).
    let weighted = simulate_params(&only_div, &candles, &cfg).unwrap();
    let first = |r: &agent::simulate::SimResult| {
        r.account
            .events
            .iter()
            .find(|e| matches!(e.kind, EventKind::Open(_)))
            .map(|e| (e.time, e.kind))
    };
    let (tw, kw) = first(&weighted).unwrap();
    let (tn, kn) = first(&r).unwrap();
    assert_eq!(kn, kw);
    assert_eq!(tn - tw, chrono::TimeDelta::minutes(15));

    // All weights 0: the outputs tie, hold wins, no trade.
    let zero = Mlp::from_genome(hidden, &vec![0.5; Mlp::genome_len(hidden)]).unwrap();
    assert_eq!(
        simulate_neural(&p, &zero, &candles, &[], &cfg)
            .unwrap()
            .account
            .trades,
        0
    );
}

#[test]
fn the_supertrend_rule_alone_trades_on_its_changes_of_trend() {
    let candles = load();
    let cfg = config(dec!(1), None, dec!(0));
    // Only the Supertrend (1h, ATR 10 x 2), weight 1 >= thresholds 0.25:
    // it opens on each change of trend and exits the other side.
    let mut g = vec![0.0; GENOME_LEN];
    g[34] = 0.2; // open weight 1
    g[35] = 0.2; // exit weight 1
    g[36] = 1.0 / 3.0; // 1h
    g[37] = 5.0 / 45.0; // ATR 10
    g[38] = 0.2; // multiplier 2
    let p = AgentParams::decode(&g).unwrap();
    assert_eq!(
        (p.supertrend_rule.period, p.supertrend_rule.multiplier),
        (10, dec!(2))
    );
    let r = simulate(&g, &candles, &cfg).unwrap();
    let a = &r.account;
    assert!(a.trades >= 4, "the Supertrend trades: {} events", a.trades);
    // Each open is on a 15m candle closing an hour (the 1h candle completes).
    for e in &a.events {
        if let EventKind::Open(_) = e.kind {
            assert_eq!(e.time.timestamp() % 3600, 45 * 60, "{e:?}");
        }
    }
    // Off (weights 0): no trade.
    g[34] = 0.0;
    g[35] = 0.0;
    assert_eq!(simulate(&g, &candles, &cfg).unwrap().account.trades, 0);
}
