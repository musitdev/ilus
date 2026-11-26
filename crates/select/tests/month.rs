//! select::month on real candles (the agent crate's test data, no network).

use agent::account::AccountParams;
use agent::candles::from_csv;
use agent::simulate::SimConfig;
use chrono::{TimeZone, Utc};
use rust_decimal_macros::dec;
use select::EvolveConfig;
use select::month::{evolve_month_top, random_scores};
use select::score::Activity;

const DATA: &str = include_str!("../../agent/tests/data/solusdt_15m_2026-09-24_2026-11-24.csv");

#[test]
fn top_agents_are_sorted_with_different_trades_and_random_scores_sorted() {
    let candles = from_csv(DATA).unwrap();
    let account = AccountParams {
        capital: dec!(1000),
        leverage: dec!(2),
        stop_pct: None,
        fee_pct: dec!(0.05),
    };
    let (from, to) = (
        Utc.with_ymd_and_hms(2026, 10, 1, 0, 0, 0).unwrap(),
        Utc.with_ymd_and_hms(2026, 10, 15, 0, 0, 0).unwrap(),
    );
    let cfg = SimConfig { from, to, account };
    let ecfg = EvolveConfig {
        population: 8,
        generations: 3,
        elite: 2,
        patience: 0,
        ..EvolveConfig::default()
    };
    let act = Activity::default();
    let agents = evolve_month_top(&candles, &[], &cfg, &ecfg, &act, &[], 5).unwrap();
    assert!(!agents.is_empty() && agents.len() <= 5);
    assert!(
        agents.windows(2).all(|w| w[0].score >= w[1].score),
        "best first"
    );
    for (i, a) in agents.iter().enumerate() {
        for b in &agents[i + 1..] {
            assert_ne!(
                a.result.account.events, b.result.account.events,
                "different trades"
            );
        }
    }
    let r = random_scores(&candles, from, to, account, &act, 20, 7).unwrap();
    assert_eq!(r.len(), 20);
    assert!(r.windows(2).all(|w| w[0] >= w[1]), "best first");
    assert_eq!(
        r,
        random_scores(&candles, from, to, account, &act, 20, 7).unwrap()
    );
}
