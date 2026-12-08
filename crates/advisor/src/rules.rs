//! Rule states as inputs of the advisor (spec F19).

use std::collections::BTreeMap;

use agent::account::AccountParams;
use agent::genome::AgentParams;
use agent::neural::RULES;
use agent::simulate::{SimConfig, rule_states};
use chrono::{DateTime, Utc};
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use trading::candle::Candle;

/// Inputs per candle time and their importance.
pub struct RuleInputs {
    /// Per candle: 4 values per rule (open ballot, its age, exit ballot, its
    /// age, as of the previous candle), then the agent's net open score and
    /// its exit-long / exit-short scores.
    pub inputs: BTreeMap<DateTime<Utc>, Vec<f64>>,
    /// Importance of each input: a rule's open (exit) weight over the mean
    /// weight; 1 for the three scores.
    pub scales: Vec<f64>,
}

/// The rule inputs of the agent `rules` on the candles of `[from, to)`.
pub fn rule_inputs(
    rules: &AgentParams,
    candles: &[Candle],
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> Result<RuleInputs, String> {
    let cfg = SimConfig {
        from,
        to,
        account: AccountParams {
            capital: Decimal::from(1000),
            leverage: Decimal::from(2),
            stop_pct: None,
            fee_pct: Decimal::new(5, 2),
        },
    };
    let states = rule_states(rules, candles, &[], &cfg).map_err(|e| e.to_string())?;
    let w = |x: Decimal| x.to_f64().unwrap_or(0.0);
    let weights = [
        rules.div15,
        rules.ema,
        rules.trend,
        rules.patterns,
        rules.spike,
        rules.obv_cross,
        rules.obv_div,
        rules.news,
    ];
    let (open_w, exit_w): (Vec<f64>, Vec<f64>) =
        weights.iter().map(|x| (w(x.open), w(x.exit))).unzip();
    let positive: Vec<f64> = open_w
        .iter()
        .chain(&exit_w)
        .copied()
        .filter(|x| *x > 0.0)
        .collect();
    let mean_w = positive.iter().sum::<f64>() / positive.len().max(1) as f64;
    let inputs = states
        .iter()
        .map(|(t, x)| {
            let mut v: Vec<f64> = x[..RULES.len() * 4].to_vec();
            let (mut net, mut ex_l, mut ex_s) = (0.0, 0.0, 0.0);
            for r in 0..RULES.len() {
                net += open_w[r] * x[4 * r];
                ex_l += exit_w[r] * f64::from(u8::from(x[4 * r + 2] > 0.0));
                ex_s += exit_w[r] * f64::from(u8::from(x[4 * r + 2] < 0.0));
            }
            v.extend([net, ex_l, ex_s]);
            (*t, v)
        })
        .collect();
    let mut scales = Vec::new();
    for r in 0..RULES.len() {
        let (o, e) = (open_w[r] / mean_w.max(1e-12), exit_w[r] / mean_w.max(1e-12));
        scales.extend([o, o, e, e]);
    }
    scales.extend([1.0, 1.0, 1.0]);
    Ok(RuleInputs { inputs, scales })
}

/// The rules of a `neuro` run file (`network.txt`, line `rules g1,g2,...`).
pub fn read_rules(text: &str) -> Result<AgentParams, String> {
    let genes: Vec<f64> = text
        .lines()
        .find_map(|l| l.strip_prefix("rules "))
        .ok_or("no `rules` line")?
        .split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect();
    AgentParams::decode(&genes).map_err(|e| e.to_string())
}
