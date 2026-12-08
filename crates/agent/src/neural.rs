//! Neural decision (spec F17): a small network replaces the weighted sum of
//! the [`Decision`](crate::decision::Decision) condition.
//!
//! - [`Mlp`]: inputs → `hidden` (tanh) → 4 outputs (hold, open long, open
//!   short, close); its weights are a genome of genes in [0, 1] mapped to
//!   [−`WEIGHT_RANGE`, `WEIGHT_RANGE`] (evolved by the selection).
//! - [`NeuralDecision`]: receives the same vote modifiers as `Decision`
//!   (and `Closed` from the account). At each candle it reads the state of
//!   the rules' ballots **as of the previous candle** (the votes of a candle
//!   arrive during its tick, after the decision node has seen it) and the
//!   trade in progress, and the network chooses the action, taken at the
//!   close of the candle. An action that does not fit the position (open
//!   while in a trade, close while flat) is a hold.
//!
//! Inputs ([`INPUTS`]): for each rule of [`RULES`], its open ballot (+1
//! long, −1 short, 0), `ln(1 + candles since it)`, its last exit ballot
//! (+1 exit long, −1 exit short, 0) and `ln(1 + candles since it)`; then the
//! position (flat, long, short), the unrealised P&L × 10 and
//! `ln(1 + candles in the trade)`.

use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Utc};

use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use trading::candle::Candle;
use trading::condition::Condition;
use trading::error::{ModifierError, ParameterError};
use trading::source::Item;
use trading::trigger::{Detection, TriggerEventType};

use crate::decision::{DecisionEvent, DecisionKind};
use crate::{Ballot, DecisionModifier, Side};

/// The rules read by the network, in input order (the names of the votes).
pub const RULES: [&str; 8] = [
    "div-15m",
    "ema",
    "trend",
    "patterns",
    "spike",
    "obv-cross",
    "obv-div",
    "news",
];

/// Number of inputs: 4 per rule, 5 for the trade in progress.
pub const INPUTS: usize = RULES.len() * 4 + 5;

/// Number of outputs: hold, open long, open short, close.
pub const OUTPUTS: usize = 4;

/// A gene g in [0, 1] is the weight `(2g − 1) × WEIGHT_RANGE`.
pub const WEIGHT_RANGE: f64 = 3.0;

/// A small network: inputs → hidden (tanh) → outputs.
#[derive(Debug, Clone, PartialEq)]
pub struct Mlp {
    hidden: usize,
    /// Hidden layer: `hidden × (INPUTS + 1)` (bias last).
    w1: Vec<f64>,
    /// Output layer: `OUTPUTS × (hidden + 1)` (bias last).
    w2: Vec<f64>,
}

impl Mlp {
    /// Genes of a network with `hidden` units.
    pub fn genome_len(hidden: usize) -> usize {
        hidden * (INPUTS + 1) + OUTPUTS * (hidden + 1)
    }

    /// The network of `genome` (genes in [0, 1], clamped; NaN is an error).
    pub fn from_genome(hidden: usize, genome: &[f64]) -> Result<Self, ParameterError> {
        if hidden == 0 || genome.len() != Self::genome_len(hidden) {
            return Err(ParameterError::Invalid(format!(
                "mlp: {} genes for {hidden} hidden units, {} expected",
                genome.len(),
                Self::genome_len(hidden)
            )));
        }
        if genome.iter().any(|g| g.is_nan()) {
            return Err(ParameterError::Invalid("mlp: NaN gene".into()));
        }
        let w: Vec<f64> = genome
            .iter()
            .map(|g| (2.0 * g.clamp(0.0, 1.0) - 1.0) * WEIGHT_RANGE)
            .collect();
        let split = hidden * (INPUTS + 1);
        Ok(Self {
            hidden,
            w1: w[..split].to_vec(),
            w2: w[split..].to_vec(),
        })
    }

    /// Output values for `x` (`INPUTS` values).
    pub fn forward(&self, x: &[f64]) -> [f64; OUTPUTS] {
        let n = INPUTS + 1;
        let h: Vec<f64> = (0..self.hidden)
            .map(|j| {
                let row = &self.w1[j * n..(j + 1) * n];
                let s: f64 =
                    row[..INPUTS].iter().zip(x).map(|(w, v)| w * v).sum::<f64>() + row[INPUTS];
                s.tanh()
            })
            .collect();
        let m = self.hidden + 1;
        let mut out = [0.0; OUTPUTS];
        for (k, o) in out.iter_mut().enumerate() {
            let row = &self.w2[k * m..(k + 1) * m];
            *o = row[..self.hidden]
                .iter()
                .zip(&h)
                .map(|(w, v)| w * v)
                .sum::<f64>()
                + row[self.hidden];
        }
        out
    }
}

/// The latest ballots of one rule.
#[derive(Debug, Clone, Copy, Default)]
struct RuleState {
    open: f64,
    open_at: Option<usize>,
    exit: f64,
    exit_at: Option<usize>,
}

/// The neural decision condition (input: the trading candles).
pub struct NeuralDecision<I = Candle> {
    net: Mlp,
    rules: [RuleState; RULES.len()],
    /// Index of the current candle.
    candle: usize,
    position: Option<Side>,
    entry: f64,
    entry_at: usize,
    /// When set, the inputs of every candle are recorded (time, inputs).
    recorder: Option<Recorded>,
    input: PhantomData<fn(I)>,
}

/// The inputs of the neural decision at each candle: (open time, inputs).
pub type RuleStates = Vec<(DateTime<Utc>, Vec<f64>)>;

/// The rule states recorded by [`NeuralDecision::recording`].
pub type Recorded = Arc<Mutex<RuleStates>>;

impl<I> NeuralDecision<I> {
    /// The decision taken by `net`.
    pub fn new(net: Mlp) -> Self {
        Self {
            net,
            rules: [RuleState::default(); RULES.len()],
            candle: 0,
            position: None,
            entry: 0.0,
            entry_at: 0,
            recorder: None,
            input: PhantomData,
        }
    }

    /// A decision that never trades (all its weights at 0: it holds) and
    /// records, at each candle, its inputs: the state of the rules' ballots
    /// (as of the previous candle) and a flat position (spec F19).
    pub fn recording(hidden: usize, out: Recorded) -> Result<Self, ParameterError> {
        let net = Mlp::from_genome(hidden, &vec![0.5; Mlp::genome_len(hidden)])?;
        Ok(Self {
            recorder: Some(out),
            ..Self::new(net)
        })
    }

    /// The inputs of the network at the current candle (close `close`).
    pub fn inputs(&self, close: f64) -> Vec<f64> {
        let age = |at: Option<usize>| at.map_or(0.0, |t| ((self.candle - t) as f64).ln_1p());
        let mut x = Vec::with_capacity(INPUTS);
        for r in &self.rules {
            x.extend([r.open, age(r.open_at), r.exit, age(r.exit_at)]);
        }
        let pnl = match self.position {
            Some(Side::Long) if self.entry > 0.0 => close / self.entry - 1.0,
            Some(Side::Short) if self.entry > 0.0 => 1.0 - close / self.entry,
            _ => 0.0,
        };
        x.extend([
            f64::from(u8::from(self.position.is_none())),
            f64::from(u8::from(self.position == Some(Side::Long))),
            f64::from(u8::from(self.position == Some(Side::Short))),
            pnl * 10.0,
            if self.position.is_some() {
                ((self.candle - self.entry_at) as f64).ln_1p()
            } else {
                0.0
            },
        ]);
        x
    }
}

impl Condition for NeuralDecision<Candle> {
    type Input = Candle;
    type Value = DecisionEvent;
    type Modifier = DecisionModifier;

    fn warm_up(&self) -> usize {
        0
    }

    fn on_data(&mut self, item: Item<'_, Candle>) -> Option<Detection<DecisionEvent>> {
        self.candle += 1;
        let close = item.data.close.to_f64().unwrap_or(0.0);
        let x = self.inputs(close);
        if let Some(r) = &self.recorder
            && let Ok(mut v) = r.lock()
        {
            v.push((item.data.open_time, x.clone()));
        }
        let out = self.net.forward(&x);
        // The largest output; on a tie the first one (hold first).
        let best = (1..OUTPUTS).fold(0, |b, k| if out[k] > out[b] { k } else { b });
        let kind = match (best, self.position) {
            (1, None) => DecisionKind::Open(Side::Long),
            (2, None) => DecisionKind::Open(Side::Short),
            (3, Some(s)) => DecisionKind::Exit(s),
            _ => DecisionKind::Tick,
        };
        match kind {
            DecisionKind::Open(s) => {
                self.position = Some(s);
                self.entry = close;
                self.entry_at = self.candle;
            }
            DecisionKind::Exit(_) => self.position = None,
            DecisionKind::Tick => {}
        }
        Some(Detection {
            event_type: TriggerEventType::Other(match kind {
                DecisionKind::Tick => "tick",
                DecisionKind::Open(_) => "open",
                DecisionKind::Exit(_) => "exit",
            }),
            value: DecisionEvent {
                kind,
                long: Decimal::ZERO,
                short: Decimal::ZERO,
                exit: Decimal::ZERO,
            },
        })
    }

    fn on_modifier(
        &mut self,
        modifier: DecisionModifier,
    ) -> Result<Option<Detection<DecisionEvent>>, ModifierError> {
        match modifier {
            DecisionModifier::Vote(v) => {
                if let Some(i) = RULES.iter().position(|r| *r == v.rule) {
                    let r = &mut self.rules[i];
                    match v.ballot {
                        Ballot::Open(s) => {
                            r.open = if s == Side::Long { 1.0 } else { -1.0 };
                            r.open_at = Some(self.candle);
                        }
                        Ballot::Revoke => {
                            r.open = 0.0;
                            r.open_at = None;
                        }
                        Ballot::Exit(s) => {
                            r.exit = if s == Side::Long { 1.0 } else { -1.0 };
                            r.exit_at = Some(self.candle);
                        }
                    }
                }
            }
            DecisionModifier::Closed => self.position = None,
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vote;
    use chrono::{DateTime, TimeDelta, Utc};
    use rust_decimal_macros::dec;
    use trading::source::Mode;

    fn candle(i: i64, close: Decimal) -> Candle {
        Candle {
            open_time: DateTime::<Utc>::UNIX_EPOCH + TimeDelta::minutes(15 * i),
            open: close,
            high: close,
            low: close,
            close,
            volume: dec!(1),
        }
    }

    /// A network whose output k is `w · inputs`, w chosen per output
    /// (hidden layer = identity-like through small tanh weights is not
    /// needed: one hidden unit copies one input).
    fn net_following(input: usize, hidden: usize) -> Mlp {
        // Hidden unit 0 = tanh(input); outputs: hold = 0.1, long = +h,
        // short = −h, close = 0.
        let mut g = vec![0.5; Mlp::genome_len(hidden)]; // all weights 0
        let w = |x: f64| (x / WEIGHT_RANGE + 1.0) / 2.0;
        g[input] = w(3.0);
        let base = hidden * (INPUTS + 1);
        let m = hidden + 1;
        g[base + m - 1] = w(0.1); // hold bias
        g[base + m] = w(3.0); // long <- h0
        g[base + 2 * m] = w(-3.0); // short <- h0
        Mlp::from_genome(hidden, &g).unwrap()
    }

    #[test]
    fn genome_size_mapping_and_forward() {
        assert_eq!(Mlp::genome_len(16), 16 * (INPUTS + 1) + 4 * 17);
        let zero = Mlp::from_genome(2, &vec![0.5; Mlp::genome_len(2)]).unwrap();
        assert_eq!(zero.forward(&vec![1.0; INPUTS]), [0.0; 4]);
        let one = Mlp::from_genome(1, &vec![1.0; Mlp::genome_len(1)]).unwrap();
        // h = tanh(3 × INPUTS + 3) ≈ 1; each output = 3 × 1 + 3 = 6.
        let out = one.forward(&vec![1.0; INPUTS]);
        assert!(out.iter().all(|o| (o - 6.0).abs() < 1e-6));
        assert!(Mlp::from_genome(2, &[0.5; 3]).is_err());
        assert!(Mlp::from_genome(1, &vec![f64::NAN; Mlp::genome_len(1)]).is_err());
    }

    #[test]
    fn the_network_acts_on_the_ballots_of_the_previous_candle() {
        // Follows the open ballot of the divergence (input 0).
        let mut d = NeuralDecision::<Candle>::new(net_following(0, 2));
        let step = |d: &mut NeuralDecision<Candle>, i: i64| {
            d.on_data(Item {
                data: &candle(i, dec!(100)),
                mode: Mode::Replay,
            })
            .unwrap()
            .value
            .kind
        };
        assert_eq!(step(&mut d, 0), DecisionKind::Tick, "no ballot: hold");
        d.on_modifier(DecisionModifier::Vote(Vote {
            rule: "div-15m".into(),
            ballot: Ballot::Open(Side::Long),
            weight: dec!(1),
        }))
        .unwrap();
        assert_eq!(step(&mut d, 1), DecisionKind::Open(Side::Long));
        assert_eq!(step(&mut d, 2), DecisionKind::Tick, "already long: hold");
        d.on_modifier(DecisionModifier::Closed).unwrap();
        assert_eq!(
            step(&mut d, 3),
            DecisionKind::Open(Side::Long),
            "flat again"
        );
        // Inputs: the ballot, its age, the position.
        let x = d.inputs(100.0);
        assert_eq!(x.len(), INPUTS);
        assert_eq!((x[0], x[INPUTS - 4]), (1.0, 1.0)); // ballot long, position long
        // Unknown rule names are ignored.
        d.on_modifier(DecisionModifier::Vote(Vote {
            rule: "other".into(),
            ballot: Ballot::Open(Side::Short),
            weight: dec!(1),
        }))
        .unwrap();
        assert_eq!(d.inputs(100.0)[0], 1.0);
    }
}
