//! Simulation of the test agent (spec F10): the fitness of a genome.
//!
//! ```text
//! candles 15m (memory) ─┬─> Decision ──> SimAccount (sends Closed on stop / liquidation)
//!                       ├─> Rsi ─> DivergenceVoter 15m ─> SendVotes
//!                       ├─> Combine(Ema fast, Ema slow) ─> EmaCrossVoter ─> SendVotes
//!                       ├─> Trend(EMA n) ─> TrendVoter ─> SendVotes
//!                       ├─> PatternVoter (13 patterns) ─> SendVotes
//!                       ├─> VolumeMean(N) ─> VolumeSpikeVoter(k) ─> SendVotes
//!                       ├─> ObvEma(n) ─> EmaCrossVoter (OBV x its EMA) ─> SendVotes
//!                       ├─> Obv ─> DivergenceVoter (price / OBV, any level) ─> SendVotes
//!                       └─> NewsFeed (scored news) ─> NewsVoter ─> SendVotes
//! ```
//!
//! The candles are given by the caller (loaded once, e.g. from Binance or a
//! file): no network. Those before `from` warm the indicators up
//! (bootstrap); the account trades from `from` to `to` (excluded). Each call
//! runs its own executor, so several simulations can run in parallel
//! threads (not from inside an async task).

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use rust_decimal::Decimal;

use crate::account::{Account, AccountParams, AccountSummary};
use crate::decision::{Decision, DecisionEvent, DecisionKind};
use crate::genome::{AgentParams, DivergenceGenes, GenomeError};
use crate::neural::{Mlp, NeuralDecision};
use crate::news::{NewsFeed, NewsScore, NewsVoter};
use crate::voters::{
    DivergenceVoter, EmaCrossVoter, PatternVoter, SupertrendVoter, TrendVoter, VolumeSpikeVoter,
};
use crate::{DecisionModifier, SendVotes, Weights};
use trading::action::{Action, ActionContext};
use trading::candle::Candle;
use trading::condition::Condition;
use trading::condition::divergence::DivergenceParams;
use trading::condition::patterns::{PatternCondition, ThresholdSet};
use trading::condition::volume::VolumeSpike;
use trading::error::ActionError;
use trading::executor::{Clock, Executor};
use trading::graph::Graph;
use trading::modifier::ModifierHandle;
use trading::source::Timeframe;
use trading::source::mock::MockSource;
use trading::transformer::combine::Combine;
use trading::transformer::ema::Ema;
use trading::transformer::rsi::Rsi;
use trading::transformer::supertrend::{AtrKind, Supertrend, SupertrendOn};
use trading::transformer::trend::Trend;
use trading::transformer::volume::{Obv, ObvEma, VolumeMean};
use trading::trigger::TriggerEvent;

/// Candles of history kept before the simulated period beyond 4 × the
/// minimum warm-up (the EMAs converge).
const WARM_MARGIN: usize = 2000;

/// RSI period of the divergences (fixed).
const RSI_PERIOD: usize = 14;
/// Pivot candles before / after (fixed).
const PIVOT_SIDE: usize = 3;

/// Simulation settings (not genes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimConfig {
    /// First candle traded (the candles before it warm up the indicators).
    pub from: DateTime<Utc>,
    /// End of the simulation (excluded).
    pub to: DateTime<Utc>,
    /// The account (its `stop_pct` is replaced by the genome's).
    pub account: AccountParams,
}

/// Result of a simulation: the fitness and the details.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimResult {
    /// Parameters decoded from the genome.
    pub params: AgentParams,
    /// The account at the end (gain in %, trades, events, ...).
    pub account: AccountSummary,
}

impl SimResult {
    /// The fitness: the gain in % of the capital.
    pub fn gain_pct(&self) -> Decimal {
        self.account.gain_pct
    }
}

/// Why a simulation cannot run.
#[derive(Debug)]
pub enum SimError {
    /// The genome cannot be decoded.
    Genome(GenomeError),
    /// Invalid settings or parameters.
    Invalid(String),
    /// Not enough candles before `from` to warm the indicators up.
    History {
        /// Candles needed before `from`.
        needed: usize,
        /// Candles given before `from`.
        got: usize,
    },
    /// The executor failed.
    Executor(String),
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Genome(e) => write!(f, "{e}"),
            Self::Invalid(e) => write!(f, "simulation: {e}"),
            Self::History { needed, got } => write!(
                f,
                "simulation: {needed} candles needed before `from`, {got} given"
            ),
            Self::Executor(e) => write!(f, "simulation: executor: {e}"),
        }
    }
}

impl std::error::Error for SimError {}

impl From<GenomeError> for SimError {
    fn from(e: GenomeError) -> Self {
        Self::Genome(e)
    }
}

fn invalid(e: impl fmt::Display) -> SimError {
    SimError::Invalid(e.to_string())
}

/// Candles needed before `from` so that every rule is warm when trading
/// starts.
pub fn history_needed(p: &AgentParams) -> usize {
    let pivots = PIVOT_SIDE + 1 + PIVOT_SIDE;
    let patterns = ThresholdSet::default();
    [
        RSI_PERIOD + 1 + pivots,
        1 + pivots, // OBV divergence
        p.spike_period + 2,
        p.obv_ema + 1,
        p.ema_slow + 1,
        p.trend_period + 1,
        patterns.avg_len.max(patterns.trend_len) + 3,
    ]
    .into_iter()
    .max()
    .unwrap_or(0)
}

/// Candles wanted before `from`: [`history_needed`], and those of the
/// Supertrend of a long timeframe (up to 54 days at 1 d, ATR 50). The
/// latter are not required: with less history the Supertrend starts voting
/// later.
pub fn history_wanted(p: &AgentParams) -> usize {
    history_needed(p).max(supertrend_warm_up(p))
}

/// 15m candles before the Supertrend gives its first value (0 when off).
fn supertrend_warm_up(p: &AgentParams) -> usize {
    if p.supertrend.open.is_zero() && p.supertrend.exit.is_zero() {
        return 0;
    }
    let ratio = p.supertrend_rule.timeframe.duration().num_minutes() / 15;
    // The ATR, the first band, a flip; plus an aligned period.
    (p.supertrend_rule.period + 3) * usize::try_from(ratio.max(1)).unwrap_or(1) + 96
}

/// Simulate the agent of `genome` on 15m `candles` (sorted, no gap),
/// without news.
pub fn simulate(
    genome: &[f64],
    candles: &[Candle],
    cfg: &SimConfig,
) -> Result<SimResult, SimError> {
    simulate_with_news(genome, candles, &[], cfg)
}

/// Simulate the agent of `genome` on 15m `candles` with the scored `news`
/// (sorted by time; those of the period are used).
pub fn simulate_with_news(
    genome: &[f64],
    candles: &[Candle],
    news: &[NewsScore],
    cfg: &SimConfig,
) -> Result<SimResult, SimError> {
    let params = AgentParams::decode(genome)?;
    simulate_params_with_news(&params, candles, news, cfg)
}

/// Simulate the agent of `params` on 15m `candles` (sorted, no gap),
/// without news.
pub fn simulate_params(
    params: &AgentParams,
    candles: &[Candle],
    cfg: &SimConfig,
) -> Result<SimResult, SimError> {
    simulate_params_with_news(params, candles, &[], cfg)
}

/// Simulate the agent of `params` on 15m `candles` with the scored `news`.
pub fn simulate_params_with_news(
    params: &AgentParams,
    candles: &[Candle],
    news: &[NewsScore],
    cfg: &SimConfig,
) -> Result<SimResult, SimError> {
    let decision = Decision::<Candle>::new(params.decision).map_err(invalid)?;
    run_agent(params, candles, news, cfg, decision)
}

/// Simulate the rules of `params` with the neural decision `net` instead of
/// the weighted sum (spec F17): the weights and thresholds of `params` are
/// not used.
pub fn simulate_neural(
    params: &AgentParams,
    net: &Mlp,
    candles: &[Candle],
    news: &[NewsScore],
    cfg: &SimConfig,
) -> Result<SimResult, SimError> {
    run_agent(params, candles, news, cfg, NeuralDecision::new(net.clone()))
}

/// The state of the rules of `params` at each candle of `[cfg.from, cfg.to)`
/// (spec F19): the inputs of the neural decision (per rule: open ballot,
/// its age, exit ballot, its age, as of the previous candle; then a flat
/// position), from a decision that never trades.
pub fn rule_states(
    params: &AgentParams,
    candles: &[Candle],
    news: &[NewsScore],
    cfg: &SimConfig,
) -> Result<crate::neural::RuleStates, SimError> {
    let out: crate::neural::Recorded = Arc::default();
    let decision = NeuralDecision::recording(1, out.clone()).map_err(invalid)?;
    run_agent(params, candles, news, cfg, decision)?;
    let v = out
        .lock()
        .map_err(|_| SimError::Executor("recorder lock poisoned".into()))?
        .clone();
    Ok(v.into_iter()
        .filter(|(t, _)| *t >= cfg.from && *t < cfg.to)
        .collect())
}

/// Simulate the rules of `params` with the decision condition `decision`.
fn run_agent<D>(
    params: &AgentParams,
    candles: &[Candle],
    news: &[NewsScore],
    cfg: &SimConfig,
    decision: D,
) -> Result<SimResult, SimError>
where
    D: Condition<Input = Candle, Value = DecisionEvent, Modifier = DecisionModifier>,
{
    if cfg.from >= cfg.to {
        return Err(invalid("from must be before to"));
    }
    // The stop-loss is a gene: it replaces the one of the settings.
    let account = Account::new(AccountParams {
        stop_pct: Some(params.stop_pct),
        ..cfg.account
    })
    .map_err(invalid)?;
    let start = candles.partition_point(|c| c.open_time < cfg.from);
    let end = candles.partition_point(|c| c.open_time < cfg.to);
    let needed = history_needed(params);
    if start < needed {
        return Err(SimError::History { needed, got: start });
    }
    // Only the history the indicators need (with a margin for them to
    // converge), not the whole series: a simulation of one month does not
    // copy years of candles.
    let warm = (needed * 4 + WARM_MARGIN)
        .max(supertrend_warm_up(params))
        .min(start);
    let before = warm;
    let items: Vec<Candle> = candles[start - warm..end].to_vec();
    // The news of the simulated candles (bootstrap included).
    let first = items.first().map(|c| c.open_time);

    let shared = Arc::new(Mutex::new(account));
    let mut g = Graph::new();
    let src = g.source(MockSource::replay("agent", Timeframe::M15, items).with_bootstrap(before));
    let period: Arc<[NewsScore]> = news
        .iter()
        .filter(|n| first.is_some_and(|f| n.time >= f) && n.time < cfg.to)
        .copied()
        .collect();
    build(&mut g, &src, params, shared.clone(), period, decision)?;
    Executor::new(g)
        .with_clock(Clock::Simulated(DateTime::<Utc>::UNIX_EPOCH))
        .with_tick(Duration::ZERO)
        .run()
        .map_err(|e| SimError::Executor(e.to_string()))?;
    let summary = shared
        .lock()
        .map_err(|_| SimError::Executor("account lock poisoned".into()))?
        .summary();
    Ok(SimResult {
        params: *params,
        account: summary,
    })
}

/// The account action: trades the decisions; tells the decision when the
/// stop-loss or a liquidation closed the position.
struct SimAccount {
    account: Arc<Mutex<Account>>,
    decision: ModifierHandle<DecisionModifier>,
}

impl Action for SimAccount {
    type Value = DecisionEvent;
    type Input = Candle;

    fn run(
        &mut self,
        event: TriggerEvent<'_, DecisionEvent, Candle>,
        ctx: &mut ActionContext,
    ) -> Result<(), ActionError> {
        let mut account = self
            .account
            .lock()
            .map_err(|_| ActionError::Failed("account lock poisoned".into()))?;
        let c = event.data;
        match event.value.kind {
            DecisionKind::Tick => {
                if account.candle(c) {
                    ctx.send(&self.decision, DecisionModifier::Closed);
                }
            }
            DecisionKind::Open(side) => {
                if !account.open(side, c) {
                    // Not opened (no equity left): the decision is flat again.
                    ctx.send(&self.decision, DecisionModifier::Closed);
                }
            }
            DecisionKind::Exit(_) => account.exit(c),
        }
        Ok(())
    }
}

fn divergence(r: &DivergenceGenes, timeframe: Timeframe) -> Result<DivergenceVoter, SimError> {
    let params = DivergenceParams {
        left: PIVOT_SIDE,
        right: PIVOT_SIDE,
        min_gap: timeframe.duration() * 2,
        rsi_low: r.rsi_low,
        rsi_high: r.rsi_high,
        lookahead: r.lookahead,
    };
    DivergenceVoter::new(params, r.exit_rsi_high, r.exit_rsi_low).map_err(invalid)
}

/// OBV divergence: any level (the OBV has no 30 / 70), no exit.
fn obv_divergence(lookahead: usize) -> Result<DivergenceVoter, SimError> {
    let params = DivergenceParams {
        left: PIVOT_SIDE,
        right: PIVOT_SIDE,
        min_gap: Timeframe::M15.duration() * 2,
        lookahead,
        ..DivergenceParams::default()
    };
    DivergenceVoter::indicator(params).map_err(invalid)
}

fn send<I>(rule: &str, w: Weights, to: ModifierHandle<DecisionModifier>) -> SendVotes<I> {
    SendVotes::new(rule, w, to)
}

/// Wire the agent of `p` on `src` (the decision first: it sees each candle
/// before the votes of that candle).
fn build<D>(
    g: &mut Graph,
    src: &trading::graph::Output<Candle>,
    p: &AgentParams,
    account: Arc<Mutex<Account>>,
    news: Arc<[NewsScore]>,
    decision: D,
) -> Result<(), SimError>
where
    D: Condition<Input = Candle, Value = DecisionEvent, Modifier = DecisionModifier>,
{
    let decision = g.condition("decision", decision, src);
    let to = g.modifier_handle(&decision);
    g.action(
        SimAccount {
            account,
            decision: to,
        },
        &decision,
    );

    let rsi = g.transform(Rsi::new(RSI_PERIOD).map_err(invalid)?, src);
    let v = g.condition("div-15m", divergence(&p.div15_rule, Timeframe::M15)?, &rsi);
    g.action(send("div-15m", p.div15, to), &v);

    let emas = g.transform(
        Combine::new((
            Ema::new(p.ema_fast).map_err(invalid)?,
            Ema::new(p.ema_slow).map_err(invalid)?,
        )),
        src,
    );
    let v = g.condition("ema", EmaCrossVoter::default(), &emas);
    g.action(send("ema", p.ema, to), &v);

    let trend = g.transform(Trend::<Candle>::new(p.trend_period).map_err(invalid)?, src);
    let v = g.condition("trend", TrendVoter::default(), &trend);
    g.action(send("trend", p.trend, to), &v);

    let patterns =
        PatternVoter::new(PatternCondition::new(ThresholdSet::default()).map_err(invalid)?);
    let v = g.condition("patterns", patterns, src);
    g.action(send("patterns", p.patterns, to), &v);

    let mean = g.transform(VolumeMean::new(p.spike_period).map_err(invalid)?, src);
    let spike = VolumeSpikeVoter::new(VolumeSpike::new(p.spike_factor).map_err(invalid)?);
    let v = g.condition("spike", spike, &mean);
    g.action(send("spike", p.spike, to), &v);

    let obv_ema = g.transform(ObvEma::new(p.obv_ema).map_err(invalid)?, src);
    let v = g.condition("obv-cross", EmaCrossVoter::default(), &obv_ema);
    g.action(send("obv-cross", p.obv_cross, to), &v);

    let obv = g.transform(Obv::default(), src);
    let v = g.condition("obv-div", obv_divergence(p.obv_lookahead)?, &obv);
    g.action(send("obv-div", p.obv_div, to), &v);

    // The Supertrend (spec F23), when it has a weight.
    if !(p.supertrend.open.is_zero() && p.supertrend.exit.is_zero()) {
        let r = &p.supertrend_rule;
        let st = Supertrend::new(r.period, r.multiplier, AtrKind::Wilder).map_err(invalid)?;
        let st = g.transform(
            SupertrendOn::new(Timeframe::M15, r.timeframe, st).map_err(invalid)?,
            src,
        );
        let v = g.condition("supertrend", SupertrendVoter::default(), &st);
        g.action(send("supertrend", p.supertrend, to), &v);
    }

    let feed = g.transform(NewsFeed::new(news, Timeframe::M15.duration()), src);
    let v = g.condition("news", NewsVoter::new(p.news_rule).map_err(invalid)?, &feed);
    g.action(send("news", p.news, to), &v);
    Ok(())
}
