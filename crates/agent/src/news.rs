//! News for the agent (spec F14): the Laya scores of past news, attached to
//! the candles, and the news rule.
//!
//! - [`read_scores`]: the CSV of `tools/news/score_news.py`.
//! - [`NewsFeed`]: transformer attaching to each candle the news published
//!   during it (`[open, open + timeframe)`): they are known at its close,
//!   when the agent decides (no look-ahead).
//! - [`NewsVoter`]: votes on the net sentiment of the relevant news of the
//!   last candles.

use std::collections::VecDeque;
use std::str::FromStr;
use std::sync::Arc;

use chrono::{DateTime, TimeDelta, Utc};
use rust_decimal::Decimal;
use trading::candle::Candle;
use trading::condition::Condition;
use trading::error::{ModifierError, ParameterError};
use trading::modifier::NoModifier;
use trading::source::Item;
use trading::transformer::{Derived, Transformer};
use trading::trigger::{Detection, TriggerEventType};

use crate::{Ballot, Ballots, Side};

/// The Laya scores of one news item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NewsScore {
    /// Publication time.
    pub time: DateTime<Utc>,
    /// Probability that it can move the whole crypto market.
    pub market_moving: Decimal,
    /// Probability that it concerns Solana.
    pub about_solana: Decimal,
    /// Probability that it is good news for the price.
    pub p_bullish: Decimal,
    /// Probability that it is bad news for the price.
    pub p_bearish: Decimal,
    /// Expected magnitude, 0 (negligible) to 2 (strong).
    pub magnitude: Decimal,
}

impl NewsScore {
    /// Relevance: the largest of `market_moving` and `about_solana`.
    pub fn relevance(&self) -> Decimal {
        self.market_moving.max(self.about_solana)
    }

    /// Sentiment: `p_bullish − p_bearish`, in [−1, 1].
    pub fn sentiment(&self) -> Decimal {
        self.p_bullish - self.p_bearish
    }
}

/// Split one CSV line into fields (RFC 4180: quoted fields, `""` escapes).
fn csv_fields(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            ('"', _) => quoted = !quoted,
            (',', false) => out.push(std::mem::take(&mut field)),
            _ => field.push(c),
        }
    }
    out.push(field);
    out
}

/// The scores of the CSV written by `score_news.py` (header line with the
/// column names; titles may be quoted), sorted by time.
pub fn read_scores(text: &str) -> Result<Vec<NewsScore>, String> {
    let mut lines = text.lines();
    let header = csv_fields(lines.next().ok_or("scores: empty file")?);
    let col = |name: &str| {
        header
            .iter()
            .position(|h| h == name)
            .ok_or(format!("scores: no column {name}"))
    };
    let (t, mm, sol, bull, bear, mag) = (
        col("time_ms")?,
        col("market_moving")?,
        col("about_solana")?,
        col("p_bullish")?,
        col("p_bearish")?,
        col("magnitude")?,
    );
    let mut out = Vec::new();
    for (i, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let f = csv_fields(line);
        let bad = |what: &str| format!("scores line {}: {what}", i + 2);
        let get = |k: usize| {
            f.get(k)
                .map(String::as_str)
                .ok_or_else(|| bad("missing field"))
        };
        let dec = |k: usize| -> Result<Decimal, String> {
            Decimal::from_str(get(k)?).map_err(|e| bad(&e.to_string()))
        };
        let ms: i64 = get(t)?.parse().map_err(|_| bad("bad time"))?;
        out.push(NewsScore {
            time: DateTime::from_timestamp_millis(ms).ok_or_else(|| bad("bad time"))?,
            market_moving: dec(mm)?,
            about_solana: dec(sol)?,
            p_bullish: dec(bull)?,
            p_bearish: dec(bear)?,
            magnitude: dec(mag)?,
        });
    }
    out.sort_by_key(|n| n.time);
    Ok(out)
}

/// Candle + the news published during it.
pub type NewsCandle = Derived<Candle, Arc<[NewsScore]>>;

/// Attaches to each candle the news published during it.
#[derive(Debug, Clone)]
pub struct NewsFeed {
    news: Arc<[NewsScore]>,
    duration: TimeDelta,
    next: usize,
}

impl NewsFeed {
    /// `news` sorted by time; candles of `duration` (e.g. 15 min).
    pub fn new(news: Arc<[NewsScore]>, duration: TimeDelta) -> Self {
        Self {
            news,
            duration,
            next: 0,
        }
    }
}

impl Transformer for NewsFeed {
    type Input = Candle;
    type Value = Arc<[NewsScore]>;
    type Modifier = NoModifier;

    fn name(&self) -> String {
        "news".into()
    }

    fn warm_up(&self) -> usize {
        0
    }

    fn on_data(&mut self, item: Item<'_, Candle>) -> Option<Arc<[NewsScore]>> {
        let (start, end) = (item.data.open_time, item.data.open_time + self.duration);
        // Skip the news before this candle (e.g. before the first one).
        while self.news.get(self.next).is_some_and(|n| n.time < start) {
            self.next += 1;
        }
        let first = self.next;
        while self.news.get(self.next).is_some_and(|n| n.time < end) {
            self.next += 1;
        }
        Some(self.news[first..self.next].into())
    }

    fn on_modifier(&mut self, m: NoModifier) -> Result<(), ModifierError> {
        match m {}
    }
}

/// Parameters of the news rule (genes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NewsParams {
    /// Minimum relevance of a news item to count (0..=1).
    pub min_relevance: Decimal,
    /// Candles over which the sentiment is summed (>= 1).
    pub window: usize,
    /// Net sentiment needed to vote (> 0).
    pub threshold: Decimal,
}

/// News rule.
/// - Open: the net sentiment (sum of `p_bullish − p_bearish` of the news
///   with relevance ≥ `min_relevance`, over the last `window` candles)
///   reaches `threshold` → long (exit short), `−threshold` → short (exit
///   long).
/// - Revoke: the net sentiment comes back within ±`threshold`.
///
/// It votes only when its state changes.
pub struct NewsVoter {
    p: NewsParams,
    last: VecDeque<Decimal>,
    state: Option<Side>,
}

impl NewsVoter {
    /// The rule with `p`.
    pub fn new(p: NewsParams) -> Result<Self, ParameterError> {
        if p.window == 0 || p.threshold <= Decimal::ZERO {
            return Err(ParameterError::Invalid(
                "news: window must be >= 1 and threshold > 0".into(),
            ));
        }
        Ok(Self {
            p,
            last: VecDeque::with_capacity(p.window + 1),
            state: None,
        })
    }
}

impl Condition for NewsVoter {
    type Input = NewsCandle;
    type Value = Ballots;
    type Modifier = NoModifier;

    fn warm_up(&self) -> usize {
        0
    }

    fn on_data(&mut self, item: Item<'_, NewsCandle>) -> Option<Detection<Ballots>> {
        let candle_net: Decimal = item
            .data
            .value
            .iter()
            .flat_map(|news| news.iter())
            .filter(|n| n.relevance() >= self.p.min_relevance)
            .map(NewsScore::sentiment)
            .sum();
        self.last.push_back(candle_net);
        if self.last.len() > self.p.window {
            self.last.pop_front();
        }
        let net: Decimal = self.last.iter().sum();
        let now = if net >= self.p.threshold {
            Some(Side::Long)
        } else if net <= -self.p.threshold {
            Some(Side::Short)
        } else {
            None
        };
        if now == self.state {
            return None;
        }
        self.state = now;
        let ballots = match now {
            Some(s) => vec![Ballot::Open(s), Ballot::Exit(s.opposite())],
            None => vec![Ballot::Revoke],
        };
        Some(Detection {
            event_type: TriggerEventType::Other("news"),
            value: Ballots(ballots),
        })
    }

    fn on_modifier(&mut self, m: NoModifier) -> Result<Option<Detection<Ballots>>, ModifierError> {
        match m {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;
    use trading::source::Mode;

    fn t(min: i64) -> DateTime<Utc> {
        DateTime::<Utc>::UNIX_EPOCH + TimeDelta::minutes(min)
    }

    fn news(min: i64, relevance: Decimal, bull: Decimal, bear: Decimal) -> NewsScore {
        NewsScore {
            time: t(min),
            market_moving: relevance,
            about_solana: dec!(0),
            p_bullish: bull,
            p_bearish: bear,
            magnitude: dec!(1),
        }
    }

    fn candle(min: i64) -> Candle {
        Candle {
            open_time: t(min),
            open: dec!(1),
            high: dec!(1),
            low: dec!(1),
            close: dec!(1),
            volume: dec!(1),
        }
    }

    #[test]
    fn csv_with_quoted_titles() {
        let text = "time_ms,id,source,domain,title,market_moving,about_solana,direction,p_bullish,p_bearish,p_neutral,magnitude,direction_confidence\n\
                    60000,a,s,d,\"SEC, again: \"\"no\"\"\",0.9,0.1,bearish,0.1,0.7,0.2,1.2,0.7\n";
        let s = read_scores(text).unwrap();
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].time, t(1));
        assert_eq!((s[0].p_bullish, s[0].p_bearish), (dec!(0.1), dec!(0.7)));
        assert_eq!(s[0].relevance(), dec!(0.9));
        assert_eq!(s[0].sentiment(), dec!(-0.6));
        assert_eq!(csv_fields("a,\"b,c\",\"d\"\"e\""), vec!["a", "b,c", "d\"e"]);
        assert!(
            read_scores("time_ms,title\n1,x\n").is_err(),
            "missing columns"
        );
    }

    #[test]
    fn news_are_attached_to_the_candle_they_were_published_in() {
        let all: Arc<[NewsScore]> = vec![
            news(-5, dec!(1), dec!(1), dec!(0)), // before the first candle: dropped
            news(0, dec!(1), dec!(1), dec!(0)),
            news(14, dec!(1), dec!(1), dec!(0)),
            news(15, dec!(1), dec!(1), dec!(0)), // next candle (its open)
            news(40, dec!(1), dec!(1), dec!(0)),
        ]
        .into();
        let mut feed = NewsFeed::new(all, TimeDelta::minutes(15));
        let counts: Vec<usize> = [0, 15, 30]
            .iter()
            .map(|&m| {
                feed.on_data(Item {
                    data: &candle(m),
                    mode: Mode::Replay,
                })
                .map_or(0, |v| v.len())
            })
            .collect();
        assert_eq!(counts, vec![2, 1, 1]);
    }

    #[test]
    fn the_voter_follows_the_net_sentiment_of_relevant_news() {
        let p = NewsParams {
            min_relevance: dec!(0.5),
            window: 2,
            threshold: dec!(1),
        };
        let mut v = NewsVoter::new(p).unwrap();
        let per_candle: Vec<Vec<NewsScore>> = vec![
            vec![news(0, dec!(0.9), dec!(0.8), dec!(0.1))], // +0.7
            vec![news(15, dec!(0.9), dec!(0.6), dec!(0.2))], // +0.4: 1.1 -> long
            vec![news(30, dec!(0.2), dec!(0), dec!(1))],    // not relevant: 0.4 -> revoke
            vec![
                news(45, dec!(0.8), dec!(0), dec!(0.9)),
                news(46, dec!(0.8), dec!(0.1), dec!(0.9)),
            ], // -1.7 -> short
            vec![],                                         // window: -1.7 + 0 -> short, no vote
        ];
        let out: Vec<Option<Vec<Ballot>>> = per_candle
            .into_iter()
            .enumerate()
            .map(|(i, ns)| {
                let data = Derived {
                    data: candle(15 * i as i64),
                    value: Some(ns.into()),
                };
                v.on_data(Item {
                    data: &data,
                    mode: Mode::Replay,
                })
                .map(|d| d.value.0)
            })
            .collect();
        use Ballot::{Exit, Open, Revoke};
        assert_eq!(
            out,
            vec![
                None,
                Some(vec![Open(Side::Long), Exit(Side::Short)]),
                Some(vec![Revoke]),
                Some(vec![Open(Side::Short), Exit(Side::Long)]),
                None,
            ]
        );
        assert!(NewsVoter::new(NewsParams { window: 0, ..p }).is_err());
    }
}
