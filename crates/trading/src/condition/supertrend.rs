//! Supertrend signals (spec F23): a buy when the trend of the
//! [`Supertrend`](crate::transformer::supertrend::Supertrend) turns up, a
//! sell when it turns down (not on its first value).

use rust_decimal::Decimal;

use crate::candle::Candle;
use crate::condition::{Condition, Signal};
use crate::error::ModifierError;
use crate::modifier::NoModifier;
use crate::source::Item;
use crate::transformer::Derived;
use crate::transformer::supertrend::SupertrendValue;
use crate::trigger::{Detection, TriggerEventType, TriggerValue};

/// A change of trend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupertrendSignal {
    /// Buy (the trend turned up) or sell (down).
    pub signal: Signal,
    /// The Supertrend line at the change (the new trend's band).
    pub line: Decimal,
}

impl TriggerValue for SupertrendSignal {}

/// Candle + Supertrend.
pub type SupertrendCandle = Derived<Candle, SupertrendValue>;

/// Detects the changes of trend of the Supertrend.
#[derive(Debug, Clone, Default)]
pub struct SupertrendFlip {
    last: Option<Signal>,
}

impl Condition for SupertrendFlip {
    type Input = SupertrendCandle;
    type Value = SupertrendSignal;
    type Modifier = NoModifier;

    fn warm_up(&self) -> usize {
        1
    }

    fn on_data(&mut self, item: Item<'_, SupertrendCandle>) -> Option<Detection<SupertrendSignal>> {
        let v = item.data.value?;
        let before = self.last.replace(v.trend)?;
        (before != v.trend).then_some(Detection {
            event_type: TriggerEventType::SupertrendFlip,
            value: SupertrendSignal {
                signal: v.trend,
                line: v.line,
            },
        })
    }

    fn on_modifier(
        &mut self,
        m: NoModifier,
    ) -> Result<Option<Detection<SupertrendSignal>>, ModifierError> {
        match m {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Mode;
    use chrono::{DateTime, Utc};
    use rust_decimal_macros::dec;

    #[test]
    fn signals_on_changes_of_trend_only() {
        let item = |trend: Option<Signal>| Derived {
            data: Candle {
                open_time: DateTime::<Utc>::UNIX_EPOCH,
                open: dec!(1),
                high: dec!(1),
                low: dec!(1),
                close: dec!(1),
                volume: dec!(1),
            },
            value: trend.map(|t| SupertrendValue {
                trend: t,
                line: dec!(9),
                lower: dec!(9),
                upper: dec!(11),
                atr: dec!(1),
            }),
        };
        use Signal::{Bearish as Down, Bullish as Up};
        let mut c = SupertrendFlip::default();
        let out: Vec<Option<Signal>> = [None, Some(Up), Some(Up), Some(Down), Some(Down), Some(Up)]
            .into_iter()
            .map(|t| {
                c.on_data(Item {
                    data: &item(t),
                    mode: Mode::Replay,
                })
                .map(|d| d.value.signal)
            })
            .collect();
        assert_eq!(out, vec![None, None, None, Some(Down), None, Some(Up)]);
    }
}
