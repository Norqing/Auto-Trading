"""Black Horse strategy engine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import pandas as pd
from loguru import logger


class StrategyState(str, Enum):
    """State machine for one symbol."""

    WAITING = "WAITING"
    SIGNAL_TRIGGERED = "SIGNAL_TRIGGERED"
    SLOT_1_ACTIVE = "SLOT_1_ACTIVE"
    SLOT_2_ACTIVE = "SLOT_2_ACTIVE"
    ENTERED = "ENTERED"


@dataclass(slots=True)
class Signal:
    """Signal payload when Black Horse conditions are met."""

    timestamp: pd.Timestamp
    entry_price_1: float
    entry_price_2: float
    stop_loss: float
    target_1: float
    target_2: float
    body_pct: float
    need_pre_hang_slot2: bool
    entry_size_qty: float
    slot_1_size_qty: float
    slot_2_size_qty: float


class BlackHorseStrategy:
    """Black Horse strategy with state tracking and risk sizing."""

    def __init__(
        self,
        symbol: str,
        *,
        is_altcoin: bool = True,
        risk_u: float = 50.0,
        sl_buffer_pct: float = 0.03,
    ) -> None:
        """Initialize strategy for one trading pair.

        Args:
            symbol: Trading pair symbol.
            is_altcoin: Whether this symbol is treated as altcoin.
            risk_u: Risk budget in quote currency unit.
            sl_buffer_pct: Extra stop-loss buffer ratio.
        """
        if risk_u <= 0:
            raise ValueError("risk_u must be greater than 0")
        if sl_buffer_pct < 0:
            raise ValueError("sl_buffer_pct must be >= 0")
        self.symbol = symbol
        self.is_altcoin = is_altcoin
        self.risk_u = risk_u
        self.sl_buffer_pct = sl_buffer_pct
        self.state: StrategyState = StrategyState.WAITING
        self.active_signal: Signal | None = None
        self._last_signal_ts: pd.Timestamp | None = None
        self._position_entered = False
        self._entry_fill_price: float | None = None

    @staticmethod
    def check_signal(
        df: pd.DataFrame,
        is_altcoin: bool = True,
        sl_buffer_pct: float = 0.03,
    ) -> Signal | None:
        """Check Black Horse signal from latest candles.

        Required columns: timestamp, open, high, low, close, volume.
        """
        required_cols = {"timestamp", "open", "high", "low", "close", "volume"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"missing columns: {sorted(missing_cols)}"
            )
        if len(df) < 3:
            return None

        last3 = df.tail(3).copy()
        for col in ("open", "high", "low", "close", "volume"):
            last3[col] = pd.to_numeric(last3[col], errors="coerce")
        if last3[["open", "high", "low", "close", "volume"]].isna().any().any():
            return None

        c_bull = bool((last3["close"] > last3["open"]).all())

        body_abs = (last3["close"] - last3["open"]).abs()
        c_body_inc = bool(
            (body_abs.iloc[1] > body_abs.iloc[0])
            and (body_abs.iloc[2] > body_abs.iloc[1])
        )

        if is_altcoin:
            c_vol_inc = True
        else:
            c_vol_inc = bool(
                (last3["volume"].iloc[1] > last3["volume"].iloc[0])
                and (last3["volume"].iloc[2] > last3["volume"].iloc[1])
            )

        c_high_inc = bool(
            (last3["high"].iloc[1] > last3["high"].iloc[0])
            and (last3["high"].iloc[2] > last3["high"].iloc[1])
        )
        c_low_inc = bool(
            (last3["low"].iloc[1] > last3["low"].iloc[0])
            and (last3["low"].iloc[2] > last3["low"].iloc[1])
        )

        if not (c_bull and c_body_inc and c_vol_inc and c_high_inc and c_low_inc):
            return None

        signal_candle = last3.iloc[-1]
        entry_price_1 = float(signal_candle["open"])
        entry_price_2 = float(signal_candle["low"])
        stop_loss_raw = float(last3["low"].min())
        stop_loss = stop_loss_raw * (1.0 - sl_buffer_pct)

        risk_distance = max(entry_price_1 - stop_loss, 1e-12)
        target_1 = entry_price_1 + 1.5 * risk_distance
        target_2 = entry_price_1 + 2.5 * risk_distance

        body_pct = float(
            ((signal_candle["close"] - signal_candle["open"]) / signal_candle["open"])
            * 100.0
        )
        need_pre_hang_slot2 = body_pct > 6.0
        entry_size_qty = 0.0

        return Signal(
            timestamp=pd.to_datetime(
                signal_candle["timestamp"],
                utc=True,
            ),
            entry_price_1=entry_price_1,
            entry_price_2=entry_price_2,
            stop_loss=stop_loss,
            target_1=float(target_1),
            target_2=float(target_2),
            body_pct=body_pct,
            need_pre_hang_slot2=need_pre_hang_slot2,
            entry_size_qty=entry_size_qty,
            slot_1_size_qty=0.0,
            slot_2_size_qty=0.0,
        )

    def evaluate(self, df: pd.DataFrame) -> Signal | None:
        """Evaluate signal and update state when a new one appears."""
        closed_df = self._extract_closed_candles(df)
        signal = self.check_signal(
            df=closed_df,
            is_altcoin=self.is_altcoin,
            sl_buffer_pct=self.sl_buffer_pct,
        )
        if signal is None:
            return None
        if (
            self._last_signal_ts is not None
            and signal.timestamp <= self._last_signal_ts
        ):
            return None

        sized_signal = self._apply_position_sizing(signal)
        self.active_signal = sized_signal
        self._last_signal_ts = sized_signal.timestamp
        self._position_entered = False
        self._entry_fill_price = None
        self.state = StrategyState.SIGNAL_TRIGGERED
        logger.info(
            "Signal triggered: symbol={}, body_pct={:.2f}, "
            "slot2_prehang={}",
            self.symbol,
            sized_signal.body_pct,
            sized_signal.need_pre_hang_slot2,
        )
        return sized_signal

    def update(self, new_candle: pd.Series) -> dict[str, Any]:
        """Update state by latest candle and active plan.

        Returns:
            Event dict containing transitions or trigger info.
        """
        event: dict[str, Any] = {
            "symbol": self.symbol,
            "state": self.state.value,
            "is_entered": self._position_entered,
        }
        if self.active_signal is None:
            return event

        high = float(new_candle["high"])
        low = float(new_candle["low"])

        if self.state == StrategyState.SIGNAL_TRIGGERED:
            if low <= self.active_signal.entry_price_1:
                self._position_entered = True
                self._entry_fill_price = self.active_signal.entry_price_1
                self.state = StrategyState.ENTERED
                event["transition"] = StrategyState.ENTERED.value
                event["entry_filled"] = True
                event["entry_price"] = self.active_signal.entry_price_1
                event["is_entered"] = True

        if not self._position_entered:
            return event

        if low <= self.active_signal.stop_loss:
            event["outcome"] = "STOP_LOSS"
            event["price"] = self.active_signal.stop_loss
            self._reset_state()
            return event

        if high >= self.active_signal.target_2:
            event["outcome"] = "TARGET_2"
            event["price"] = self.active_signal.target_2
            self._reset_state()
            return event

        if high >= self.active_signal.target_1:
            event["outcome"] = "TARGET_1"
            event["price"] = self.active_signal.target_1

        return event

    def _apply_position_sizing(self, signal: Signal) -> Signal:
        """Compute position quantity from risk and stop distance."""
        stop_distance = max(signal.entry_price_1 - signal.stop_loss, 1e-12)
        total_qty = self.risk_u / stop_distance

        if signal.body_pct > 6.0:
            slot_1_size_qty = total_qty * 0.6
            slot_2_size_qty = total_qty * 0.4
        else:
            slot_1_size_qty = 0.0
            slot_2_size_qty = total_qty

        return Signal(
            timestamp=signal.timestamp,
            entry_price_1=signal.entry_price_1,
            entry_price_2=signal.entry_price_2,
            stop_loss=signal.stop_loss,
            target_1=signal.target_1,
            target_2=signal.target_2,
            body_pct=signal.body_pct,
            need_pre_hang_slot2=signal.need_pre_hang_slot2,
            entry_size_qty=total_qty,
            slot_1_size_qty=slot_1_size_qty,
            slot_2_size_qty=slot_2_size_qty,
        )

    def _reset_state(self) -> None:
        """Reset state after stop-loss or target-2 completion."""
        self.state = StrategyState.WAITING
        self.active_signal = None
        self._position_entered = False
        self._entry_fill_price = None

    @staticmethod
    def _extract_closed_candles(df: pd.DataFrame) -> pd.DataFrame:
        """Return dataframe excluding the current in-progress bar."""
        if len(df) < 4:
            return df.iloc[0:0]

        work = df.copy()
        work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
        last_ts = work["timestamp"].iloc[-1]
        prev_ts = work["timestamp"].iloc[-2]
        interval = last_ts - prev_ts
        if interval <= pd.Timedelta(0):
            return work.iloc[:-1]

        now_utc = pd.Timestamp.now(tz="UTC")
        is_last_closed = now_utc >= (last_ts + interval)
        if is_last_closed:
            return work
        return work.iloc[:-1]

