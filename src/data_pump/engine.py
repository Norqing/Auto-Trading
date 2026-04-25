"""Data pump engine for multi-exchange OHLCV streaming."""

from __future__ import annotations

import asyncio
import contextlib
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import ccxt.pro as ccxtpro
import pandas as pd
from loguru import logger


SUPPORTED_TIMEFRAMES: tuple[str, ...] = ("1m", "5m")
DEFAULT_HISTORY_LIMIT: int = 200
DEFAULT_HEARTBEAT_TIMEOUT_SECONDS: int = 60
DEFAULT_RECONNECT_DELAY_SECONDS: int = 3


@dataclass(frozen=True, slots=True)
class StreamKey:
    """Unique stream key for an exchange, symbol, and timeframe."""

    exchange_id: str
    symbol: str
    timeframe: str


class DataPump:
    """Collects live OHLCV data from multiple exchanges.

    This class maintains in-memory pandas.DataFrame buffers for each
    (exchange, symbol, timeframe) stream and keeps only the latest
    `history_limit` candles for strategy calculations.
    """

    def __init__(
        self,
        *,
        symbols: list[str],
        timeframes: tuple[str, ...] = SUPPORTED_TIMEFRAMES,
        history_limit: int = DEFAULT_HISTORY_LIMIT,
        heartbeat_timeout_seconds: int = DEFAULT_HEARTBEAT_TIMEOUT_SECONDS,
        reconnect_delay_seconds: int = DEFAULT_RECONNECT_DELAY_SECONDS,
        proxy_url: str | None = None,
    ) -> None:
        """Initialize DataPump.

        Args:
            symbols: Initial symbols, e.g. ["BTC/USDT", "ETH/USDT"].
            timeframes: Candle timeframes to stream.
            history_limit: Number of latest bars to keep in memory.
            heartbeat_timeout_seconds: Timeout for stream heartbeat.
            reconnect_delay_seconds: Delay before reconnecting after errors.
            proxy_url: Optional proxy, e.g. "http://127.0.0.1:7897".
        """
        if not symbols:
            raise ValueError("symbols must not be empty")
        if history_limit <= 0:
            raise ValueError("history_limit must be greater than 0")
        if heartbeat_timeout_seconds <= 0:
            raise ValueError(
                "heartbeat_timeout_seconds must be greater than 0"
            )
        if reconnect_delay_seconds <= 0:
            raise ValueError(
                "reconnect_delay_seconds must be greater than 0"
            )

        unsupported = [tf for tf in timeframes if tf not in SUPPORTED_TIMEFRAMES]
        if unsupported:
            raise ValueError(
                "unsupported timeframe(s): "
                f"{unsupported}, supported: {SUPPORTED_TIMEFRAMES}"
            )

        self._symbols: set[str] = set(symbols)
        self._timeframes: tuple[str, ...] = timeframes
        self._history_limit = history_limit
        self._heartbeat_timeout_seconds = heartbeat_timeout_seconds
        self._reconnect_delay_seconds = reconnect_delay_seconds
        self._proxy_url = self._resolve_proxy_url(proxy_url)

        self._exchange_factories: dict[str, Any] = {
            "binance": ccxtpro.binance,
            "okx": ccxtpro.okx,
        }
        self._exchanges: dict[str, Any] = {}
        self._tasks: dict[StreamKey, asyncio.Task[None]] = {}
        self._last_seen: dict[StreamKey, datetime] = {}
        self._buffers: dict[StreamKey, pd.DataFrame] = {}

        self._lock = asyncio.Lock()
        self._running = False
        self._monitor_task: asyncio.Task[None] | None = None
        self._exchange_reconnect_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start all exchange streams and heartbeat monitor."""
        if self._running:
            logger.warning("DataPump is already running")
            return

        await self._init_exchanges()
        if not self._exchanges:
            raise RuntimeError("no exchange connected, DataPump start aborted")
        self._running = True

        async with self._lock:
            for exchange_id in self._exchanges:
                self._bootstrap_exchange_tasks(exchange_id)

        self._monitor_task = asyncio.create_task(self._heartbeat_monitor())
        self._exchange_reconnect_task = asyncio.create_task(
            self._exchange_reconnect_monitor()
        )
        logger.info(
            "DataPump started with symbols={} and timeframes={}",
            self.symbols,
            self.timeframes,
        )

    async def stop(self) -> None:
        """Stop all streams and close exchange connections."""
        if not self._running:
            return
        self._running = False

        if self._monitor_task is not None:
            self._monitor_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._monitor_task
            self._monitor_task = None
        if self._exchange_reconnect_task is not None:
            self._exchange_reconnect_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._exchange_reconnect_task
            self._exchange_reconnect_task = None

        async with self._lock:
            tasks = list(self._tasks.values())
            self._tasks.clear()

        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task

        await self._close_exchanges()
        logger.info("DataPump stopped")

    async def add_symbol(self, symbol: str) -> None:
        """Subscribe a new symbol on all exchanges and timeframes."""
        async with self._lock:
            if symbol in self._symbols:
                logger.debug("Symbol already subscribed: {}", symbol)
                return
            self._symbols.add(symbol)
            if self._running:
                for exchange_id in self._exchanges:
                    for timeframe in self._timeframes:
                        self._start_stream_task(exchange_id, symbol, timeframe)
        logger.info("Subscribed symbol: {}", symbol)

    async def remove_symbol(self, symbol: str) -> None:
        """Unsubscribe a symbol and stop corresponding stream tasks."""
        async with self._lock:
            if symbol not in self._symbols:
                logger.debug("Symbol not found in subscriptions: {}", symbol)
                return

            self._symbols.remove(symbol)
            keys_to_remove = [key for key in self._tasks if key.symbol == symbol]
            for key in keys_to_remove:
                task = self._tasks.pop(key)
                task.cancel()
                self._last_seen.pop(key, None)
                self._buffers.pop(key, None)

        logger.info("Unsubscribed symbol: {}", symbol)

    def get_ohlcv(
        self,
        exchange_id: str,
        symbol: str,
        timeframe: str,
    ) -> pd.DataFrame:
        """Get a copy of current OHLCV buffer.

        Args:
            exchange_id: Exchange identifier ("binance" or "okx").
            symbol: Trading pair symbol.
            timeframe: Candle timeframe.

        Returns:
            A pandas.DataFrame copy sorted by timestamp.
        """
        key = StreamKey(
            exchange_id=exchange_id,
            symbol=symbol,
            timeframe=timeframe,
        )
        frame = self._buffers.get(key)
        if frame is None:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
        return frame.copy()

    @property
    def symbols(self) -> tuple[str, ...]:
        """Return currently subscribed symbols."""
        return tuple(sorted(self._symbols))

    @property
    def timeframes(self) -> tuple[str, ...]:
        """Return configured timeframes."""
        return self._timeframes

    async def _init_exchanges(self) -> None:
        """Create exchange clients and load markets."""
        for exchange_id in self._exchange_factories:
            await self._connect_exchange(exchange_id)

    async def _close_exchanges(self) -> None:
        """Close all exchange clients safely."""
        for exchange_id, exchange in list(self._exchanges.items()):
            try:
                await exchange.close()
                logger.info("Closed exchange: {}", exchange_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error while closing {}: {}", exchange_id, exc)
        self._exchanges.clear()

    def _start_stream_task(
        self,
        exchange_id: str,
        symbol: str,
        timeframe: str,
    ) -> None:
        """Start a single stream worker task if not already running."""
        key = StreamKey(
            exchange_id=exchange_id,
            symbol=symbol,
            timeframe=timeframe,
        )
        task = self._tasks.get(key)
        if task is not None and not task.done():
            return
        self._tasks[key] = asyncio.create_task(self._stream_worker(key))

    def _bootstrap_exchange_tasks(self, exchange_id: str) -> None:
        """Create all stream tasks for one connected exchange."""
        for symbol in self._symbols:
            for timeframe in self._timeframes:
                self._start_stream_task(exchange_id, symbol, timeframe)

    async def _stream_worker(self, key: StreamKey) -> None:
        """Continuously watch OHLCV with reconnect loop."""
        while self._running:
            exchange = self._exchanges.get(key.exchange_id)
            if exchange is None:
                logger.error("Exchange client missing: {}", key.exchange_id)
                await asyncio.sleep(self._reconnect_delay_seconds)
                continue

            try:
                ohlcv = await exchange.watch_ohlcv(
                    symbol=key.symbol,
                    timeframe=key.timeframe,
                    limit=self._history_limit,
                )
                logger.debug(f"数据流入: {exchange.id} {key.symbol} {ohlcv[-1][4]}")
                self._last_seen[key] = datetime.now(UTC)
                self._buffers[key] = self._to_frame(ohlcv)
            except asyncio.CancelledError:
                logger.debug("Stream task cancelled: {}", key)
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Stream error for {} {} {}: {}. Reconnecting in {}s",
                    key.exchange_id,
                    key.symbol,
                    key.timeframe,
                    exc,
                    self._reconnect_delay_seconds,
                )
                await asyncio.sleep(self._reconnect_delay_seconds)

    async def _heartbeat_monitor(self) -> None:
        """Monitor stream heartbeats and restart stale workers."""
        while self._running:
            try:
                await asyncio.sleep(self._heartbeat_timeout_seconds)
                now = datetime.now(UTC)
                stale_keys: list[StreamKey] = []

                async with self._lock:
                    for key, task in list(self._tasks.items()):
                        if task.done():
                            stale_keys.append(key)
                            continue

                        last_seen = self._last_seen.get(key)
                        if last_seen is None:
                            continue

                        if now - last_seen > timedelta(
                            seconds=self._heartbeat_timeout_seconds
                        ):
                            stale_keys.append(key)

                    for key in stale_keys:
                        old_task = self._tasks.get(key)
                        if old_task is not None and not old_task.done():
                            old_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await old_task
                        self._start_stream_task(
                            key.exchange_id,
                            key.symbol,
                            key.timeframe,
                        )
                        logger.warning(
                            "Heartbeat timeout, restarted stream: {} {} {}",
                            key.exchange_id,
                            key.symbol,
                            key.timeframe,
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception("Heartbeat monitor error: {}", exc)

    async def _exchange_reconnect_monitor(self) -> None:
        """Reconnect unavailable exchanges without blocking healthy ones."""
        while self._running:
            try:
                await asyncio.sleep(self._reconnect_delay_seconds)
                missing_ids = [
                    exchange_id
                    for exchange_id in self._exchange_factories
                    if exchange_id not in self._exchanges
                ]
                for exchange_id in missing_ids:
                    connected = await self._connect_exchange(exchange_id)
                    if connected:
                        async with self._lock:
                            self._bootstrap_exchange_tasks(exchange_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception("Exchange reconnect monitor error: {}", exc)

    def _to_frame(self, ohlcv: list[list[float]]) -> pd.DataFrame:
        """Convert raw OHLCV rows to bounded pandas.DataFrame."""
        frame = pd.DataFrame(
            ohlcv,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
        frame = frame.drop_duplicates(subset="timestamp", keep="last")
        frame = (
            frame.sort_values(by="timestamp")
            .tail(self._history_limit)
            .reset_index(drop=True)
        )
        return frame

    @staticmethod
    def _resolve_proxy_url(proxy_url: str | None) -> str | None:
        """Resolve proxy from explicit argument or environment.

        Args:
            proxy_url: Explicit proxy URL.

        Returns:
            Normalized proxy URL or None.
        """
        candidate = proxy_url or os.getenv("DATA_PUMP_PROXY_URL")
        if candidate is None:
            return None
        value = candidate.strip()
        if not value:
            return None
        if "://" not in value:
            value = f"http://{value}"
        return value

    def _build_exchange_config(self) -> dict[str, Any]:
        """Build unified ccxt exchange config."""
        config: dict[str, Any] = {
            "enableRateLimit": True,
            "newUpdates": True,
        }
        if self._proxy_url is None:
            return config

        proxy_lower = self._proxy_url.lower()
        if proxy_lower.startswith("socks"):
            config["socksProxy"] = self._proxy_url
            config["wsSocksProxy"] = self._proxy_url
        else:
            config["httpsProxy"] = self._proxy_url
            config["wssProxy"] = self._proxy_url
        return config

    async def _connect_exchange(self, exchange_id: str) -> bool:
        """Try connecting one exchange, return True when connected."""
        if exchange_id in self._exchanges:
            return True

        factory = self._exchange_factories[exchange_id]
        exchange = factory(self._build_exchange_config())
        try:
            await exchange.load_markets()
            self._exchanges[exchange_id] = exchange
            logger.info(
                "Connected exchange: {} (proxy={})",
                exchange_id,
                self._proxy_url or "off",
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Exchange {} unavailable, will retry in {}s: {}",
                exchange_id,
                self._reconnect_delay_seconds,
                exc,
            )
            with contextlib.suppress(Exception):
                await exchange.close()
            return False
