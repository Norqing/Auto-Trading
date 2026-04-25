"""Application entrypoint for DataPump + BlackHorse strategy."""

from __future__ import annotations

import asyncio
from typing import Any

import pandas as pd
from loguru import logger

from ai_analyst.client import AIAnalyst
from data_pump.engine import DataPump
from strategy.logic import BlackHorseStrategy, Signal


AI_SCORE_THRESHOLD: float = 7.0


def _build_signal_payload(signal: Signal, recent_klines: pd.DataFrame) -> dict[str, Any]:
    """Build compact payload sent to AI analyst."""
    klines_payload = recent_klines.tail(5).to_dict(orient="records")
    return {
        "timestamp": str(signal.timestamp),
        "entry_price_1": signal.entry_price_1,
        "entry_price_2": signal.entry_price_2,
        "stop_loss": signal.stop_loss,
        "target_1": signal.target_1,
        "target_2": signal.target_2,
        "body_pct": signal.body_pct,
        "need_pre_hang_slot2": signal.need_pre_hang_slot2,
        "recent_5_klines": klines_payload,
    }


def _emit_alert(
    exchange: str,
    symbol: str,
    signal: Signal,
    score: float,
    reason: str,
) -> None:
    """Emit terminal alert and system-level notify placeholder."""
    print(
        "\n"
        f"*** ALERT [{exchange} {symbol}] ***\n"
        f"AI score      : {score:.2f}/10\n"
        f"AI reason     : {reason}\n"
        f"timestamp     : {signal.timestamp}\n"
        f"entry_price_1 : {signal.entry_price_1:.6f}\n"
        f"entry_price_2 : {signal.entry_price_2:.6f}\n"
        f"stop_loss     : {signal.stop_loss:.6f}\n"
        f"target_1      : {signal.target_1:.6f}\n"
        f"target_2      : {signal.target_2:.6f}\n"
        "*****************************\n"
    )
    logger.warning(
        "SYSTEM_NOTIFY | exchange={} symbol={} score={:.2f}",
        exchange,
        symbol,
        score,
    )


async def _process_ai_decision(
    ai_analyst: AIAnalyst,
    exchange: str,
    symbol: str,
    signal: Signal,
    frame: pd.DataFrame,
) -> None:
    """Run AI analysis in background and decide final alert."""
    payload = _build_signal_payload(signal, frame)
    result = await ai_analyst.analyze_signal(symbol, payload, frame.tail(10))
    score = float(result.get("score", 5))
    reason = str(result.get("reason", "无理由"))
    if score >= AI_SCORE_THRESHOLD:
        _emit_alert(exchange, symbol, signal, score, reason)
        return
    logger.info(
        "信号被 AI 拦截（得分：{:.2f}） exchange={} symbol={}",
        score,
        exchange,
        symbol,
    )


def _track_task(task: asyncio.Task[Any], pending_tasks: set[asyncio.Task[Any]]) -> None:
    """Track and auto-clean background tasks."""
    pending_tasks.add(task)
    task.add_done_callback(pending_tasks.discard)


async def on_ohlcv_update(
    *,
    exchange: str,
    symbol: str,
    frame: pd.DataFrame,
    strategy: BlackHorseStrategy,
    analyzed_signal_ts: dict[tuple[str, str], Any],
    ai_analyst: AIAnalyst,
    pending_ai_tasks: set[asyncio.Task[Any]],
) -> None:
    """Handle one symbol update tick without blocking loop."""
    key = (exchange, symbol)
    signal = strategy.evaluate(frame)
    if signal is not None and analyzed_signal_ts.get(key) != signal.timestamp:
        analyzed_signal_ts[key] = signal.timestamp
        ai_task = asyncio.create_task(
            _process_ai_decision(ai_analyst, exchange, symbol, signal, frame.copy())
        )
        _track_task(ai_task, pending_ai_tasks)

    latest = frame.iloc[-1]
    event = strategy.update(latest)
    if event.get("outcome") is not None:
        logger.warning(
            "Position event: exchange={} symbol={} outcome={} price={}",
            exchange,
            symbol,
            event["outcome"],
            event["price"],
        )


async def run() -> None:
    """Run data pump loop and feed strategy instances."""
    symbols = ["RIVER/USDT", "bluai/USDT"]
    exchanges = ["binance", "okx"]
    timeframe = "1m"

    pump = DataPump(symbols=symbols, proxy_url="http://127.0.0.1:7897")
    ai_analyst = AIAnalyst()
    strategies: dict[tuple[str, str], BlackHorseStrategy] = {}
    last_ts: dict[tuple[str, str], Any] = {}
    analyzed_signal_ts: dict[tuple[str, str], Any] = {}
    pending_ai_tasks: set[asyncio.Task[Any]] = set()

    for exchange in exchanges:
        
        for symbol in symbols:
            strategies[(exchange, symbol)] = BlackHorseStrategy(symbol=symbol)

    await pump.start()
    logger.info("Main loop started")
    try:
        
        loop_count = 0
        while True:
            loop_count += 1
            if loop_count % 300 == 0:  
                logger.info(f"📡 系统心跳: 正在监控 {symbols} | 活跃 AI 任务数: {len(pending_ai_tasks)}")
            for exchange in exchanges:
                for symbol in symbols:
                    key = (exchange, symbol)
                    frame = pump.get_ohlcv(exchange, symbol, timeframe)
                    if frame.empty:
                        continue

                    latest = frame.iloc[-1]
                    latest_ts = latest["timestamp"]
                    if last_ts.get(key) == latest_ts:
                        continue
                    last_ts[key] = latest_ts

                    await on_ohlcv_update(
                        exchange=exchange,
                        symbol=symbol,
                        frame=frame,
                        strategy=strategies[key],
                        analyzed_signal_ts=analyzed_signal_ts,
                        ai_analyst=ai_analyst,
                        pending_ai_tasks=pending_ai_tasks,
                    )
            await asyncio.sleep(0.2)
    finally:
        for task in list(pending_ai_tasks):
            task.cancel()
        if pending_ai_tasks:
            await asyncio.gather(*pending_ai_tasks, return_exceptions=True)
        await pump.stop()
        logger.info("Main loop stopped")


if __name__ == "__main__":
    asyncio.run(run())
