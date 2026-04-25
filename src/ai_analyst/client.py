"""AI analyst client for signal-quality filtering."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
import pandas as pd
from loguru import logger


class AIAnalyst:
    """Asynchronous AI analyst client using DeepSeek API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "deepseek-chat",
        timeout_seconds: float = 20.0,
    ) -> None:
        """Initialize AIAnalyst.

        Args:
            api_key: DeepSeek API key, defaults to env DEEPSEEK_API_KEY.
            model: DeepSeek model name.
            timeout_seconds: HTTP timeout in seconds.
        """
        resolved_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not resolved_key:
            raise ValueError("DEEPSEEK_API_KEY is missing")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")

        self._api_key = resolved_key
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._url = "https://api.deepseek.com/chat/completions"

    async def analyze_signal(
        self,
        symbol: str,
        signal_data: dict[str, Any],
        df_context: pd.DataFrame,
    ) -> dict[str, Any]:
        """Analyze signal quality and return score+reason.

        Args:
            symbol: Trading symbol.
            signal_data: Signal metadata (entry, stop, body_pct, etc.).
            df_context: Candle context dataframe.

        Returns:
            Dict with JSON shape {"score": number, "reason": string}.
        """
        try:
            prompt = self._build_user_prompt(symbol, signal_data, df_context)
            content = await self._request_completion(prompt)
            return self._parse_response(content)
        except (httpx.TimeoutException, httpx.HTTPError) as exc:
            logger.warning("AI request failed for {}: {}", symbol, exc)
            return {
                "score": 5,
                "reason": f"AI request failed, fallback used: {exc}",
            }
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            logger.warning("AI response parse failed for {}: {}", symbol, exc)
            return {
                "score": 5,
                "reason": f"AI parse failed, fallback used: {exc}",
            }

    def _build_user_prompt(
        self,
        symbol: str,
        signal_data: dict[str, Any],
        df_context: pd.DataFrame,
    ) -> str:
        """Format user prompt text with signal and kline context."""
        required_cols = {"timestamp", "open", "high", "low", "close", "volume"}
        missing_cols = required_cols - set(df_context.columns)
        if missing_cols:
            raise ValueError(
                f"df_context missing columns: {sorted(missing_cols)}"
            )

        rows = df_context.tail(10).copy()
        rows["timestamp"] = pd.to_datetime(
            rows["timestamp"],
            utc=True,
        ).astype(str)

        kline_lines = []
        for _, row in rows.iterrows():
            kline_lines.append(
                " | ".join(
                    [
                        f"ts={row['timestamp']}",
                        f"o={float(row['open']):.6f}",
                        f"h={float(row['high']):.6f}",
                        f"l={float(row['low']):.6f}",
                        f"c={float(row['close']):.6f}",
                        f"v={float(row['volume']):.6f}",
                    ]
                )
            )

        signal_text = json.dumps(signal_data, ensure_ascii=False)
        kline_text = "\n".join(kline_lines)

        return (
            f"symbol: {symbol}\n"
            f"signal_data: {signal_text}\n"
            "recent_10_klines:\n"
            f"{kline_text}\n\n"
            "请严格评估该黑马信号是否真实有效。必须逐条检查：\n"
            "1) 量价背离检查：检查最近三根K线放量是否与价格涨幅匹配。"
            "如果价格创新高但成交量萎缩，这是假信号；\n"
            "2) 影线压力测试：观察信号K线是否有长上影线。"
            "如果有，说明上方抛压沉重；\n"
            "3) 时间一致性：对比1m和5m周期（如果有）是否多周期共振。"
            "若缺少5m数据，请在理由中明确说明并降低置信度；\n"
            "4) 若属于阻力位缩量上涨或插针后的虚假拉升，必须给低分。\n"
            "请在 reason 中简要说明以上3个核心维度的结论。"
            "输出必须是 JSON：{\"score\": 8, \"reason\": \"理由\"}。"
        )

    async def _request_completion(self, user_prompt: str) -> str:
        """Call DeepSeek API and return assistant text content."""
        body = {
            "model": self._model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是一名拥有10年经验的加密货币顶级交易员，"
                        "擅长识别成交量陷阱与假突破。你必须优先进行量价背离检查、"
                        "影线压力测试和多周期一致性评估，并给出严格打分。"
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        timeout = httpx.Timeout(self._timeout_seconds)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(self._url, headers=headers, json=body)
            response.raise_for_status()
            payload = response.json()

        return payload["choices"][0]["message"]["content"]

    @staticmethod
    def _parse_response(content: str) -> dict[str, Any]:
        """Parse model JSON and normalize score."""
        parsed = json.loads(content)
        score = float(parsed["score"])
        reason = str(parsed["reason"])
        if score < 1:
            score = 1.0
        if score > 10:
            score = 10.0
        return {"score": score, "reason": reason}
