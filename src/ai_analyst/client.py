"""AI analyst client for signal-quality filtering."""

from __future__ import annotations\

from typing import Any
import pandas as pd
import json
import os
import dataclasses
import httpx
from loguru import logger
from datetime import datetime


class AIAnalyst:
    """Asynchronous AI analyst client using DeepSeek API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        proxy_url: str | None = "http://127.0.0.1:7897", # 建议与 DataPump 的代理保持一致
        model: str = "deepseek-chat",
        timeout_seconds: float = 20.0,
    ) -> None:
        """
        初始化 DeepSeek AI 分析客户端。

        Args:
            api_key: DeepSeek API 密钥。若为 None，则自动从 .env 或环境变量中读取。
            proxy_url: 代理地址。若在中国大陆境内使用，且开启了系统代理，请务必传入此参数。
            model: 使用的模型名称，默认为 deepseek-chat。
            timeout_seconds: 请求超时时间。
        """
        # 1. 密钥加载逻辑：传参优先，环境变量次之
        resolved_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not resolved_key:
            logger.error("未找到 DEEPSEEK_API_KEY！请检查 .env 文件或系统环境变量。")
            raise ValueError("DEEPSEEK_API_KEY is missing")

        # 2. 参数合法性校验
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds 必须是正数")

        # 3. 成员变量赋值
        self._api_key = resolved_key
        self._model = model
        self._proxy_url = proxy_url
        self._timeout_seconds = timeout_seconds
        self._url = "https://api.deepseek.com/chat/completions"

        # 4. 打印初始化成功日志，方便调试
        logger.info(
            "AIAnalyst 已就绪 | 模型: {} | 代理: {}", 
            self._model, 
            self._proxy_url if self._proxy_url else "直连模式"
        )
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
        signal_data: Any,
        df_context: pd.DataFrame,
    ) -> str:
        """格式化用户提示词，递归处理所有非 JSON 类型。"""
        import json
        import dataclasses
        from datetime import datetime

        # 1. 递归清洗函数：处理所有嵌套的非基础类型
        def _recursive_clean(obj):
            if dataclasses.is_dataclass(obj):
                return _recursive_clean(dataclasses.asdict(obj))
            if isinstance(obj, (pd.Timestamp, datetime)):
                return str(obj)
            if hasattr(obj, "item"): # 处理 numpy.float64 等
                return obj.item()
            if isinstance(obj, dict):
                return {k: _recursive_clean(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_recursive_clean(i) for i in obj]
            return obj

        # 2. 彻底清洗信号数据并转为 JSON 字符串
        # 确保这里用的是清洗后的结果！
        clean_signal = _recursive_clean(signal_data)
        signal_json_text = json.dumps(clean_signal, ensure_ascii=False)

        # 3. 处理 K 线数据
        required_cols = {"timestamp", "open", "high", "low", "close", "volume"}
        missing_cols = required_cols - set(df_context.columns)
        if missing_cols:
            raise ValueError(f"df_context 缺失必要列: {sorted(missing_cols)}")

        rows = df_context.tail(10).copy()
        kline_lines = []
        for _, row in rows.iterrows():
            # 显式将时间戳转为字符串，防止 f-string 隐式转换失败
            ts_val = str(row['timestamp'])
            kline_lines.append(
                f"ts={ts_val} | o={float(row['open']):.6f} | h={float(row['high']):.6f} | "
                f"l={float(row['low']):.6f} | c={float(row['close']):.6f} | v={float(row['volume']):.2f}"
            )
        kline_text = "\n".join(kline_lines)

        # 4. 构建最终返回给 DeepSeek 的提示词
        return (
            f"交易对: {symbol}\n\n"
            f"### 信号详情 (signal_data):\n"
            f"```json\n{signal_json_text}\n```\n\n"
            f"### 历史 K 线 (最近 10 根):\n"
            f"```text\n{kline_text}\n```\n\n"
            "---\n"
            "作为资深交易专家，请评估该黑马信号。核心要求：\n"
            "1) 检查量价背离：价格涨幅是否由成交量支撑？\n"
            "2) 影线分析：是否存在长上影线（抛压）？\n"
            "3) 真实性判定：过滤虚假插针后的拉升。\n\n"
            "必须返回 JSON：{\"score\": 评分, \"reason\": \"简要理由\"}"
        )
    async def _request_completion(self, user_prompt: str) -> str:
        body = {
            "model": self._model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system", 
                    "content": "你是一名资深交易专家。请按 JSON 格式输出评估结果。"
                },
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        # [核心改动] 1. 确保代理地址使用 IP 形式
        proxy_addr = "http://127.0.0.1:7897"

        # 2. 使用更兼容的配置启动客户端
        async with httpx.AsyncClient(
            proxy=proxy_addr,
            verify=False,    # [临时调试] 禁用 SSL 验证，防止 Anaconda 证书冲突
            timeout=30.0     # 给 AI 响应留足时间
        ) as client:
            try:
                response = await client.post(self._url, headers=headers, json=body)
                
                if response.status_code != 200:
                    logger.error(f"DeepSeek 返回了错误状态码: {response.status_code}")
                    logger.error(f"响应内容: {response.text}")
                
                response.raise_for_status()
                payload = response.json()
                return payload["choices"][0]["message"]["content"]

            except httpx.ConnectError as e:
                logger.error(f"Python 依然无法连接代理！这可能是因为防火墙拦截了 Python 进程。请检查系统防火墙是否放行了 python.exe。具体错误: {e}")
                raise
            except Exception as e:
                logger.error(f"AI 请求发生非网络错误: {type(e).__name__} - {e}")
                raise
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
