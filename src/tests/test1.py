import asyncio
import os
import pandas as pd
from loguru import logger

# 环境变量手动加载（防止路径问题）
from dotenv import load_dotenv
load_dotenv()

# 导入你写好的模块
from strategy.logic import BlackHorseStrategy
from ai_analyst.client import AIAnalyst

async def run_full_pipeline_test():
    logger.info("🚀 启动全链路压力测试：策略触发 + DeepSeek 审计")

    # 1. 构造“完美黑马”数据 (确保触发策略)
    data = {
        'timestamp': [
            pd.Timestamp('2026-04-25 14:00:00'),
            pd.Timestamp('2026-04-25 14:01:00'),
            pd.Timestamp('2026-04-25 14:02:00')
        ],
        'open': [100.0, 102.0, 105.0],
        'high': [103.0, 106.0, 110.0],
        'low': [99.0, 101.0, 104.0],
        'close': [102.0, 105.0, 109.5],
        'volume': [1000, 2000, 3500]
    }
    df = pd.DataFrame(data)

    # 2. 初始化策略引擎
    symbol = "SOL/USDT"
    strategy = BlackHorseStrategy(symbol=symbol, is_altcoin=True)
    
    # 3. 步骤一：本地策略计算
    logger.info(f"📊 步骤 1: 正在计算 {symbol} 的本地黑马信号...")
    signal = strategy.check_signal(df, is_altcoin=True)

    if not signal:
        logger.error("❌ 策略未触发，请检查 Mock 数据逻辑！")
        return

    logger.success(f"✅ 策略触发成功！实体涨幅: {signal.body_pct:.2f}%")

    # 4. 步骤二：AI 专家审计
    logger.info("🤖 步骤 2: 正在将信号推送至 DeepSeek 进行深度审计...")
    ai = AIAnalyst() # 确保你的 client.py 已经写好

    try:
        # 模拟 K 线上下文（实际中建议给 10 根以上）
        result = await ai.analyze_signal(symbol, signal, df)
        
        score = result.get("score", 0)
        reason = result.get("reason", "无理由")

        print("\n" + "="*50)
        print(f"🔥 最终决策报告 [{symbol}]")
        print(f"信号强度: {signal.body_pct:.2f}%")
        print(f"AI 评分 : {score}/10")
        print(f"AI 理由 : {reason}")
        print("="*50 + "\n")

        if score >= 7:
            logger.success("🚀 结论：高价值信号，建议立即推送警报！")
        else:
            logger.warning("🛡️ 结论：AI 判定风险较高，已拦截信号。")

    except Exception as e:
        logger.error(f"❌ AI 审计链路崩溃: {e}")

if __name__ == "__main__":
    # 处理 Windows 下的 ProactorEventLoop 问题（可选）
    try:
        asyncio.run(run_full_pipeline_test())
    except KeyboardInterrupt:
        pass