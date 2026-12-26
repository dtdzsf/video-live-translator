"""Curated domain glossary packs for instant professional video translation accuracy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GlossaryPack:
    key: str
    name: str
    description: str
    terms: dict[str, str]


GLOSSARY_PACKS: dict[str, GlossaryPack] = {
    "ai_llm": GlossaryPack(
        key="ai_llm",
        name="AI / 大模型 / Agent",
        description="大模型架构、推理优化、提示词工程与智能体核心术语",
        terms={
            "Token": "词元 (Token)",
            "Context Window": "上下文窗口",
            "Hallucination": "幻觉",
            "Quantization": "量化",
            "RAG": "检索增强生成 (RAG)",
            "Fine-tuning": "微调",
            "Prompt Engineering": "提示词工程",
            "KV Cache": "KV 缓存",
            "Inference": "推理",
            "Distillation": "模型蒸馏",
            "LoRA": "低秩适配 (LoRA)",
            "RLHF": "基于人类反馈的强化学习 (RLHF)",
            "Agentic Loop": "智能体循环",
            "Tool Call": "工具调用",
            "MCP": "模型上下文协议 (MCP)",
            "Embedding": "向量嵌入",
            "Attention Mechanism": "注意力机制",
            "Throughput": "吞吐量",
        },
    ),
    "software_dev": GlossaryPack(
        key="software_dev",
        name="软件工程 / 后端架构",
        description="分布式系统、并发编程、云原生与性能工程高频术语",
        terms={
            "Idempotent": "幂等",
            "Latency": "延迟",
            "Race Condition": "竞态条件",
            "Deadlock": "死锁",
            "Backpressure": "背压",
            "Sharding": "分片",
            "Zero-copy": "零拷贝",
            "Circuit Breaker": "熔断器",
            "Dependency Injection": "依赖注入",
            "Eventual Consistency": "最终一致性",
            "Sidecar": "边车容器 (Sidecar)",
            "Middleware": "中间件",
            "Observability": "可观测性",
            "Graceful Shutdown": "优雅停机",
            "Rate Limiting": "限流",
        },
    ),
    "finance_econ": GlossaryPack(
        key="finance_econ",
        name="金融 / 投资 / 宏观经济",
        description="财报分析、宏观货币政策与二级市场常用术语",
        terms={
            "Quantitative Easing": "量化宽松",
            "Yield Curve": "收益率曲线",
            "Liquidity": "流动性",
            "Inflation": "通货膨胀",
            "Hedge": "对冲",
            "Volatility": "波动率",
            "Valuation": "估值",
            "Free Cash Flow": "自由现金流",
            "Arbitrage": "套利",
            "Basis Points": "基点",
            "Guidance": "业绩指引",
            "Drawdown": "回撤",
        },
    ),
    "gaming_acg": GlossaryPack(
        key="gaming_acg",
        name="游戏 / 动漫 / 直播",
        description="海外游戏实况、电竞解说与番剧高频表达",
        terms={
            "Buff": "增益 (Buff)",
            "Debuff": "减益 (Debuff)",
            "Nerf": "削弱",
            "Meta": "当前版本强势套路 (Meta)",
            "DPS": "每秒伤害 (DPS)",
            "AoE": "范围伤害 (AoE)",
            "Cooldown": "冷却时间 (CD)",
            "Hitbox": "受击判定框",
            "Speedrun": "速通",
            "Gacha": "抽卡",
            "Cliffhanger": "悬念结尾",
            "Plot Twist": "剧情反转",
        },
    ),
}


def list_glossary_packs() -> list[dict[str, Any]]:
    return [
        {
            "key": p.key,
            "name": p.name,
            "description": p.description,
            "term_count": len(p.terms),
        }
        for p in GLOSSARY_PACKS.values()
    ]


def get_glossary_pack(key: str) -> GlossaryPack:
    norm = (key or "").strip().lower()
    if norm not in GLOSSARY_PACKS:
        valid = ", ".join(GLOSSARY_PACKS.keys())
        raise ValueError(f"未知术语包 '{key}'，可选: {valid}")
    return GLOSSARY_PACKS[norm]
