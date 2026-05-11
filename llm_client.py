"""
llm_client.py

统一封装 DeepSeek / Qwen 调用，给 Agent 或其他模块使用。

依赖:
    pip install openai python-dotenv
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Dict, Literal, Any, Optional

from openai import OpenAI  # openai==2.x
from dotenv import load_dotenv

load_dotenv()  


# 当前支持的 LLM 提供方
Provider = Literal["deepseek", "qwen"]


@dataclass
class LLMConfig:
    """LLM 配置，用于 chat() 统一调用。"""
    provider: Provider          # "deepseek" 或 "qwen"
    model: str                  # 如 "deepseek-chat" / "deepseek-reasoner" / "qwen-plus"
    api_key: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 1024


def _get_base_url(provider: Provider) -> str:
    """根据 provider 返回对应的 base_url。"""
    if provider == "deepseek":
        # DeepSeek OpenAI 兼容接口
        return "https://api.deepseek.com"
    elif provider == "qwen":
        # 通义千问 OpenAI 兼容接口
        return "https://dashscope.aliyuncs.com/compatible-mode/v1"
    else:
        raise ValueError(f"Unknown provider: {provider}")


def _create_client(cfg: LLMConfig) -> OpenAI:
    """根据配置创建一个 OpenAI 兼容 client。"""
    base_url = _get_base_url(cfg.provider)

    # 优先使用 cfg.api_key，否则从环境变量读取
    if cfg.api_key:
        api_key = cfg.api_key
    else:
        if cfg.provider == "deepseek":
            api_key = os.getenv("DEEPSEEK_API_KEY")
        else:  # qwen
            api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")

    if not api_key:
        raise RuntimeError(
            f"API key for provider '{cfg.provider}' is not set. "
            f"Please set environment variable "
            f"{'DEEPSEEK_API_KEY' if cfg.provider == 'deepseek' else 'QWEN_API_KEY or DASHSCOPE_API_KEY'}."
        )

    return OpenAI(api_key=api_key, base_url=base_url)


def chat(
    messages: List[Dict[str, str]],
    cfg: LLMConfig,
    extra_params: Optional[Dict[str, Any]] = None,
) -> str:
    """
    统一的 Chat 调用函数。

    参数:
        messages: OpenAI 格式的消息列表:
            [{"role": "system"|"user"|"assistant", "content": "..."}]
        cfg: LLMConfig，包含 provider/model/temperature 等
        extra_params: 额外透传参数，比如 top_p, stop 等

    返回:
        第一个候选的 message.content 字符串
    """
    client = _create_client(cfg)

    params: Dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }
    if extra_params:
        params.update(extra_params)

    resp = client.chat.completions.create(**params)

    return resp.choices[0].message.content


# ----------------- 下面是两个便捷封装：直接传字符串 -----------------

def deepseek_chat(
    user_content: str,
    system_prompt: str = "You are a helpful assistant.",
    model: str = "deepseek-chat",
    **kwargs: Any,
) -> str:
    """
    使用 DeepSeek 的便捷接口。

    示例:
        reply = deepseek_chat("用一句话介绍一下你自己。")
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    cfg = LLMConfig(provider="deepseek", model=model)
    return chat(messages, cfg, extra_params=kwargs)


def qwen_chat(
    user_content: str,
    system_prompt: str = "You are a helpful assistant.",
    model: str = "qwen-plus",
    **kwargs: Any,
) -> str:
    """
    使用通义千问的便捷接口（需要配置 QWEN_API_KEY）。

    示例:
        reply = qwen_chat("帮我总结这段话。")
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    cfg = LLMConfig(provider="qwen", model=model)
    return chat(messages, cfg, extra_params=kwargs)
