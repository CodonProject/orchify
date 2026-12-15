"""Model capability and price registry.

The library talks to many providers through one compatibility layer, so the few
behavioural differences that matter (reasoning models reject ``temperature`` and
``max_tokens``, some support a prompt cache, JSON-schema output) should live in
one table instead of ad-hoc ``startswith`` checks scattered across adapters.

Every entry is advisory: unknown models fall back to the historical heuristics
(``o1``/``o3`` prefixes are reasoning models), so a new provider still works
without a registry update.
"""

from dataclasses import dataclass
from typing import Dict, Optional

__all__ = ['ModelInfo', 'MODELS', 'PRICES', 'lookup', 'is_reasoning',
           'supports_prompt_cache', 'context_window_for', 'price_for']


@dataclass(frozen=True)
class ModelInfo:
    """Capabilities of one model family.

    Attributes:
        reasoning (bool): Rejects ``temperature``/``top_p`` and ``max_tokens``.
        vision (bool): Accepts image parts.
        json_schema (bool): Supports strict JSON-schema structured output.
        prompt_cache (bool): Provider bills repeat prefixes at a cache rate.
        context_window (int): Total input-token window; 0 when unknown.
        max_output (int): Output-token ceiling; 0 when unknown.
    """

    reasoning: bool = False
    vision: bool = False
    json_schema: bool = False
    prompt_cache: bool = False
    context_window: int = 0
    max_output: int = 0


#: USD per 1M tokens: ``prompt``, ``completion`` and ``cache_hit``.
PRICES: Dict[str, Dict[str, float]] = {
    'gpt-4o-mini': {'prompt': 0.15, 'completion': 0.60, 'cache_hit': 0.075},
    'gpt-4o': {'prompt': 2.50, 'completion': 10.00, 'cache_hit': 1.25},
    'o1': {'prompt': 15.00, 'completion': 60.00, 'cache_hit': 7.50},
    'o3': {'prompt': 2.00, 'completion': 8.00, 'cache_hit': 0.50},
    'o3-mini': {'prompt': 1.10, 'completion': 4.40, 'cache_hit': 0.55},
    'o4-mini': {'prompt': 1.10, 'completion': 4.40, 'cache_hit': 0.275},
    'deepseek-chat': {'prompt': 0.27, 'completion': 1.10, 'cache_hit': 0.07},
    'deepseek-reasoner': {'prompt': 0.55, 'completion': 2.19, 'cache_hit': 0.14},
    'claude-3-5-sonnet': {'prompt': 3.00, 'completion': 15.00, 'cache_hit': 0.30},
    'claude-3-7-sonnet': {'prompt': 3.00, 'completion': 15.00, 'cache_hit': 0.30},
    'claude-sonnet-4': {'prompt': 3.00, 'completion': 15.00, 'cache_hit': 0.30},
    'claude-opus-4': {'prompt': 15.00, 'completion': 75.00, 'cache_hit': 1.50},
    'gemini-2.5-pro': {'prompt': 1.25, 'completion': 10.00, 'cache_hit': 0.315},
    'gemini-2.5-flash': {'prompt': 0.30, 'completion': 2.50, 'cache_hit': 0.075},
}

#: Longest-prefix match wins, so ordered roughly specific -> generic.
MODELS: Dict[str, ModelInfo] = {
    'gpt-4o-mini': ModelInfo(vision=True, json_schema=True, prompt_cache=True,
                             context_window=128000, max_output=16384),
    'gpt-4o': ModelInfo(vision=True, json_schema=True, prompt_cache=True,
                        context_window=128000, max_output=16384),
    'o1': ModelInfo(reasoning=True, vision=True, json_schema=True,
                    prompt_cache=True, context_window=200000, max_output=100000),
    'o3-mini': ModelInfo(reasoning=True, json_schema=True, prompt_cache=True,
                         context_window=200000, max_output=100000),
    'o3': ModelInfo(reasoning=True, vision=True, json_schema=True,
                    prompt_cache=True, context_window=200000, max_output=100000),
    'o4-mini': ModelInfo(reasoning=True, vision=True, json_schema=True,
                         prompt_cache=True, context_window=200000,
                         max_output=100000),
    'deepseek-chat': ModelInfo(json_schema=True, prompt_cache=True,
                               context_window=64000, max_output=8192),
    'deepseek-reasoner': ModelInfo(reasoning=True, json_schema=True,
                                   prompt_cache=True, context_window=64000,
                                   max_output=65536),
    'claude-3-5-sonnet': ModelInfo(vision=True, prompt_cache=True,
                                   context_window=200000, max_output=8192),
    'claude-3-7-sonnet': ModelInfo(vision=True, prompt_cache=True,
                                   context_window=200000, max_output=64000),
    'claude-sonnet-4': ModelInfo(vision=True, prompt_cache=True,
                                 context_window=200000, max_output=64000),
    'claude-opus-4': ModelInfo(vision=True, prompt_cache=True,
                               context_window=200000, max_output=32000),
    'gemini-2.5-pro': ModelInfo(vision=True, json_schema=True, prompt_cache=True,
                                context_window=1048576, max_output=65536),
    'gemini-2.5-flash': ModelInfo(vision=True, json_schema=True, prompt_cache=True,
                                  context_window=1048576, max_output=65536),
}


def lookup(model: Optional[str]) -> Optional[ModelInfo]:
    """Return the registry entry for a model id, longest prefix first.

    Args:
        model (Optional[str]): Model id such as ``'o3-mini-2025-01-31'``.

    Returns:
        Optional[ModelInfo]: The best match, or None for unknown models.
    """
    name = (model or '').lower()
    if not name:
        return None
    best: Optional[ModelInfo] = None
    best_len = 0
    for key, info in MODELS.items():
        if key in name and len(key) > best_len:
            best, best_len = info, len(key)
    return best


def is_reasoning(model: Optional[str]) -> bool:
    """Whether a model id names a reasoning model.

    Args:
        model (Optional[str]): Model id.

    Returns:
        bool: True for registered reasoning models and the ``o1``/``o3`` prefixes.
    """
    info = lookup(model)
    if info is not None:
        return info.reasoning
    return (model or '').lower().startswith(('o1', 'o3'))


def supports_prompt_cache(model: Optional[str]) -> bool:
    """Whether a model bills repeated prefixes at a cache rate.

    Args:
        model (Optional[str]): Model id.

    Returns:
        bool: True when the registry knows the model supports caching.
    """
    info = lookup(model)
    return bool(info and info.prompt_cache)


def price_for(model: Optional[str]) -> Optional[Dict[str, float]]:
    """Return the default USD prices for a model.

    Args:
        model (Optional[str]): Model id.

    Returns:
        Optional[Dict[str, float]]: ``prompt``/``completion``/``cache_hit`` per
        1M tokens, or None when the model is unknown.
    """
    name = (model or '').lower()
    for key in sorted(PRICES, key=len, reverse=True):
        if key in name:
            return dict(PRICES[key])
    return None


def context_window_for(model: Optional[str]) -> int:
    """Return the model's input-token window, or 0 when unknown.

    Args:
        model (Optional[str]): Model id such as ``'claude-sonnet-4'``.

    Returns:
        int: The registry's advisory input window. Callers that need a hard
        limit should treat 0 as "must be configured explicitly".
    """
    info = lookup(model)
    return int(info.context_window) if info is not None else 0
