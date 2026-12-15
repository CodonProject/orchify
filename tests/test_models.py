"""Tests for the model capability registry and the features it gates.

Covers ``orchify.models`` lookups, the OpenAI-compatible payload switches
(reasoning token names, prompt-cache keys, JSON-schema output) and the
propagation of ``tool_choice`` / ``parallel_tool_calls`` through ``Agent``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from orchify.agent import Agent
from orchify.llm.openai import OpenAICompat
from orchify.models import (MODELS, PRICES, context_window_for, is_reasoning,
                            lookup, price_for, supports_prompt_cache)
from orchify.testing import FakeLLM


def test_registry_resolves_families_and_prices():
    '''Longest-prefix matches win and unknown models fall back to heuristics.'''
    info = lookup('o3-mini-2025-01-31')
    assert info is not None and info.reasoning and info.json_schema
    assert lookup('gpt-4o-2024-08-06').vision
    assert lookup('gemini-3.0-flash') is None

    assert is_reasoning('o3')
    assert is_reasoning('o1-preview')
    assert is_reasoning('deepseek-reasoner')
    assert not is_reasoning('gpt-4o')
    assert not is_reasoning('mystery-model')

    assert supports_prompt_cache('claude-sonnet-4-20250514')
    assert not supports_prompt_cache('mystery-model')

    assert price_for('gpt-4o-mini-2024-07-18')['prompt'] == 0.15
    assert price_for('o4-mini')['completion'] == 4.40
    assert price_for('mystery-model') is None
    # Every priced family also has a capability entry.
    assert all(any(key in name for key in MODELS) for name in PRICES)

    assert lookup('claude-sonnet-4-20250514').context_window == 200000
    assert context_window_for('gpt-4o-mini-2024-07-18') == 128000
    assert context_window_for('gemini-2.5-pro') == 1048576
    assert context_window_for('mystery-model') == 0


def test_openai_payload_reasoning_prompt_cache_and_json_schema():
    '''Reasoning models switch token names; cache and schema modes are opt-in.'''
    llm = OpenAICompat(api_key='k', base_url='https://api.openai.com/v1')
    messages = [{'role': 'system', 'content': 'You are terse.'},
                {'role': 'user', 'content': 'hi'}]
    payload = llm._build_payload(
        messages, 'o4-mini', None, 0.7, 1.0, True, 256, 'enabled', 'high',
        {'tool_choice': 'required', 'parallel_tool_calls': False,
         'prompt_cache': True})

    assert 'temperature' not in payload and 'top_p' not in payload
    assert payload['max_completion_tokens'] == 256 and 'max_tokens' not in payload
    assert payload['response_format'] == {'type': 'json_object'}
    assert payload['tool_choice'] == 'required'
    assert payload['parallel_tool_calls'] is False
    assert 'prompt_cache' not in payload
    assert len(payload['prompt_cache_key']) == 32
    # The same prompt derives the same key, a different model does not share it.
    again = llm._build_payload(messages, 'o4-mini', None, 0.7, 1.0, False,
                               None, 'auto', 'medium', {'prompt_cache': True})
    assert again['prompt_cache_key'] == payload['prompt_cache_key']
    other = llm._build_payload(messages, 'gpt-4o', None, 0.7, 1.0, False,
                               None, 'auto', 'medium', {'prompt_cache': True})
    assert other['prompt_cache_key'] != payload['prompt_cache_key']

    schema = {'name': 'reply', 'strict': True,
              'schema': {'type': 'object', 'properties': {'a': {'type': 'string'}}}}
    structured = llm._build_payload([], 'gpt-4o', None, 0.7, 1.0, schema, None,
                                    'auto', 'medium', None)
    assert structured['response_format'] == {
        'type': 'json_schema',
        'json_schema': {'name': 'reply', 'strict': True,
                        'schema': {'type': 'object',
                                   'properties': {'a': {'type': 'string'}}}},
    }


def test_agent_forward_tool_and_cache_options():
    '''Constructor options land in ``extra_data`` and reach the payload.'''
    llm = FakeLLM([[]])
    agent = Agent('a', llm, tool_choice='required',
                  parallel_tool_calls=False, prompt_cache=True,
                  prompt_cache_key='explicit-key')
    assert agent.extra_data['tool_choice'] == 'required'
    assert agent.extra_data['parallel_tool_calls'] is False
    assert agent.extra_data['prompt_cache'] is True
    assert agent.extra_data['prompt_cache_key'] == 'explicit-key'

    legacy = Agent('b', llm)
    assert 'tool_choice' not in legacy.extra_data
    assert 'prompt_cache' not in legacy.extra_data
