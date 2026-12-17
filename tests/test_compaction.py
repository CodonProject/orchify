"""Generic compaction plugin: deterministic fitting with optional summaries."""

import asyncio

import pytest

from orchify import Agent, orchify_plugins
from orchify.plugins import CompactionError, CompactionPlugin
from orchify.plugins.compaction import (
    DEFAULT_ELIDE_MARKER,
    DEFAULT_DROP_MARKER,
)
from orchify.plugins.summarize import Summarizer
from orchify.testing import FakeLLM, final
from orchify.tokens import estimate_message, estimate_messages


def _conversation(turns=4, size=200):
    """A conversation with a system prompt and one tool call per turn."""
    messages = [{'role': 'system', 'content': 'You are a careful assistant.'}]
    for index in range(turns):
        messages.append({
            'role': 'user',
            'content': 'question %d ' % index + 'q' * size,
        })
        messages.append({
            'role': 'assistant',
            'content': '',
            'tool_calls': [{
                'id': 'call-%d' % index,
                'type': 'function',
                'function': {'name': 'lookup', 'arguments': '{"q": "x"}'},
            }],
        })
        messages.append({
            'role': 'tool',
            'tool_call_id': 'call-%d' % index,
            'name': 'lookup',
            'content': 'result %d ' % index + 'r' * size,
        })
        messages.append({
            'role': 'assistant',
            'content': 'answer %d ' % index + 'a' * size,
        })
    return messages


def test_no_op_within_budget():
    """A conversation that fits is returned untouched."""
    plugin = CompactionPlugin(max_prompt_tokens=100000, reserve_tokens=0)
    messages = _conversation(turns=1, size=20)
    result = plugin.compact(messages)

    assert result.changed is False
    assert result.messages == messages
    assert result.dropped == 0
    assert result.elided == 0


def test_pins_are_injected_after_the_system_prompt():
    """Pinned blocks become a protected system message and are not duplicated."""
    plugin = CompactionPlugin(max_prompt_tokens=100000, reserve_tokens=0)
    plugin.pin('task', 'Ship the feature.')
    plugin.pin('rules', 'Never leave the workspace.')
    messages = _conversation(turns=1, size=20)
    result = plugin.compact(messages)

    assert result.changed is True
    assert result.pinned is True
    assert result.messages[0] == messages[0]
    assert result.messages[1] == {
        'role': 'system',
        'content': 'Ship the feature.\n\nNever leave the workspace.',
    }
    assert result.messages[2:] == messages[1:]

    # Compacting an earlier result a second time must not duplicate the pin.
    again = plugin.compact(result.messages)
    assert again.changed is False
    assert again.messages == result.messages


def test_pin_order_is_stable_and_unpin_removes_a_block():
    """Replacing a pin keeps its position and unpin removes it."""
    plugin = CompactionPlugin(max_prompt_tokens=100000, reserve_tokens=0)
    plugin.pin('task', 'first')
    plugin.pin('rules', 'second')
    plugin.pin('task', 'replaced')
    messages = _conversation(turns=1, size=10)

    pinned = plugin.compact(messages).messages[1]['content']
    assert pinned == 'replaced\n\nsecond'

    assert plugin.unpin('task') is True
    assert plugin.compact(messages).messages[1]['content'] == 'second'
    assert plugin.unpin('missing') is False


def test_elision_replaces_only_old_tool_outputs():
    """The tool-result body becomes a marker; its tool_call_id is preserved."""
    messages = _conversation(turns=4, size=400)
    before = estimate_messages(messages)
    old_tool = messages[3]
    replacement = dict(old_tool)
    replacement['content'] = DEFAULT_ELIDE_MARKER.format(
        name='lookup', chars=len(old_tool['content'])
    )
    saving = estimate_message(old_tool) - estimate_message(replacement)
    budget = before - max(1, saving - 1)
    plugin = CompactionPlugin(
        max_prompt_tokens=budget, reserve_tokens=0,
        keep_recent=1, stages=('elide_tools',),
    )
    result = plugin.compact(messages)

    assert result.changed is True
    assert result.elided == 1
    assert result.dropped == 0
    assert result.after <= budget
    assert result.messages[3]['tool_call_id'] == 'call-0'
    assert result.messages[3]['content'].startswith('[tool output elided')
    # The newest turn stays verbatim, including its tool result.
    assert result.messages[-3]['content'] == messages[-3]['content']


def test_elision_falls_back_inside_keep_recent_turns():
    """A protected turn may still have oversized tool bodies elided."""
    messages = _conversation(turns=2, size=400)
    before = estimate_messages(messages)
    old_tool = messages[3]
    replacement = dict(old_tool)
    replacement['content'] = DEFAULT_ELIDE_MARKER.format(
        name='lookup', chars=len(old_tool['content'])
    )
    saving = estimate_message(old_tool) - estimate_message(replacement)
    budget = before - max(1, saving - 1)
    plugin = CompactionPlugin(
        max_prompt_tokens=budget, reserve_tokens=0,
        keep_recent=2, stages=('elide_tools',),
    )
    result = plugin.compact(messages)

    assert result.elided == 1
    assert result.after <= budget
    assert result.messages[3]['content'].startswith('[tool output elided')
    # The newest tool result is untouched when the fallback reached the target.
    assert result.messages[7]['content'] == messages[7]['content']


def test_drop_turns_keeps_tool_pairs_intact():
    """Whole turns are dropped and a marker is merged into the first kept user turn."""
    messages = _conversation(turns=4, size=200)
    before = estimate_messages(messages)
    plugin = CompactionPlugin(
        max_prompt_tokens=before // 2, reserve_tokens=0,
        keep_recent=1, stages=('drop_turns',),
    )
    result = plugin.compact(messages)

    assert result.changed is True
    assert result.dropped > 0
    assert result.after <= plugin.budget
    assert DEFAULT_DROP_MARKER.split('{', 1)[0] in result.messages[1]['content']
    assert result.messages[-1]['content'].startswith('answer 3')
    roles = [message.get('role') for message in result.messages]
    for first, second in zip(roles, roles[1:]):
        assert not (first == 'user' and second == 'user'), roles
    for position, message in enumerate(result.messages):
        if message.get('role') == 'assistant' and message.get('tool_calls'):
            following = result.messages[position + 1]
            assert following.get('role') == 'tool'
            assert following['tool_call_id'] == message['tool_calls'][0]['id']


def test_pins_survive_dropping_and_report_the_budget():
    """A pinned task is never dropped, even when old turns are removed."""
    messages = _conversation(turns=4, size=200)
    before = estimate_messages(messages)
    plugin = CompactionPlugin(
        max_prompt_tokens=before // 2, reserve_tokens=0,
        keep_recent=1, stages=('drop_turns',),
    )
    plugin.pin('task', 'TASK: keep this policy visible.')
    result = plugin.compact(messages)

    assert result.dropped > 0
    assert result.pinned is True
    assert any(
        message.get('role') == 'system'
        and 'TASK: keep this policy visible.' in str(message.get('content'))
        for message in result.messages
    )


def test_impossible_budget_raises_compaction_error():
    """Protected content that cannot fit reports a clear error."""
    plugin = CompactionPlugin(max_prompt_tokens=100, reserve_tokens=0)
    plugin.pin('huge', 'x' * 2000)
    with pytest.raises(CompactionError):
        plugin.compact(_conversation(turns=1, size=10))


def test_tool_schemas_count_against_the_budget():
    """A large tool schema leaves no room and fails closed."""
    plugin = CompactionPlugin(max_prompt_tokens=50, reserve_tokens=0)
    tools = [{
        'type': 'function',
        'function': {
            'name': 'lookup',
            'description': 'x' * 1000,
            'parameters': {'type': 'object', 'properties': {}},
        },
    }]
    with pytest.raises(CompactionError):
        plugin.compact(_conversation(turns=1, size=10), tools)


def test_loaded_tool_output_is_not_elided_again():
    """A second compaction pass leaves an existing elision marker unchanged."""
    messages = _conversation(turns=4, size=400)
    before = estimate_messages(messages)
    plugin = CompactionPlugin(
        max_prompt_tokens=before - 150, reserve_tokens=0,
        keep_recent=1, stages=('elide_tools',),
    )
    first = plugin.compact(messages)
    second = plugin.compact(first.messages)

    assert first.elided >= 1
    assert second.elided == 0
    assert second.messages == first.messages


def test_summary_replaces_dropped_turns():
    """The async path can recap dropped turns instead of only writing a marker."""
    messages = _conversation(turns=6, size=200)
    before = estimate_messages(messages)
    budget = before // 2
    summarizer = Summarizer(
        llm=FakeLLM([[final('RECAP: earlier work was done.')]])
    )
    plugin = CompactionPlugin(
        max_prompt_tokens=budget, reserve_tokens=0,
        target_tokens=max(1, budget - 100), keep_recent=1,
        stages=('elide_tools', 'drop_turns', 'summarize'),
        summarizer=summarizer,
    )
    result = asyncio.run(plugin.acompact(messages))

    assert result.dropped > 0
    assert result.summarized is True
    assert result.summary_fallback is False
    assert 'summarize' in result.stages
    assert any(
        'RECAP: earlier work was done.' in str(message.get('content'))
        for message in result.messages
        if message.get('role') == 'user'
    )


def test_summary_failure_falls_back_to_the_marker():
    """A failing summarizer degrades to the deterministic marker."""

    class Boom:
        async def asummarize(self, messages):
            raise RuntimeError('provider down')

    messages = _conversation(turns=6, size=200)
    before = estimate_messages(messages)
    plugin = CompactionPlugin(
        max_prompt_tokens=before // 2, reserve_tokens=0,
        keep_recent=1, stages=('drop_turns', 'summarize'),
        summarizer=Boom(),
    )
    result = asyncio.run(plugin.acompact(messages))

    assert result.dropped > 0
    assert result.summarized is False
    assert result.summary_fallback is True
    assert DEFAULT_DROP_MARKER.split('{', 1)[0] in result.messages[1]['content']
    assert 'provider down' not in result.messages[1]['content']


def test_trim_persists_only_non_system_messages():
    """Persist=True mirrors the compacted conversation through control feedback."""
    messages = _conversation(turns=4, size=200)
    before = estimate_messages(messages)
    plugin = CompactionPlugin(
        max_prompt_tokens=before // 2, reserve_tokens=0,
        keep_recent=1, persist=True,
    )
    calls = []

    def feedback(ftype, *, run_id=None, payload=None):
        calls.append((ftype, run_id, payload))
        return True

    plugin.feedback = feedback
    request = {'messages': messages, 'tools': None, 'run_id': 'run#1'}
    result = plugin.trim(request)

    assert result.changed is True
    assert request['messages'] is result.messages
    assert plugin.stats['requests'] == 1
    assert plugin.stats['compacted'] == 1
    assert len(calls) == 1
    ftype, run_id, payload = calls[0]
    assert ftype == 'control:update_messages'
    assert run_id == 'run#1'
    assert payload['op'] == 'replace'
    assert all(
        message.get('role') != 'system' for message in payload['messages']
    )


def test_plugin_runs_as_a_middleware_on_an_agent():
    """Agent(plugins=[...]) compacts the prompt before every model call."""
    plugin = CompactionPlugin(
        max_prompt_tokens=1000, reserve_tokens=0, keep_recent=1,
    )
    orchify_plugins.register(plugin)
    try:
        agent_llm = FakeLLM([[final('done')]])
        agent = Agent(
            name='compaction-run', llm=agent_llm, plugins=['compaction'],
        )
        for index in range(6):
            agent.messages.append({
                'role': 'user', 'content': 'q%d ' % index + 'x' * 400,
            })
            agent.messages.append({
                'role': 'assistant', 'content': 'a%d ' % index + 'y' * 400,
            })
        assert agent.ask('next') == 'done'

        sent = agent_llm.calls[-1]['messages']
        assert estimate_messages(sent) <= plugin.budget
        assert plugin.stats['compacted'] >= 1
    finally:
        orchify_plugins.unregister('compaction')
