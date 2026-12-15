"""Stop reasons reported on run:finish."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from orchify import Agent, Tool, orchify_broker
from orchify.testing import (FakeLLM, Recorder, final, finish_payload,
                             tool_call)


def _run_agent(agent, user_input='hi', **kwargs):
    rec = Recorder()
    try:
        agent.run(user_input, **kwargs)
        payload = finish_payload(rec)
    finally:
        rec.close()
    return payload


def _echo_tool():
    return Tool(func=lambda q: f'echo:{q}', name='echo',
                description='Echo the input')


def test_answer_reason_for_a_normal_finish():
    payload = _run_agent(Agent('stop-answer', FakeLLM([[final('ok')]])))
    assert payload['stop_reason'] == 'answer'
    assert payload['stopped'] is False


def test_length_reason_when_the_model_reports_token_limit():
    step = {
        'final': {
            'content': 'cut off', 'reasoning': '', 'tool_calls': [],
            'finish_reason': 'length',
        },
    }
    payload = _run_agent(Agent('stop-length', FakeLLM([[step]])))
    assert payload['stop_reason'] == 'length'


def test_max_steps_reason_after_the_last_tool_round():
    llm = FakeLLM([[final('', tool_calls=[tool_call('echo', '{"q": "x"}')])]])
    agent = Agent('stop-steps', llm)
    agent.add_tool(_echo_tool())
    payload = _run_agent(agent, max_steps=1)
    assert payload['stop_reason'] == 'max_steps'
    assert payload['stopped'] is False
    assert payload['total_steps'] == 1


def test_stopped_reason_for_control_stop():
    llm = FakeLLM([[final('never')]])
    agent = Agent('stop-control', llm)

    def send_stop(event):
        orchify_broker.feedback('control:stop', run_id=event.run_id)

    binding = orchify_broker.register_hook('run:start', send_stop, owner='')
    try:
        payload = _run_agent(agent)
    finally:
        orchify_broker.remove_binding(binding)
    assert payload['stopped'] is True
    assert payload['stop_reason'] == 'stopped'
    assert llm.calls == []


def test_override_reason_for_control_override_answer():
    llm = FakeLLM([[final('never')]])
    agent = Agent('stop-override', llm)

    def send_override(event):
        orchify_broker.feedback(
            'control:override_answer', run_id=event.run_id,
            payload={'content': 'forced'},
        )

    binding = orchify_broker.register_hook('agent:start', send_override, owner='')
    try:
        payload = _run_agent(agent)
    finally:
        orchify_broker.remove_binding(binding)
    assert payload['stop_reason'] == 'override'
    assert payload['answer'] == 'forced'
    assert llm.calls == []


def test_budget_reason_takes_priority_when_the_cap_trips():
    step = {
        'final': {
            'content': 'over', 'reasoning': '', 'tool_calls': [],
            'prompt_tokens': 400, 'completion_tokens': 100,
            'total_tokens': 500,
        },
    }
    payload = _run_agent(
        Agent('stop-budget', FakeLLM([[step]]), budget_tokens=50),
        max_steps=3,
    )
    assert payload['stopped'] is True
    assert payload['stop_reason'] == 'budget'
    assert payload['budget']['exceeded'] is True
