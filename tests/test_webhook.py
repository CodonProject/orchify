import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from orchify import Agent
from orchify.testing import FakeLLM, Recorder, final, wait_finish, wait_until
from orchify.webhook import orchify_webhook


def test_webhook_posts_the_finish_event(monkeypatch):
    '''A finished run is POSTed once to ORCHIFY_WEBHOOK_URL with its secret.'''
    calls = []

    async def fake_post(url, headers, payload):
        calls.append((url, dict(headers), payload))
        return {}

    monkeypatch.setattr(orchify_webhook, 'post_json', fake_post)
    monkeypatch.setattr(orchify_webhook, 'url', 'https://hooks.test/run')
    monkeypatch.setattr(orchify_webhook, 'secret', 's3cret')

    rec = Recorder()
    agent = Agent(name='hooker', llm=FakeLLM([[final('done')]]))
    agent.run('hi')
    wait_finish(rec, timeout=5)
    wait_until(lambda: bool(calls), timeout=5)

    url, headers, payload = calls[0]
    assert url == 'https://hooks.test/run'
    assert headers['X-Webhook-Secret'] == 's3cret'
    assert payload['type'] == 'run:finish'
    assert payload['data']['payload']['answer'] == 'done'
    assert payload['id']
