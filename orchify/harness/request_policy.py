"""Opt-in request policies. Use one instance per dedicated LLM, Session(compaction=False)."""
from dataclasses import dataclass, field
import hashlib
import json
import time

from orchify.plugins.compaction import CompactionError, CompactionPlugin
from orchify.harness.records import project_records
from orchify.tokens import estimate_messages, estimate_tools


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


@dataclass
class RequestPolicy:
    window: int
    reserve: int
    prompt: str = 'minimal'
    stable: bool = False
    context: str = 'full'
    # Only application-controlled facts may be elevated to system pins.
    trusted_pins: dict = field(default_factory=dict)
    record_tool: str = ''
    record_mode: str = 'revision'
    ledger: list = field(default_factory=list, init=False)
    _growth: int = field(default=0, init=False)
    _previous: int = field(default=0, init=False)

    def __post_init__(self):
        if self.context not in ('full', 'fixed', 'adaptive') or not 0 < self.reserve < self.window:
            raise ValueError('Invalid context policy or window')
        if self.prompt not in ('minimal', 'structured', 'protocol'):
            raise ValueError('Invalid prompt policy')

    def layout(self, kwargs):
        data = dict(kwargs)
        messages = list(data['messages'])
        if self.prompt != 'minimal':
            rule = 'Check the goal, current constraints and supporting evidence before answering.'
            if self.prompt == 'protocol':
                rule += ' Return only the requested format, without commentary or Markdown.'
            if messages and messages[0]['role'] == 'system' and isinstance(messages[0]['content'], str):
                messages[0] = dict(messages[0], content=messages[0]['content'] + '\n' + rule)
            else:
                messages.insert(0, dict(role='system', content=rule))
        projection = 'off'
        if self.record_tool:
            messages, projection = project_records(messages, self.record_tool, self.record_mode)
        tools = data.get('tools')
        if self.stable and tools:
            tools = data['tools'] = sorted(tools, key=lambda t: t.get('function', t).get('name', ''))
        data['messages'] = messages
        return data, projection

    def prepare(self, kwargs):
        data, projection = self.layout(kwargs)
        messages, tools = data['messages'], data.get('tools')
        schema = estimate_tools(tools)
        limit = self.window - max(self.reserve, data.get('max_tokens') or 0) - schema
        before = estimate_messages(messages)
        if limit < 1:
            raise ValueError('Tool schema and output reserve exhaust window')
        trigger = limit
        if self.context == 'fixed':
            trigger = int(limit * .8)
        elif self.context == 'adaptive':
            if self._previous:
                self._growth = max(0, before - self._previous)
            trigger -= min(limit // 3, self._growth)
        self._previous = before
        stages = []
        if before > trigger and self.context != 'full':
            plugin = CompactionPlugin(max_prompt_tokens=trigger + schema, reserve_tokens=0,
                                      target_tokens=max(1, int(limit * .6)), keep_recent=1)
            for key, value in self.trusted_pins.items():
                plugin.pin(key, value)
            try:
                result = plugin.compact(messages, tools)
            except CompactionError:
                # A soft threshold must not reject an otherwise valid request.
                stages = ['protected']
            else:
                messages, stages = result.messages, result.stages
        after = estimate_messages(messages)
        data['messages'] = messages
        row = dict(projection=projection, before=before, after=after, schema=schema, limit=limit, trigger=trigger,
                   stages=stages, tools_hash=digest(tools), messages_hash=digest(messages),
                   status='overflow' if after > limit else 'prepared')
        self.ledger.append(row)
        if after > limit:
            raise ValueError('Estimated prompt exceeds reserved window')
        return data

    async def __call__(self, kwargs, next_request):
        start = time.monotonic()
        from orchify._meter import current_meter
        meter=current_meter.get()
        if meter is not None and meter.plugin is not None:
            # The session owns both request layout and compaction.
            async for event in next_request(kwargs):
                yield event
            return
        data = self.prepare(kwargs)
        row = self.ledger[-1]
        row['status'] = 'incomplete'
        try:
            async for event in next_request(data):
                if event.is_final:
                    f = event.final_status
                    row.update(status=f.finish_reason or 'complete', input=f.prompt_tokens,
                               output=f.completion_tokens, read=f.cache_read_tokens,
                               write=f.cache_write_tokens)
                yield event
        finally:
            row['seconds'] = time.monotonic() - start
