'''Generic compaction plugin: keep prompts inside a token budget.

The plugin installs an LLM middleware that measures every outgoing request
against a budget and, when it overflows, compacts the conversation in a fixed,
deterministic order:

1. ``elide_tools`` replaces the text of old tool results with a short marker.
   The tool message keeps its role, name and ``tool_call_id``, so a tool call
   and its result are never separated.
2. ``drop_turns`` drops the oldest whole turns.  A one-message marker records
   how many messages and tokens were removed.
3. ``summarize`` (optional, asynchronous path only) replaces that marker with a
   recap of the dropped turns.  A missing or failing summarizer falls back to
   the deterministic marker.

The newest turns are always protected, as are the leading system messages and
any pinned blocks registered with :meth:`CompactionPlugin.pin`.  Pins are
plugin-owned system messages injected at the head of the request; they are
never written back into the agent's message history by ``persist=True``.

The plugin is generic: it knows nothing about workspaces or coding tools.  An
application decides what to pin (for example the current task and the active
permission rules) and what budget to use.

Example::

    from orchify import Agent, orchify_plugins
    from orchify.plugins import CompactionPlugin

    plugin = CompactionPlugin(max_prompt_tokens=16000, keep_recent=2,
                              persist=True)
    plugin.pin('rules', 'Never write outside the workspace.')
    orchify_plugins.register(plugin)
    agent = Agent(name='assistant', plugins=['compaction'])
'''

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from orchify.llm.base import Middleware
from orchify.plugin import Plugin
from orchify.tokens import estimate_message, estimate_messages, estimate_tools

DEFAULT_MAX_PROMPT_TOKENS = 32000
DEFAULT_RESERVE_TOKENS = 1024
DEFAULT_DROP_MARKER = (
    '[context compacted: {count} earlier message(s), about {tokens} tokens, '
    'were dropped to fit the context window]'
)
DEFAULT_ELIDE_MARKER = (
    '[tool output elided to fit the context window: {name}, {chars} characters]'
)

VALID_STAGES = ('elide_tools', 'drop_turns', 'summarize')


class CompactionError(RuntimeError):
    '''Raised when the protected content alone exceeds the prompt budget.'''


@dataclass
class CompactionResult:
    '''Outcome of one compaction pass.

    Attributes:
        messages (List[dict]): The fitted prompt, including injected pins.
        dropped (int): How many messages were removed.
        dropped_tokens (int): Estimated tokens in the removed messages.
        elided (int): How many old tool results were replaced by markers.
        elided_tokens (int): Estimated tokens saved by elision.
        before (int): Estimated prompt tokens before compaction.
        after (int): Estimated prompt tokens after compaction.
        budget (int): Message budget (max prompt tokens minus reserve and tool
            schemas).
        target (int): Budget the deterministic stages tried to reach.
        changed (bool): True when the returned messages differ from the input.
        stages (List[str]): Stages that changed the prompt.
        summarized (bool): True when the dropped turns were replaced by a recap.
        summary_fallback (bool): True when summarization was requested but the
            deterministic marker was used instead.
        pinned (bool): True when pinned blocks were injected.
    '''

    messages: List[dict] = field(default_factory=list)
    dropped: int = 0
    dropped_tokens: int = 0
    elided: int = 0
    elided_tokens: int = 0
    before: int = 0
    after: int = 0
    budget: int = 0
    target: int = 0
    changed: bool = False
    stages: List[str] = field(default_factory=list)
    summarized: bool = False
    summary_fallback: bool = False
    pinned: bool = False

    def as_dict(self) -> Dict[str, Any]:
        '''Return the result as a plain dict, without the message bodies.'''
        return {
            'dropped': self.dropped,
            'dropped_tokens': self.dropped_tokens,
            'elided': self.elided,
            'elided_tokens': self.elided_tokens,
            'before': self.before,
            'after': self.after,
            'budget': self.budget,
            'target': self.target,
            'changed': self.changed,
            'stages': list(self.stages),
            'summarized': self.summarized,
            'summary_fallback': self.summary_fallback,
            'pinned': self.pinned,
        }


@dataclass
class _Build:
    '''Intermediate result of the deterministic compaction pipeline.'''

    original: List[dict]
    prefix: List[dict]
    rest: List[dict]
    before: int
    budget: int
    target: int
    dropped_messages: List[dict] = field(default_factory=list)
    elided: int = 0
    elided_tokens: int = 0
    dropped: int = 0
    dropped_tokens: int = 0
    stages: List[str] = field(default_factory=list)


def _is_role(message: Any, role: str) -> bool:
    '''True when ``message`` is a dict with the given role.'''
    return isinstance(message, dict) and message.get('role') == role


def _content_text(message: dict) -> str:
    '''Best-effort string content of one message.'''
    content = message.get('content') if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if content is None:
        return ''
    try:
        return json.dumps(content, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(content)


def _split_system_prefix(messages: Sequence[dict]) -> Tuple[List[dict], List[dict]]:
    '''Split leading system messages from the rest of the conversation.'''
    index = 0
    for message in messages:
        if not _is_role(message, 'system'):
            break
        index += 1
    return list(messages[:index]), list(messages[index:])


def _group_turns(messages: Sequence[dict]) -> List[List[dict]]:
    '''Group messages into turns that must stay together.

    A turn starts at a ``user`` message (or a system message in the middle of
    the conversation) and swallows everything after it until the next such
    message, which keeps an assistant message with ``tool_calls`` attached to
    the ``tool`` results that answer it.
    '''
    turns: List[List[dict]] = []
    current: List[dict] = []
    for message in messages:
        role = message.get('role') if isinstance(message, dict) else None
        if (role == 'user' or role == 'system') and current:
            turns.append(current)
            current = [message]
        else:
            current.append(message)
    if current:
        turns.append(current)
    return turns


class CompactionPlugin(Plugin):
    '''Deterministic context compaction with optional LLM summaries.

    Attributes:
        max_prompt_tokens (int): Budget for one outgoing prompt, tool schemas
            included.
        reserve_tokens (int): Headroom kept free for the response and estimate
            error.
        keep_recent (int): Number of newest turns that always survive.  At least
            the newest turn is always kept.
        keep_system (bool): Keep the leading system prompt.
        stages (tuple): Enabled stages from :data:`VALID_STAGES`.
        persist (bool): Write compacted history back to the agent.
        stats (Dict[str, Any]): Running counters for observability.
    '''

    name = 'compaction'
    version = '0.1.0'
    description = 'Fit prompts into a token budget with deterministic elision and turn dropping.'
    tags = ('context', 'cost', 'prompt')

    def __init__(
        self,
        broker=None,
        *,
        max_prompt_tokens: int = DEFAULT_MAX_PROMPT_TOKENS,
        reserve_tokens: int = DEFAULT_RESERVE_TOKENS,
        target_tokens: Optional[int] = None,
        keep_recent: int = 2,
        keep_system: bool = True,
        stages: Sequence[str] = ('elide_tools', 'drop_turns'),
        persist: bool = False,
        drop_marker: str = DEFAULT_DROP_MARKER,
        elide_marker: str = DEFAULT_ELIDE_MARKER,
        summarizer: Optional[Any] = None,
    ):
        '''Create the plugin.

        Args:
            broker (Optional[Broker]): Broker to attach to; defaults to the shared
                one.
            max_prompt_tokens (int): Prompt budget in tokens.
            reserve_tokens (int): Tokens kept free on top of the budget.
            target_tokens (Optional[int]): Message-token target used after
                compaction triggers; defaults to the full message budget.
            keep_recent (int): Newest turns never dropped or elided, on top of
                always keeping the newest turn (0 still keeps one).
            keep_system (bool): Always keep leading system messages.
            stages (Sequence[str]): Compaction stages to enable.  Order is fixed:
                elision runs before dropping/summarizing.
            persist (bool): Mirror the compacted history into the agent's
                history.
            drop_marker (str): Template for dropped-turn notes; ``{count}`` and
                ``{tokens}`` are available.
            elide_marker (str): Template for elided tool results; ``{name}`` and
                ``{chars}`` are available.
            summarizer (Optional[Any]): Object with an async ``asummarize`` (or
                sync ``summarize``) method used by the ``summarize`` stage.

        Raises:
            ValueError: When a stage or token setting is invalid.
        '''
        super().__init__(broker=broker)
        self.max_prompt_tokens = max(1, int(max_prompt_tokens))
        self.reserve_tokens = max(0, int(reserve_tokens))
        self.target_tokens = None if not target_tokens else int(target_tokens)
        if self.target_tokens is not None and self.target_tokens <= 0:
            raise ValueError('target_tokens must be a positive integer')
        self.keep_recent = max(0, int(keep_recent))
        self.keep_system = bool(keep_system)
        if isinstance(stages, str):
            stages = (stages,)
        normalised = tuple(dict.fromkeys(str(stage) for stage in stages))
        unknown = [stage for stage in normalised if stage not in VALID_STAGES]
        if unknown:
            raise ValueError(
                f'Unknown compaction stage(s) {unknown}; expected one of {VALID_STAGES}.'
            )
        self.stages = normalised
        self.persist = bool(persist)
        self.drop_marker = drop_marker
        self.elide_marker = elide_marker
        self.summarizer = summarizer
        self._pins: Dict[str, str] = {}
        self._persisted: Dict[str, str] = {}
        self._drop_prefix = self._marker_prefix(drop_marker)
        self._elide_prefix = self._marker_prefix(elide_marker)
        self.stats: Dict[str, Any] = {
            'requests': 0,
            'compacted': 0,
            'elided_messages': 0,
            'dropped_messages': 0,
            'saved_tokens': 0,
            'summaries': 0,
            'fallbacks': 0,
            'last': {},
        }
        self._middleware = _CompactionMiddleware(self)

    @staticmethod
    def _marker_prefix(marker: str) -> str:
        '''Return the fixed text before a marker's first placeholder.'''
        text = str(marker or '')
        return text.split('{', 1)[0]

    @property
    def budget(self) -> int:
        '''Effective prompt budget in tokens, excluding tool schemas.'''
        return max(1, self.max_prompt_tokens - self.reserve_tokens)

    @property
    def pins(self) -> Dict[str, str]:
        '''A copy of the pinned blocks, keyed by registration name.'''
        return dict(self._pins)

    def pin(self, key: str, content: str) -> 'CompactionPlugin':
        '''Register or replace one protected system block.

        Replacing a pin keeps its original position.  Pins are injected at the
        head of every outgoing request and are never summarised or dropped.

        Args:
            key (str): Stable name for the block.
            content (str): Text of the block.

        Returns:
            CompactionPlugin: This plugin, for chaining.

        Raises:
            ValueError: When ``key`` is empty.
        '''
        name = str(key or '').strip()
        if not name:
            raise ValueError('pin() requires a non-empty key')
        self._pins[name] = str(content or '')
        return self

    def unpin(self, key: str) -> bool:
        '''Remove a pinned block; returns True when it existed.'''
        return self._pins.pop(str(key), None) is not None

    def clear_pins(self) -> None:
        '''Remove every pinned block.'''
        self._pins.clear()

    def _pins_text(self) -> str:
        '''Render all non-empty pins into one system block.'''
        parts = [text for text in self._pins.values() if text]
        return '\n\n'.join(parts)

    def on_load(self) -> None:
        '''Install the middleware on the shared LLM, or defer until ``bind``.'''
        self.middleware(self._middleware)

    def _elide_turns(
        self,
        build: _Build,
        turns: List[List[dict]],
        protected: set,
        total: int,
        target: int,
    ) -> int:
        '''Replace elidable tool bodies until ``total`` reaches ``target``.'''
        for index, turn in enumerate(turns):
            if index in protected:
                continue
            for position, message in enumerate(turn):
                if total <= target:
                    break
                if not _is_role(message, 'tool'):
                    continue
                content = _content_text(message)
                if not content or (
                    self._elide_prefix and content.startswith(self._elide_prefix)
                ):
                    continue
                name = str(message.get('name') or 'tool')
                try:
                    marker = self.elide_marker.format(name=name, chars=len(content))
                except (KeyError, IndexError, ValueError):
                    marker = DEFAULT_ELIDE_MARKER.format(name=name, chars=len(content))
                if not marker or len(marker) >= len(content):
                    continue
                replacement = dict(message)
                replacement['content'] = marker
                saving = estimate_message(message) - estimate_message(replacement)
                if saving <= 0:
                    continue
                turn[position] = replacement
                total -= saving
                build.elided += 1
                build.elided_tokens += saving
            if total <= target:
                break
        return total

    def _build(self, messages: Sequence[dict], tools: Optional[list]) -> _Build:
        '''Run the deterministic stages and return their plan.

        This method never calls an LLM.  The caller can turn the resulting
        dropped-message list into a summary before finalising.
        '''
        original = [message if isinstance(message, dict) else message
                    for message in messages]
        pin_text = self._pins_text()
        pin_message: Optional[dict] = None
        if pin_text:
            pin_message = {'role': 'system', 'content': pin_text}
            # If a caller already included an identical pin block (for example
            # re-compacting an earlier result), remove it; it is re-inserted
            # once at the protected head below.
            source = [
                message for message in original
                if not (_is_role(message, 'system')
                        and _content_text(message) == pin_text)
            ]
        else:
            source = list(original)

        if self.keep_system:
            system, rest = _split_system_prefix(source)
        else:
            system, rest = [], list(source)
        prefix = list(system)
        if pin_message is not None:
            prefix.append(pin_message)

        budget = self.budget - estimate_tools(tools)
        if budget <= 0:
            raise CompactionError(
                'max_prompt_tokens leaves no room for messages after '
                'reserve_tokens and tool schemas'
            )
        target = budget
        if self.target_tokens is not None:
            target = min(self.target_tokens, budget)

        before = estimate_messages(prefix) + estimate_messages(rest)
        build = _Build(original=original, prefix=prefix, rest=rest,
                       before=before, budget=budget, target=target)

        if before <= budget:
            return build

        # Stage 1: replace old tool-result bodies with short markers.
        if 'elide_tools' in self.stages and before > target:
            turns = _group_turns(rest)
            keep_turns = max(1, self.keep_recent)
            protected = set(
                range(max(0, len(turns) - keep_turns), len(turns))
            )
            total = self._elide_turns(build, turns, protected, before, target)
            # A long persistent run turns every continuation into a new turn,
            # so a small keep_recent can protect almost the whole transcript.
            # Before dropping turns, allow elision inside protected turns as a
            # last resort; the newest turns still keep their conversational
            # structure and only oversized tool bodies are clipped.
            if total > target:
                total = self._elide_turns(build, turns, set(), total, target)
            rest = [message for turn in turns for message in turn]
            build.rest = rest
            if build.elided:
                build.stages.append('elide_tools')

        # Stage 2: drop oldest complete turns, keeping the newest ones.
        do_drop = 'drop_turns' in self.stages or 'summarize' in self.stages
        if do_drop:
            total = estimate_messages(prefix) + estimate_messages(rest)
            if total > target:
                turns = _group_turns(rest)
                if turns:
                    keep_turns = max(1, self.keep_recent)
                    marker_sample = self.drop_marker.format(count=1, tokens=1)
                    marker_cost = estimate_message(
                        {'role': 'user', 'content': marker_sample}
                    )
                    used = estimate_messages(prefix) + marker_cost
                    kept_turns: List[List[dict]] = []
                    for turn in reversed(turns):
                        cost = sum(estimate_message(message) for message in turn)
                        forced = len(kept_turns) < keep_turns
                        if not forced and used + cost > target:
                            break
                        kept_turns.append(turn)
                        used += cost
                    kept_turns.reverse()
                    dropped_turns = turns[:len(turns) - len(kept_turns)]
                    if dropped_turns:
                        build.dropped_messages = [
                            message for turn in dropped_turns for message in turn
                        ]
                        build.dropped = len(build.dropped_messages)
                        build.dropped_tokens = estimate_messages(
                            build.dropped_messages
                        )
                        build.rest = [
                            message for turn in kept_turns for message in turn
                        ]
                        build.stages.append('drop_turns')
            build.rest = rest if build.dropped == 0 else build.rest
        return build

    def _insert_drop_note(self, messages: List[dict], note: str) -> List[dict]:
        '''Put a drop/summary note before the kept messages without a role clash.'''
        if not messages:
            return [{'role': 'user', 'content': note}]
        first = messages[0]
        if _is_role(first, 'user'):
            content = first.get('content')
            copy = dict(first)
            if isinstance(content, str):
                if self._drop_prefix and content.startswith(self._drop_prefix):
                    _, separator, remainder = content.partition('\n\n')
                    content = remainder if separator else ''
                copy['content'] = f'{note}\n\n{content}' if content else note
                return [copy] + messages[1:]
            if isinstance(content, list):
                copy['content'] = [{'type': 'text', 'text': note}] + list(content)
                return [copy] + messages[1:]
            copy['content'] = note
            return [copy] + messages[1:]
        return [{'role': 'user', 'content': note}] + messages

    def _finalize(
        self,
        build: _Build,
        note: str,
        *,
        summarized: bool = False,
        summary_fallback: bool = False,
    ) -> CompactionResult:
        '''Attach the note and validate the hard budget.'''
        rest = self._insert_drop_note(build.rest, note) if note else list(build.rest)
        messages = list(build.prefix) + rest
        after = estimate_messages(messages)
        if after > build.budget:
            raise CompactionError(
                'cannot fit the prompt into the context budget: protected '
                f'content leaves {after} tokens for a budget of {build.budget}'
            )
        stages = list(build.stages)
        if summarized:
            stages.append('summarize')
        return CompactionResult(
            messages=messages,
            dropped=build.dropped,
            dropped_tokens=build.dropped_tokens,
            elided=build.elided,
            elided_tokens=build.elided_tokens,
            before=build.before,
            after=after,
            budget=build.budget,
            target=build.target,
            changed=messages != build.original,
            stages=stages,
            summarized=summarized,
            summary_fallback=summary_fallback,
            pinned=bool(self._pins_text()),
        )

    def compact(self, messages: Sequence[dict], tools: Optional[list] = None) -> CompactionResult:
        '''Deterministically fit ``messages`` into the prompt budget.

        This synchronous path never calls an LLM.  If the ``summarize`` stage is
        enabled, use :meth:`acompact` (or the middleware) to obtain recaps.
        '''
        build = self._build(messages, tools)
        note = ''
        if build.dropped:
            note = self.drop_marker.format(
                count=build.dropped, tokens=build.dropped_tokens
            )
        return self._finalize(build, note)

    async def _summarize(self, messages: Sequence[dict]) -> str:
        '''Ask the configured summarizer for a recap; errors become an empty string.'''
        summarizer = self.summarizer
        if summarizer is None:
            return ''
        try:
            method = getattr(summarizer, 'asummarize', None)
            if callable(method):
                result = method(list(messages))
                if inspect.isawaitable(result):
                    result = await result
                return str(result or '').strip()
            method = getattr(summarizer, 'summarize', None)
            if callable(method):
                result = await asyncio.get_running_loop().run_in_executor(
                    None, method, list(messages)
                )
                return str(result or '').strip()
        except Exception as exc:  # noqa: BLE001 - a recap must never abort a run
            self.log(f'summarizer failed: {exc}')
        return ''

    async def acompact(
        self,
        messages: Sequence[dict],
        tools: Optional[list] = None,
        run_id: str = '',
    ) -> CompactionResult:
        '''Async compaction that can use a summarizer for dropped turns.

        Args:
            messages (Sequence[dict]): Prompt messages in OpenAI format.
            tools (Optional[list]): Tool schemas that ride with the prompt.
            run_id (str): Unused by compaction itself; accepted for symmetry with
                other plugins.
        '''
        build = self._build(messages, tools)
        note = ''
        summarized = False
        fallback = False
        if build.dropped:
            header = self.drop_marker.format(
                count=build.dropped, tokens=build.dropped_tokens
            )
            if 'summarize' in self.stages and self.summarizer is not None:
                recap = await self._summarize(build.dropped_messages)
                if recap:
                    note = f'{header}\n\n{recap}'
                    summarized = True
                else:
                    fallback = True
            if not note:
                note = header
                if 'summarize' in self.stages:
                    fallback = True
        try:
            return self._finalize(
                build, note, summarized=summarized, summary_fallback=fallback
            )
        except CompactionError:
            if summarized:
                marker = self.drop_marker.format(
                    count=build.dropped, tokens=build.dropped_tokens
                )
                return self._finalize(
                    build, marker, summarized=False, summary_fallback=True
                )
            raise

    def _record(self, result: CompactionResult) -> None:
        '''Update counters for one handled request.'''
        self.stats['requests'] += 1
        self.stats['last'] = result.as_dict()
        if result.elided or result.dropped:
            self.stats['compacted'] += 1
            self.stats['elided_messages'] += result.elided
            self.stats['dropped_messages'] += result.dropped
            self.stats['saved_tokens'] += max(0, result.before - result.after)
        if result.summarized:
            self.stats['summaries'] += 1
        if result.summary_fallback:
            self.stats['fallbacks'] += 1

    def _maybe_persist(self, run_id: Optional[str], result: CompactionResult) -> None:
        '''Push compacted history back when persistence is enabled.'''
        if not self.persist or not run_id:
            return
        if not (result.dropped or result.elided):
            return
        kept = [
            message for message in result.messages
            if not _is_role(message, 'system')
        ]
        try:
            serialized = json.dumps(
                kept, ensure_ascii=False, sort_keys=True, default=str
            )
        except (TypeError, ValueError):
            serialized = repr(kept)
        fingerprint = hashlib.sha256(serialized.encode('utf-8')).hexdigest()
        if self._persisted.get(run_id) == fingerprint:
            return
        queued = self.feedback(
            'control:update_messages',
            run_id=run_id,
            payload={'op': 'replace', 'messages': kept},
        )
        if queued:
            self._persisted[run_id] = fingerprint
        self.state.setdefault('persisted', {})[run_id] = bool(queued)
        self.log(
            f'compacted run {run_id}: {result.dropped} dropped, '
            f'{result.elided} elided, {result.before} -> {result.after} tokens'
        )

    def trim(self, kwargs: Dict[str, Any]) -> CompactionResult:
        '''Compact one in-flight request and record the outcome (sync path).'''
        messages = kwargs.get('messages') or []
        result = self.compact(messages, kwargs.get('tools'))
        self._record(result)
        if result.changed:
            kwargs['messages'] = result.messages
            self._maybe_persist(kwargs.get('run_id'), result)
        return result

    async def atrim(self, kwargs: Dict[str, Any]) -> CompactionResult:
        '''Compact one in-flight request and record the outcome (async path).'''
        messages = kwargs.get('messages') or []
        result = await self.acompact(
            messages, kwargs.get('tools'), kwargs.get('run_id') or ''
        )
        self._record(result)
        if result.changed:
            kwargs['messages'] = result.messages
            self._maybe_persist(kwargs.get('run_id'), result)
        return result

    def cleanup(self) -> None:
        '''Remove the middleware from every LLM it was installed on.'''
        self._detach_middleware(self._middleware)
        super().cleanup()

    def snapshot(self) -> Dict[str, Any]:
        '''Return counters and settings as a plain dict.'''
        data = dict(self.stats)
        data.update({
            'budget': self.budget,
            'target_tokens': self.target_tokens,
            'keep_recent': self.keep_recent,
            'keep_system': self.keep_system,
            'stages': list(self.stages),
            'persist': self.persist,
            'pins': list(self._pins),
        })
        return data


class _CompactionMiddleware(Middleware):
    '''Middleware adapter that compacts the prompt before it is sent.'''

    def __init__(self, plugin: CompactionPlugin):
        '''Wrap the plugin as an LLM middleware.'''
        super().__init__(name='compaction', scope=plugin.scope)
        self.plugin = plugin

    async def __call__(self, kwargs, next_request):
        '''Compact ``kwargs['messages']`` and stream the inner response.'''
        from orchify._meter import current_meter
        meter = current_meter.get()
        if meter is not None and meter.in_summary:
            pass
        elif meter is not None and meter.plugin is self.plugin:
            await meter.compact(self.plugin, kwargs)
        else:
            await self.plugin.atrim(kwargs)
        async for response in next_request(kwargs):
            yield response


__all__ = [
    'CompactionPlugin',
    'CompactionResult',
    'CompactionError',
    'DEFAULT_MAX_PROMPT_TOKENS',
    'DEFAULT_RESERVE_TOKENS',
    'DEFAULT_DROP_MARKER',
    'DEFAULT_ELIDE_MARKER',
]
