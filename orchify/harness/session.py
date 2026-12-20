'''One harness session on top of an :class:`~orchify.agent.Agent`.

The harness deliberately keeps the run loop, model calls, tool dispatch and
approval machinery in the core library.  This module only composes those
pieces: a resolved profile, a workspace, a permission policy, one per-session
compaction plugin, durable checkpoints, and a single active ask at a time.
'''

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from orchify.agent import Agent
from orchify.budget import ToolCallBudget
from orchify.broker import orchify_broker
from orchify.errors import RunFailed, RunTimeout
from orchify.llm import LLMInterface
from orchify.models import context_window_for
from orchify.persistence import CheckpointStore, EventStore
from orchify.plugins.compaction import CompactionPlugin
from orchify.tool import Tool
from orchify.utils import get_logger

from orchify.harness.claims import (
    Claim,
    EvidenceRef,
    ResultEnvelope,
    VerificationRecord,
)
from orchify.harness.eval import EvalRecord
from orchify.harness.options import HarnessOptions
from orchify.harness.orchestration import Orchestration
from orchify.harness.effort import EffortPolicy, EffortRun, resolve_effort, validate_effort
from orchify.permissions import PermissionPolicy
from orchify.harness.profile import (
    Profile,
    ProfileBundle,
    ProfileError,
    RuntimeServices,
    resolve_profile,
)
from orchify.harness.task import TaskSpec
from orchify.harness.toolspec import ToolPack
from orchify.harness.verifier import (
    FunctionVerifier,
    VerificationContext,
    VerificationResult,
    Verifier,
)
from orchify.workspace import Workspace, WorkspaceError


logger = get_logger(__name__)


_STATE_ENV = 'ORCHIFY_HARNESS_STATE'
_SESSION_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$')
_DEFAULT_COMPACTION_BUDGET = 32000
_TASK_PIN_LIMIT = 4000

_RESERVED_AGENT_KWARGS = frozenset({
    'name',
    'llm',
    'system_prompt',
    'tools',
    'model',
    'messages_mode',
    'plugins',
    'plugin_config',
    'prompt_cache',
    'prompt_cache_key',
    'approval_timeout',
    'tool_policy',
    'allow_concurrent_runs',
    'enable_ask_user',
    'checkpoint',
})


class SessionError(RuntimeError):
    '''Base error for harness session lifecycle and configuration failures.'''


class SessionBusy(SessionError):
    '''Raised when one session already has an ask running.'''


class SessionClosed(SessionError):
    '''Raised when an operation targets an already closed session.'''


@dataclass
class SessionResult:
    '''Outcome of one :meth:`Session.ask` call.

    Attributes:
        answer (str): Final assistant answer.
        run_id (str): Core Agent run id (useful for event correlation).
        stop_reason (str): One of answer, length, max_steps, stopped, override
            or budget.
        steps (int): Number of model/tool steps the run completed.
        usage (Dict[str, Any]): Token usage reported by the provider.
        budget (Optional[Dict[str, Any]]): Final budget report, if any.
        event (Optional[Dict[str, Any]]): Terminal broker run outcome record.
        status (str): ``'ok'`` or ``'aborted'``.
        error (str): Last error line from an aborted run, else ``''``.
    '''

    answer: str
    run_id: str
    stop_reason: str = ''
    steps: int = 0
    usage: Dict[str, Any] = field(default_factory=dict)
    budget: Optional[Dict[str, Any]] = None
    event: Optional[Dict[str, Any]] = None
    status: str = 'ok'
    error: str = ''
    task: Optional[TaskSpec] = None
    profile: str = ''
    profile_version: str = ''
    verification: Optional[VerificationResult] = None
    envelope: Optional[ResultEnvelope] = None
    tool_budget: Optional[Dict[str, Any]] = None
    effort_trace: Optional[Dict[str, Any]] = None

    def __str__(self) -> str:
        return self.answer

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly copy of the result.'''
        return {
            'answer': self.answer,
            'run_id': self.run_id,
            'stop_reason': self.stop_reason,
            'steps': self.steps,
            'usage': dict(self.usage),
            'budget': dict(self.budget) if self.budget is not None else None,
            **({'tool_budget': dict(self.tool_budget)} if self.tool_budget else {}),
            **({'effort_trace': self.effort_trace} if self.effort_trace else {}),
            'event': self.event,
            'status': self.status,
            'error': self.error,
            'task': self.task.as_dict() if self.task is not None else None,
            'profile': self.profile,
            'profile_version': self.profile_version,
            'verification': (
                self.verification.as_dict()
                if self.verification is not None
                else None
            ),
            'envelope': (
                self.envelope.as_dict() if self.envelope is not None else None
            ),
        }


@dataclass
class ApprovalRequest:
    '''One core approval request handed to ``Session(approver=...)``.

    The approver runs in a background thread so a slow human or programmatic
    decision does not block the broker's event dispatcher.  It should return a
    ``bool`` for tool/command approvals and a ``str`` answer for ask-user
    questions.  Any other return value is treated as a rejection.
    '''

    session_id: str
    agent: str
    run_id: str
    approval_id: str
    kind: str
    tool_name: str = ''
    tool_id: str = ''
    args: Optional[Dict[str, Any]] = None
    step: int = 0
    timeout: Optional[float] = None
    reason: str = ''
    event: Optional[Any] = None

    @property
    def is_question(self) -> bool:
        '''Whether this request is an ask-user question instead of a tool call.'''
        return self.kind == 'question'

    def question(self) -> str:
        '''Return the question text for an ask-user request.'''
        payload = self.args or {}
        return str(payload.get('question', ''))


def _new_session_id() -> str:
    return time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]


def _validate_session_id(session_id: str) -> str:
    value = str(session_id)
    if not _SESSION_ID_RE.match(value):
        raise SessionError(
            'session_id must start with a letter or digit and contain only '
            'letters, digits, dot, underscore or dash (max 128 characters)'
        )
    return value


def _state_root() -> Path:
    configured = os.environ.get(_STATE_ENV, '').strip()
    base = os.path.join(os.path.expanduser('~'), '.orchify', 'harness')
    return Path(configured or base).expanduser().resolve()


def _project_state_dir(root: Path) -> Path:
    digest = hashlib.sha256(str(root).encode('utf-8')).hexdigest()[:16]
    return _state_root() / digest


def _has_checkpoints(path: Path) -> bool:
    try:
        return path.is_dir() and any((path / 'checkpoints').glob('*.jsonl'))
    except OSError:
        return False


def _latest_session_dir(root: Path) -> Optional[Path]:
    project = _project_state_dir(root)
    if not project.is_dir():
        return None
    candidates: List[tuple[float, Path]] = []
    for child in project.iterdir():
        if not child.is_dir() or not _has_checkpoints(child):
            continue
        try:
            stamp = max(
                item.stat().st_mtime
                for item in (child / 'checkpoints').glob('*.jsonl')
            )
        except OSError:
            continue
        candidates.append((stamp, child))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _inside(target: Path, root: Path) -> bool:
    try:
        a = os.path.normcase(str(root))
        b = os.path.normcase(str(target))
        return os.path.commonpath([a, b]) == a
    except ValueError:
        return False


def _message_text(content: Any) -> str:
    '''Extract plain text from a message content string or content-part list.'''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get('text')
                if isinstance(text, str):
                    parts.append(text)
        return '\n'.join(parts)
    if content is None:
        return ''
    return str(content)


def _last_user_text(messages: Sequence[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, dict) and message.get('role') == 'user':
            text = _message_text(message.get('content')).strip()
            if text:
                return text
    return ''


def _clip_task(text: str) -> str:
    if len(text) <= _TASK_PIN_LIMIT:
        return text
    return text[:_TASK_PIN_LIMIT].rstrip() + '\n[task truncated for context budget]'


def _last_error_line(error: str) -> str:
    lines = [line.strip() for line in str(error or '').splitlines() if line.strip()]
    return lines[-1] if lines else ''


class Session:
    '''A durable harness session.

A session owns one :class:`~orchify.workspace.Workspace`, one
    profile, one :class:`Agent`, and its state directory.  It does not
    replace or duplicate the core run loop.  ``ask`` starts one Agent run, waits
    for it, and returns a :class:`SessionResult` with the terminal stop reason.

    Args:
        workspace: Workspace root path, or an existing :class:`Workspace`.
        llm: LLM client; when omitted, an ``OpenAICompat`` one is created from
            the environment (same behaviour as ``Agent.from_env``).
        session_id: Stable id used for state directories and prompt-cache keys.
            When omitted a new id is generated, unless ``resume=True`` discovers
            the newest saved session for this workspace.
        state_dir: Explicit state directory for this session.  When omitted,
            state goes under ``~/.orchify/harness/<project-hash>/<session_id>``
            (or ``$ORCHIFY_HARNESS_STATE/<project-hash>/<session_id>``).
        resume: Restore the newest completed-step checkpoint and reinstall the
            current permission/system prompt.  In-flight tool effects are not
            replayed.
        events: Record session events to ``<state_dir>/runs/*.jsonl``.
        checkpoints: Save completed-step checkpoints to
            ``<state_dir>/checkpoints/*.jsonl``.
        permission: One of ``read_only``, ``workspace_write`` (default) or
            ``full_access``. When both permission arguments are omitted, a
            permission option set on the supplied :class:`Workspace` is used.
        permission_policy: Custom :class:`PermissionPolicy`; mutually exclusive
            with ``permission``. An explicit Session-level permission overrides
            the Workspace's option.
        profile: Built-in profile name (``'coding'`` or ``'research'``), a
            profile object, or None for the default ``'coding'`` profile.
        profile_config: Optional configuration for a built-in profile.
        task: Optional default :class:`TaskSpec` used when an ask is given a
            plain string.
        verifier: Optional verifier overriding the profile's verifier.
        allow_tools: Extra tool names explicitly allowed under a preset.
        extra_tools: Additional :class:`Tool` instances to expose when allowed.
        model: Model id; defaults to ``MODEL_ID`` or ``gpt-4o``.
        name: Base name for this session's Agent; a unique suffix is added.
        instructions: Extra stable instructions appended to the system prompt.
        prompt_cache: Enable provider prompt-cache hints.
        prompt_cache_key: Cache key; defaults to ``session_id``.
        approval_timeout: Seconds the Agent waits for an approval decision.
        approver: Callback receiving :class:`ApprovalRequest` and returning a
            bool (tool) or str (question).  Without it approval-required calls
            are rejected immediately.
        compaction: Enable the per-session :class:`CompactionPlugin`.
        max_prompt_tokens: Compaction budget; defaults to the model's context
            window when known, otherwise 32000.
        reserve_tokens: Headroom kept free inside the compaction budget.
        keep_recent: Newest turns that compaction must retain.
        compaction_stages: Sequence of compaction stages; defaults to elide
            then drop.
        compaction_summarizer: Optional summarizer passed to the plugin.
        max_steps: Maximum model/tool steps per ask.
        max_tool_calls: Optional per-ask cap on requested tool calls, including denials.
        show_tool_budget: Show remaining slots to the model when a cap is set.
        harness_options: Optional run components and resource limits.
        harness_effort: Orchestration level (off, low, medium, high, adaptive) or EffortPolicy.
        self_verify: Request a single self-review when external checks are unavailable.
        command_timeout: Shell command timeout for the built-in tool.
        command_output_chars: Character cap for command output.
        extra_command_env: Extra environment entries for commands.
        **agent_kwargs: Other core Agent options (temperature, budgets, etc.).
    '''

    def __init__(
        self,
        workspace: Union[str, os.PathLike, Workspace],
        llm: Optional[LLMInterface] = None,
        *,
        session_id: Optional[str] = None,
        state_dir: Optional[Union[str, os.PathLike]] = None,
        resume: bool = False,
        events: bool = True,
        checkpoints: bool = True,
        permission: Optional[str] = None,
        permission_policy: Optional[PermissionPolicy] = None,
        profile: Union[str, Profile, None] = None,
        profile_config: Optional[Mapping[str, Any]] = None,
        task: Optional[TaskSpec] = None,
        verifier: Optional[Verifier] = None,
        allow_tools: Iterable[str] = (),
        extra_tools: Optional[Iterable[Tool]] = None,
        model: Optional[str] = None,
        name: str = 'harness',
        instructions: str = '',
        prompt_cache: bool = True,
        prompt_cache_key: Optional[str] = None,
        approval_timeout: Optional[float] = 300.0,
        approver: Optional[Callable[[ApprovalRequest], Any]] = None,
        compaction: bool = True,
        max_prompt_tokens: Optional[int] = None,
        reserve_tokens: int = 1024,
        keep_recent: int = 2,
        compaction_stages: Optional[Sequence[str]] = None,
        compaction_summarizer: Optional[Any] = None,
        max_steps: int = 40,
        max_tool_calls: Optional[int] = None,
        show_tool_budget: bool = False,
        harness_effort: Optional[Union[str, EffortPolicy]] = None,
        harness_options: Optional[HarnessOptions] = None,
        self_verify: Optional[bool] = None,
        command_timeout: float = 60.0,
        command_output_chars: int = 30000,
        extra_command_env: Optional[Dict[str, str]] = None,
        **agent_kwargs: Any,
    ):
        from orchify.env import req_model

        allowed_tools = tuple(allow_tools or ())
        stages = (
            tuple(compaction_stages)
            if compaction_stages is not None
            else ('elide_tools', 'drop_turns')
        )
        if profile_config is not None and not isinstance(profile_config, Mapping):
            raise TypeError('profile_config must be a mapping or None')
        if task is not None and not isinstance(task, TaskSpec):
            raise TypeError('task must be a TaskSpec or None')
        if verifier is not None:
            if callable(getattr(verifier, 'verify', None)):
                pass
            elif callable(verifier):
                verifier = FunctionVerifier(verifier)
            else:
                raise TypeError('verifier must implement verify(context) or be callable')
        if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
            raise ValueError('max_steps must be a positive integer')
        if isinstance(keep_recent, bool) or keep_recent < 0:
            raise ValueError('keep_recent must be a non-negative integer')
        if isinstance(reserve_tokens, bool) or reserve_tokens < 0:
            raise ValueError('reserve_tokens must be a non-negative integer')
        if max_prompt_tokens is not None and (
            isinstance(max_prompt_tokens, bool) or max_prompt_tokens <= 0
        ):
            raise ValueError('max_prompt_tokens must be positive when given')
        if approver is not None and not callable(approver):
            raise TypeError('approver must be callable or None')
        if not checkpoints and resume:
            raise ValueError('resume requires checkpoints=True')
        if permission is not None and permission_policy is not None:
            raise ValueError('pass either permission or permission_policy, not both')
        if permission_policy is not None and allowed_tools:
            raise ValueError('allow_tools is only valid with a permission preset')
        reserved = sorted(_RESERVED_AGENT_KWARGS.intersection(agent_kwargs))
        if reserved:
            raise TypeError(
                'Session owns these Agent options: ' + ', '.join(reserved)
            )

        self._lock = threading.Lock()
        self._closed = False
        self._owner = 'harness-session:' + uuid.uuid4().hex
        self._bindings: List[Any] = []
        self._active_run_id = ''
        self._compaction_plugin: Optional[CompactionPlugin] = None
        self._session_id_for_prompt = ''
        self._events_enabled = bool(events)
        self._checkpoints_enabled = bool(checkpoints)
        self._approver = approver
        self._approval_timeout = approval_timeout

        if isinstance(workspace, Workspace):
            ws = workspace
            root = ws.root
        else:
            try:
                root = Path(workspace).expanduser().resolve()
            except (TypeError, OSError) as exc:
                raise SessionError(f'invalid workspace path: {workspace!r}') from exc
            if not root.is_dir():
                raise SessionError(f'workspace root is not a directory: {root}')
            ws = None  # type: Optional[Workspace]

        if session_id is not None:
            session_id = _validate_session_id(session_id)

        state_path: Path
        if state_dir is not None:
            state_path = Path(state_dir).expanduser().resolve()
            if session_id is None:
                session_id = _new_session_id()
        elif resume and session_id is None:
            found = _latest_session_dir(root)
            if found is None:
                raise SessionError('no resumable harness session found for this workspace')
            state_path = found
            session_id = found.name
        else:
            if session_id is None:
                session_id = _new_session_id()
            state_path = _project_state_dir(root) / session_id

        if state_path.exists() and not state_path.is_dir():
            raise SessionError(f'state_dir is not a directory: {state_path}')
        if resume and not _has_checkpoints(state_path):
            raise SessionError(f'no checkpoints to resume in {state_path}')

        try:
            if ws is None:
                ws = Workspace(str(root), state_dir=str(state_path))
            elif _inside(state_path, root):
                protected = (
                    ws.state_dir is not None
                    and os.path.normcase(str(ws.state_dir))
                    == os.path.normcase(str(state_path))
                )
                if not protected:
                    raise SessionError(
                        'state_dir is inside the workspace but is not this '
                        'Workspace.state_dir; file tools could read it'
                    )
        except WorkspaceError as exc:
            raise SessionError(str(exc)) from exc

        self.workspace = ws
        self.session_id = session_id
        self.state_dir = state_path
        self.name = str(name)
        self._session_id_for_prompt = session_id

        self.model = model or req_model('gpt-4o')
        validate_effort(harness_effort)
        if self_verify is not None and type(self_verify) is not bool:
            raise ValueError('self_verify must be boolean')
        self.self_verify = self_verify
        if harness_options is not None and not isinstance(harness_options, HarnessOptions):
            raise TypeError('harness_options must be HarnessOptions')
        self.harness_options = harness_options
        self.harness_effort = harness_effort
        self.max_steps = max_steps
        ToolCallBudget(0 if max_tool_calls is None else max_tool_calls, show_tool_budget)
        self.max_tool_calls = max_tool_calls
        self.show_tool_budget = show_tool_budget
        self.llm = llm
        self._approver = approver
        self._approval_timeout = approval_timeout

        if permission_policy is not None and os.path.normcase(
            str(permission_policy.workspace.root)
        ) != os.path.normcase(str(ws.root)):
            raise SessionError(
                'permission_policy.workspace must be the same workspace root'
            )

        extras: Dict[str, Tool] = {}
        if extra_tools:
            if isinstance(extra_tools, dict):
                extra_values = list(extra_tools.values())
            else:
                extra_values = list(extra_tools)
            for tool in extra_values:
                if not isinstance(tool, Tool):
                    raise TypeError('extra_tools must contain Tool instances')
                if tool.name in extras:
                    raise SessionError(f'duplicate tool name: {tool.name}')
                extras[tool.name] = tool

        # Resolve the profile before creating stores or an Agent.  A profile
        # decides tools, permissions, prompt, context policy, artifacts and its
        # optional verifier; the host owns lifecycle and durable state.
        try:
            resolved_profile = resolve_profile(profile, profile_config)
        except ProfileError as exc:
            raise SessionError(str(exc)) from exc
        self.profile = resolved_profile
        self.profile_config = dict(profile_config or {})
        self.profile_name = str(getattr(resolved_profile, 'name', '') or '')
        self.profile_version = str(getattr(resolved_profile, 'version', '') or '')

        services = RuntimeServices(
            workspace=ws,
            state_dir=state_path,
            session_id=session_id,
            model=self.model,
            max_steps=max_steps,
            permission=permission,
            permission_policy=permission_policy,
            allow_tools=allowed_tools,
            extra_tools=extras,
            instructions=str(instructions or ''),
            prompt_cache=bool(prompt_cache),
            prompt_cache_key=prompt_cache_key or session_id,
            max_prompt_tokens=max_prompt_tokens,
            reserve_tokens=reserve_tokens,
            keep_recent=keep_recent,
            compaction_stages=stages,
            compaction_summarizer=compaction_summarizer,
            command_timeout=command_timeout,
            command_output_chars=command_output_chars,
            extra_command_env=dict(extra_command_env or {}),
            profile_config=self.profile_config,
        )
        try:
            bundle = resolved_profile.bundle(services)
        except ProfileError as exc:
            raise SessionError(str(exc)) from exc
        if not isinstance(bundle, ProfileBundle):
            raise SessionError('profile.bundle() must return a ProfileBundle')
        if not hasattr(bundle.permissions, 'may_use') or not hasattr(
            bundle.permissions, 'decide'
        ):
            raise SessionError(
                'profile permissions must implement may_use() and decide()'
            )

        self._bundle = bundle
        self._policy = bundle.permissions
        self.permission = str(bundle.permission or 'custom')
        bind_permission = getattr(ws, 'set_permission_policy', None)
        if callable(bind_permission):
            try:
                bind_permission(bundle.permissions, permission=self.permission)
            except WorkspaceError:
                pass
        self._all_tools = dict(bundle.tools.tools)
        visible = [
            tool_name
            for tool_name in bundle.tools.names
            if self._policy.may_use(tool_name)
        ]
        self._tool_pack: ToolPack = bundle.tools.subset(visible)
        self.tools = dict(self._tool_pack.tools)
        self.tool_names = list(self._tool_pack.names)
        self.system_prompt = str(bundle.prompt)
        self.artifacts = bundle.artifacts
        self._extra_command_env = dict(extra_command_env or {})
        self._profile_metadata = dict(bundle.metadata or {})

        bundle_verifier = bundle.verifier
        if bundle_verifier is not None and not callable(
            getattr(bundle_verifier, 'verify', None)
        ):
            if callable(bundle_verifier):
                bundle_verifier = FunctionVerifier(bundle_verifier)
            else:
                raise SessionError('profile verifier must implement verify(context)')
        self._verifier: Optional[Verifier] = verifier or bundle_verifier
        self._task = task

        context = bundle.context
        if context.max_prompt_tokens is not None:
            resolved_budget = int(context.max_prompt_tokens)
        else:
            window = context_window_for(self.model)
            resolved_budget = window if window > 0 else _DEFAULT_COMPACTION_BUDGET
        self.max_prompt_tokens = resolved_budget
        self._context_policy = context
        self._permission_pin_text = str(bundle.permission_pin or '')
        self.last_eval_record: Optional[EvalRecord] = None

        # State stores.  EventStore/CheckpointStore create their subdirectories.
        self.event_store: Optional[EventStore] = (
            EventStore(str(state_path)) if self._events_enabled else None
        )
        self.checkpoint_store: Optional[CheckpointStore] = (
            CheckpointStore(str(state_path)) if self._checkpoints_enabled else None
        )

        if llm is None:
            from orchify.llm.openai import OpenAICompat
            llm = OpenAICompat()
        self.llm = llm

        agent_name = f'{self.name}-{uuid.uuid4().hex[:8]}'
        self.agent_name = agent_name
        self._agent = Agent(
            name=agent_name,
            llm=llm,
            system_prompt=self.system_prompt,
            tools=list(self.tools.values()),
            model=self.model,
            prompt_cache=prompt_cache,
            prompt_cache_key=prompt_cache_key or session_id,
            tool_policy=self._policy,
            checkpoint=self.checkpoint_store.callback if self.checkpoint_store else None,
            approval_timeout=approval_timeout,
            **agent_kwargs,
        )
        self.last_run_id = ''
        self.last_result: Optional[SessionResult] = None

        # Resuming happens before the compaction plugin is installed so the
        # middleware sees only newly issued requests and cannot touch the
        # restored messages during construction.
        resumed_messages: List[Dict[str, Any]] = []
        if resume:
            assert self.checkpoint_store is not None
            run_ids = self.checkpoint_store.runs()
            target = run_ids[0] if run_ids else ''
            record = self.checkpoint_store.resume(self._agent, target) if target else None
            if record is None:
                raise SessionError(f'no checkpoint could be restored in {state_path}')
            self.last_run_id = target
            self._agent.last_run_id = target
            self._refresh_system_prompt_in_messages()
            resumed_messages = list(self._agent.messages)

        if compaction:
            plugin = CompactionPlugin(
                broker=orchify_broker,
                max_prompt_tokens=resolved_budget,
                reserve_tokens=context.reserve_tokens,
                keep_recent=context.keep_recent,
                keep_system=True,
                stages=tuple(context.stages),
                persist=True,
                summarizer=compaction_summarizer,
            )
            plugin.name = f'compaction-{uuid.uuid4().hex[:8]}'
            plugin.scope = f'agent:{agent_name}'
            self._compaction_plugin = plugin

        try:
            if self._compaction_plugin is not None:
                plugin = self._compaction_plugin
                plugin.pin('permissions', self._permission_pin_text)
                if resumed_messages:
                    task_text = _last_user_text(resumed_messages)
                    if task_text:
                        plugin.pin('task', _clip_task(TaskSpec.from_prompt(task_text).pin_text()))
                plugin.bind(self._agent)
                self._agent.enabled_plugins.add(plugin.id)
                plugin.on_load()

            if self.event_store is not None:
                self._bindings.append(
                    orchify_broker.register_hook(
                        '*',
                        self.event_store.record,
                        agent_name=agent_name,
                        owner=self._owner,
                        background=True,
                    )
                )
            # Approval hook is always installed so an approval-required call
            # fails closed immediately when no approver is configured.
            self._bindings.append(
                orchify_broker.register_hook(
                    'run:approval:required',
                    self._handle_approval,
                    agent_name=agent_name,
                    owner=self._owner,
                    background=True,
                )
            )
        except Exception:
            self._teardown(drain=False)
            raise

    # -- identity and state -------------------------------------------------

    @property
    def agent(self) -> Agent:
        '''The underlying core Agent.'''
        return self._agent

    @property
    def permission_policy(self) -> PermissionPolicy:
        '''The active permission policy.'''
        return self._policy

    @property
    def compaction_plugin(self) -> Optional[CompactionPlugin]:
        '''The per-session compaction plugin, or None when disabled.'''
        return self._compaction_plugin

    def __repr__(self) -> str:
        return (
            f'Session(session_id={self.session_id!r}, '
            f'workspace={str(self.workspace.root)!r}, '
            f'permission={self.permission!r})'
        )

    # -- prompt and pins ----------------------------------------------------

    def _refresh_system_prompt_in_messages(self) -> None:
        messages = self._agent.messages
        replacement = {'role': 'system', 'content': self.system_prompt}
        if messages and isinstance(messages[0], dict) and messages[0].get('role') == 'system':
            messages[0] = replacement
        else:
            messages.insert(0, replacement)

    def _pin_task(self, task: TaskSpec) -> None:
        if self._compaction_plugin is not None:
            self._compaction_plugin.pin('task', _clip_task(task.pin_text().strip()))

    # -- approvals ----------------------------------------------------------

    def _handle_approval(self, event: Any) -> None:
        payload = getattr(event, 'payload', None) or {}
        approval_id = str(payload.get('approval_id') or '')
        if not approval_id:
            return
        request = ApprovalRequest(
            session_id=self.session_id,
            agent=getattr(event, 'agent_name', '') or self.agent_name,
            run_id=getattr(event, 'run_id', '') or '',
            approval_id=approval_id,
            kind=str(payload.get('kind') or 'tool'),
            tool_name=str(payload.get('tool_name') or ''),
            tool_id=str(payload.get('tool_id') or ''),
            args=payload.get('args') if isinstance(payload.get('args'), dict) else None,
            step=int(payload.get('step') or 0),
            timeout=payload.get('timeout'),
            reason=str(payload.get('reason') or ''),
            event=event,
        )
        if self._approver is None:
            try:
                orchify_broker.reject(
                    approval_id, reason='no approval handler is configured for this session'
                )
            except Exception:
                logger.debug('approval request vanished before rejection', exc_info=True)
            return
        thread = threading.Thread(
            target=self._resolve_approval,
            args=(request,),
            name=f'harness-approval-{approval_id[:8]}',
            daemon=True,
        )
        thread.start()

    def _resolve_approval(self, request: ApprovalRequest) -> None:
        try:
            result = self._approver(request)  # type: ignore[misc]
        except Exception as exc:
            logger.exception('session approver failed for %s', request.approval_id)
            try:
                orchify_broker.reject(
                    request.approval_id,
                    reason=f'approval handler failed: {type(exc).__name__}',
                )
            except Exception:
                pass
            return

        try:
            if request.kind == 'question':
                if not isinstance(result, str):
                    orchify_broker.reject(
                        request.approval_id,
                        reason='approval handler returned no question answer',
                    )
                else:
                    orchify_broker.answer_approval(request.approval_id, result)
                return
            if not isinstance(result, bool):
                orchify_broker.reject(
                    request.approval_id,
                    reason='approval handler returned a non-boolean decision',
                )
                return
            if result:
                orchify_broker.approve(request.approval_id)
            else:
                orchify_broker.reject(
                    request.approval_id, reason='denied by session approver'
                )
        except Exception:
            logger.debug('approval request vanished before resolution', exc_info=True)

    # -- lifecycle ----------------------------------------------------------

    def _ensure_open(self) -> None:
        if self._closed:
            raise SessionClosed('session is closed')

    def _teardown(self, *, drain: bool) -> None:
        if drain:
            try:
                orchify_broker.drain_hooks(5.0)
            except Exception:
                logger.debug('draining broker hooks failed', exc_info=True)
        for binding in list(self._bindings):
            try:
                orchify_broker.remove_binding(binding)
            except Exception:
                logger.debug('removing hook binding failed', exc_info=True)
        self._bindings.clear()
        plugin = self._compaction_plugin
        if plugin is not None:
            try:
                self._agent.enabled_plugins.discard(plugin.id)
            except Exception:
                pass
            try:
                plugin.cleanup()
            except Exception:
                logger.exception('cleaning up compaction plugin failed')
            self._compaction_plugin = None
        if self.event_store is not None:
            try:
                self.event_store.flush()
            except Exception:
                logger.exception('flushing session events failed')

    def close(self) -> None:
        '''Release hooks, middleware and event resources.

        Safe to call more than once.  Raises :class:`SessionBusy` while an ask
        is active (or while the underlying Agent is running) instead of closing
        a live run out from under the model.
        '''
        if not self._lock.acquire(blocking=False):
            raise SessionBusy('session is busy with an active ask')
        try:
            if self._closed:
                return
            if self._agent.is_running():
                raise SessionBusy('agent is still running; wait or cancel first')
            self._closed = True
            self._active_run_id = ''
            self._teardown(drain=True)
        finally:
            self._lock.release()

    def __enter__(self) -> 'Session':
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    # -- running ------------------------------------------------------------

    def ask(
        self,
        user_input: Union[str, TaskSpec],
        *,
        task: Optional[TaskSpec] = None,
        max_steps: Optional[int] = None,
        max_tool_calls: Optional[int] = None,
        show_tool_budget: Optional[bool] = None,
        harness_effort: Optional[Union[str, EffortPolicy]] = None,
        harness_options: Optional[HarnessOptions] = None,
        self_verify: Optional[bool] = None,
        answer_normalizer: Optional[Callable[[str], Optional[str]]] = None,
        timeout: Optional[float] = None,
        **run_kwargs: Any,
    ) -> SessionResult:
        '''Run one task and return its terminal result.

        Args:
            user_input: The task/user message to send.  A :class:`TaskSpec`
                supplies the task descriptor and uses its goal as the prompt.
            task (Optional[TaskSpec]): Task descriptor for a string prompt;
                defaults to the session's configured task or a task built from
                the prompt.
            max_tool_calls: Override the session cap for this ask. Zero blocks tools.
            show_tool_budget: Override balance hints for this ask.
            harness_options: Replace the session component configuration for this ask.
            harness_effort: Override planning and revision policy for this ask.
            self_verify: Per-ask override for model self-review, separate from verification.
            answer_normalizer: Optional deterministic parser returning text or None.
            max_steps (Optional[int]): Per-ask step cap; defaults to the
                session's configured ``max_steps``.
            timeout (Optional[float]): Seconds to wait for completion; None
                uses the core run-timeout resolution.
            **run_kwargs: Passed to ``Agent.run``.

        Returns:
            SessionResult: Final answer, stop reason and accounting.

        Raises:
            SessionBusy: Another ask is active in this session.
            SessionClosed: The session has been closed.
            RunFailed: The run aborted (including approval denial).
            RunTimeout: The wait timeout elapsed; the run is asked to stop.
        '''
        if isinstance(user_input, TaskSpec):
            if task is not None:
                raise ValueError('pass a TaskSpec as user_input or task, not both')
            task_spec = user_input
            prompt = user_input.goal
        elif isinstance(user_input, str):
            if task is not None and not isinstance(task, TaskSpec):
                raise TypeError('task must be a TaskSpec or None')
            task_spec = task or self._task or TaskSpec.from_prompt(user_input)
            prompt = user_input
        else:
            raise TypeError('user_input must be a string or TaskSpec')
        task_spec = task_spec.merged_pressure(self._bundle.default_pressure)
        self._ensure_open()
        if not self._lock.acquire(blocking=False):
            raise SessionBusy('session already has an active ask')
        try:
            self._ensure_open()
            steps = self.max_steps if max_steps is None else max_steps
            if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
                raise ValueError('max_steps must be a positive integer')
            limit = self.max_tool_calls if max_tool_calls is None else max_tool_calls
            notify = self.show_tool_budget if show_tool_budget is None else show_tool_budget
            if not isinstance(notify, bool):
                raise ValueError('show_tool_budget must be a boolean')
            counter = ToolCallBudget(limit, notify) if limit is not None else None
            policy = self.harness_effort if harness_effort is None else harness_effort
            policy, level = resolve_effort(policy, task_spec, steps)
            if '_session_effort' in run_kwargs:
                raise ValueError('_session_effort is reserved')
            review = self.self_verify if self_verify is None else self_verify
            options = self.harness_options if harness_options is None else harness_options
            if options is None and level and level['requested']=='adaptive':
                options = HarnessOptions(prompt='adaptive', tools='adaptive', stable_prefix=True,
                                         context='adaptive' if self._compaction_plugin else 'session')
            if options is not None and not isinstance(options,HarnessOptions):
                raise TypeError('harness_options must be HarnessOptions')
            automatic = (review is None and options is not None and options.review_profile is not None
                         and (level is not None and level['resolved']!='off'
                              or level is None and (policy is None or policy.self_verify is None)))
            if options is not None:
                policy = options.compose(policy or EffortPolicy(self_verify=False,route_model_effort=False))
            if review is not None:
                policy = replace(policy or EffortPolicy(), self_verify=review)
            effort = None
            if answer_normalizer is not None and policy is None:
                policy = EffortPolicy()
            if policy is not None:
                def check(answer, rid, step, usage):
                    candidate = SessionResult(
                        answer=answer, run_id=rid, steps=step, usage=usage, task=task_spec,
                        stop_reason='answer', profile=self.profile_name,
                        profile_version=self.profile_version,
                        tool_budget=counter.snapshot() if counter is not None else None)
                    return self._verify(task_spec, candidate)
                effort = EffortRun(policy, check,
                                   decomposable=task_spec.metadata.get('decomposable') is True,
                                   normalizer=answer_normalizer, model=self.model,
                                   family=task_spec.metadata.get('family', ''))
                if options is not None or level is not None:
                    effort.runtime = Orchestration(options or HarnessOptions(), effort, level,
                                                   self.max_prompt_tokens, self._context_policy.reserve_tokens,
                                                   self._compaction_plugin)
                    effort.runtime.auto_review = automatic
                    if options and options.joint:
                        from .joint import JointRun
                        effort.runtime.joint = effort.runtime.ledger.joint = JointRun(options.joint, task_spec)
                run_kwargs['_session_effort'] = effort
            if '_session_tool_budget' in run_kwargs:
                raise ValueError('_session_tool_budget is reserved')
            if counter is not None:
                run_kwargs['_session_tool_budget'] = counter
            self.last_result = None
            self.last_eval_record = None
            self._pin_task(task_spec)
            run_id = self._agent.run(prompt, steps, **run_kwargs)
            self._active_run_id = run_id
            self.last_run_id = run_id
            finished = self._agent.wait(run_id, timeout=timeout)
            record = orchify_broker.run_outcome(run_id)
            if not finished:
                self._agent.cancel(run_id)
                raise RunTimeout(
                    f"Session '{self.session_id}' run {run_id} did not finish in time.",
                    run_id=run_id,
                    timeout=timeout,
                )
            event_type = (record or {}).get('event_type')
            payload = (record or {}).get('payload') or {}
            if event_type == 'agent:abort':
                error = str(payload.get('error') or '') or self._agent.last_error
                detail = _last_error_line(error) or 'no traceback'
                raise RunFailed(
                    f"Session '{self.session_id}' run {run_id} failed: {detail}",
                    run_id=str((record or {}).get('run_id') or run_id),
                    error=error,
                )
            if record is None:
                if getattr(self._agent, 'last_error', ''):
                    error = _last_error_line(self._agent.last_error)
                    raise RunFailed(
                        f"Session '{self.session_id}' run {run_id} failed: {error}",
                        run_id=run_id,
                        error=self._agent.last_error,
                    )
                raise SessionError(f'no terminal event recorded for run {run_id}')
            result = SessionResult(
                answer=str(payload.get('answer', getattr(self._agent, 'last_answer', '')) or ''),
                run_id=str((record or {}).get('run_id') or run_id),
                stop_reason=str(payload.get('stop_reason') or ''),
                steps=int(payload.get('total_steps') or 0),
                usage=dict(payload.get('usage') or {}),
                budget=payload.get('budget'),
                event=record,
                status='ok',
                error='',
                task=task_spec,
                profile=self.profile_name,
                profile_version=self.profile_version,
            )
            if counter is not None:
                result.tool_budget = counter.snapshot()
            if effort is not None:
                result.effort_trace = effort.snapshot()
                if effort.runtime:
                    if not effort.reason:
                        effort.reason = result.stop_reason
                        result.effort_trace['reason'] = effort.reason
                    result.effort_trace.update(effort.runtime.snapshot())
                if level is not None:
                    result.effort_trace['level'] = level
            if (effort is not None and effort.last and effort.last[0] == result.steps
                    and result.stop_reason == 'answer'):
                result.verification = effort.last[1]
            else:
                result.verification = self._verify(task_spec, result)
            result.envelope = self._build_envelope(task_spec, result)
            self.last_result = result
            return result
        finally:
            self._active_run_id = ''
            self._lock.release()

    def _verify(self, task: TaskSpec, result: SessionResult) -> VerificationResult:
        '''Run the active verifier, if any, and return an honest outcome.'''
        verifier = self._verifier
        if verifier is None:
            return VerificationResult.unverified('profile has no verifier')
        name = str(getattr(verifier, 'name', '') or '')
        context = VerificationContext(
            task=task,
            workspace=self.workspace,
            artifacts=self.artifacts,
            result=result,
            session_id=self.session_id,
            run_id=result.run_id,
            profile=self.profile_name,
            profile_version=self.profile_version,
            metadata={'agent_name': self.agent_name},
        )
        try:
            outcome = verifier.verify(context)
        except Exception as exc:
            logger.exception('session verifier failed')
            return VerificationResult.unknown(
                f'verifier failed: {type(exc).__name__}: {exc}',
                verifier=name,
            )
        if not isinstance(outcome, VerificationResult):
            return VerificationResult.unknown(
                'verifier returned an invalid result', verifier=name
            )
        return outcome

    def _build_envelope(
        self, task: TaskSpec, result: SessionResult
    ) -> ResultEnvelope:
        '''Build the auditable T1 envelope for one ask.

        The baseline envelope records one final-answer claim and maps the
        profile verifier outcome onto the claim's status.  Richer claim and
        evidence graphs can be supplied by callers/workflows on top of this
        contract; this method only guarantees that a result carrying a passed
        verifier can never report an unverified or anonymous success.
        '''
        verification = result.verification
        artifacts = ()
        evidence = ()
        evidence_ids = ()
        if verification is not None:
            seen: Dict[str, Any] = {}
            for artifact in verification.evidence:
                seen.setdefault(artifact.id, artifact)
            artifacts = tuple(seen.values())
            evidence = tuple(
                EvidenceRef.from_artifact(artifact) for artifact in artifacts
            )
            evidence_ids = tuple(item.id for item in evidence)
        claim_status = 'unverified'
        if verification is not None:
            if verification.status == 'failed':
                claim_status = 'failed'
            elif verification.status == 'unknown':
                claim_status = 'unknown'
            elif verification.status == 'passed' and verification.verifier:
                claim_status = 'verified'
        answer_text = (result.answer or '').strip()
        claim_text = answer_text or (
            f"Run finished with stop reason {result.stop_reason or 'unknown'}."
        )
        claim = Claim(
            claim_text,
            kind='final-answer',
            producer=self.agent_name,
            evidence_ids=evidence_ids,
            status=claim_status,
            scope='final answer',
        )
        records: tuple = ()
        if verification is not None:
            records = (
                VerificationRecord(
                    claim_id=claim.id,
                    verifier=verification.verifier,
                    status=verification.status,
                    method='profile-verifier',
                    evidence_ids=evidence_ids,
                    detail=verification.feedback,
                    metadata={'checks': len(verification.checks)},
                ),
            )
        return ResultEnvelope(
            answer=result.answer or '',
            claims=(claim,),
            evidence=evidence,
            verifications=records,
            artifacts=artifacts,
            task=task.as_dict(),
            process={
                'run_id': result.run_id,
                'status': result.status,
                'stop_reason': result.stop_reason,
                'steps': result.steps,
            },
            provenance={
                'profile': self.profile_name,
                'profile_version': self.profile_version,
                'session_id': self.session_id,
                'agent_name': self.agent_name,
            },
        )

    def eval_record(
        self, result: Optional[SessionResult] = None
    ) -> EvalRecord:
        '''Return the self-describing evaluation record for a completed ask.

        The record captures the model/profile versions, visible tools,
        permission policy, context policy, budget, terminal stop reason,
        verification outcome and artifact provenance.  It is not a score; it
        is the configuration bundle an evaluator can compare.
        '''
        selected = result or self.last_result
        if selected is None:
            raise SessionError('no completed ask is available for evaluation')
        artifact_count = 0
        provenance_complete = True
        try:
            refs = self.artifacts.list()
            artifact_count = len(refs)
            provenance_complete = all(
                ref.provenance is not None and bool(ref.provenance.content_digest)
                for ref in refs
            )
        except Exception:
            logger.debug('listing artifacts for evaluation failed', exc_info=True)
            provenance_complete = False
        claim_counts: Dict[str, int] = {}
        evidence_count = 0
        conflict_count = 0
        if selected.envelope is not None:
            claim_counts = selected.envelope.claim_counts()
            evidence_count = len(selected.envelope.evidence)
            conflict_count = len(selected.envelope.conflicts)

        context = dict(self._context_policy.as_dict())
        context['max_prompt_tokens'] = self.max_prompt_tokens
        context['compaction'] = self._compaction_plugin is not None
        if self._compaction_plugin is not None:
            context['pins'] = sorted(self._compaction_plugin.pins)
        budget = selected.budget if isinstance(selected.budget, dict) else None
        limits = dict(budget.get('limits') or {}) if budget is not None else {}
        cost_usd: Optional[float] = None
        if budget is not None:
            raw_cost = budget.get('cost_usd')
            if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
                cost_usd = float(raw_cost)
        metadata = dict(self._profile_metadata)
        if selected.effort_trace:
            metadata['effort_trace'] = selected.effort_trace
        if selected.tool_budget:
            limits['max_tool_calls'] = selected.tool_budget['limit']
            metadata['tool_budget'] = dict(selected.tool_budget)
        metadata.update({
            'session_id': self.session_id,
            'agent_name': self.agent_name,
            'tools_visible': len(self.tool_names),
        })
        record = EvalRecord(
            profile=self.profile_name,
            profile_version=self.profile_version,
            model=self.model,
            provider=type(self.llm).__name__,
            parameters=dict(getattr(self._agent, 'llm_kwargs', {}) or {}),
            tools=self._tool_pack.eval_list(),
            permissions={'mode': self.permission, **self._policy.as_dict()},
            context=context,
            task=selected.task.as_dict() if selected.task is not None else None,
            run_id=selected.run_id,
            budget=dict(budget) if budget is not None else None,
            limits=limits,
            stop_reason=selected.stop_reason,
            status=selected.status,
            usage=dict(selected.usage),
            cost_usd=cost_usd,
            verification=(
                selected.verification.as_dict()
                if selected.verification is not None
                else None
            ),
            claim_counts=claim_counts,
            evidence_count=evidence_count,
            conflict_count=conflict_count,
            artifact_count=artifact_count,
            provenance_complete=provenance_complete,
            metadata=metadata,
            profile_config=dict(self.profile_config),
            steps=selected.steps,
            error=selected.error,
        )
        self.last_eval_record = record
        return record

    def cancel(self, run_id: Optional[str] = None) -> bool:
        '''Request that the active or latest run stop.

        Args:
            run_id (Optional[str]): Specific run to stop; defaults to this
                session's active run, then its latest run.

        Returns:
            bool: True when the stop request was queued.
        '''
        self._ensure_open()
        target = run_id or self._active_run_id or self.last_run_id
        if not target:
            return False
        return self._agent.cancel(target)

    def reset(self) -> None:
        '''Forget message history and the Agent's last outcome.

        State files are left in place; a later ask starts a fresh conversation
        in the same session id.  Not allowed while an ask or agent run is live.
        '''
        if not self._lock.acquire(blocking=False):
            raise SessionBusy('session is busy with an active ask')
        try:
            self._ensure_open()
            if self._agent.is_running():
                raise SessionBusy('agent is still running; wait or cancel first')
            self._agent.reset()
            self.last_result = None
            self.last_run_id = ''
            self._agent.last_run_id = ''
            if self._compaction_plugin is not None:
                self._compaction_plugin.unpin('task')
            self.last_eval_record = None
        finally:
            self._lock.release()
