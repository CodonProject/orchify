'''A small Lead + Worker controller for the harness.

M0 gave each Team one ordinary :class:`Session` as its Lead and a
``delegate`` tool whose workers were read-only.  The controller now supports
the profile boundary: workers can use a separate profile (for example a
research worker without ``save_report``) and, for coding write workers, an
isolated workspace copy (or a git worktree) whose file changes are merged by
the Lead only when the original paths have not moved.  Workers still return a
structured
:class:`WorkerResult`; they never share the Lead's conversation.

This is a coordination layer, not a replacement for the core run loop or the
existing Group/Delegation APIs.  Shared-write claim protocols remain a later
step; unisolated write workers are refused.
'''

from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from orchify.errors import RunFailed, RunTimeout
from orchify.tool import Tool

from orchify.harness.claims import ResultEnvelope, merge_envelopes
from orchify.harness.eval import EvalRecord
from orchify.harness.session import Session, SessionBusy, SessionResult
from orchify.harness.task import TaskSpec
from orchify.harness.verifier import (
    FunctionVerifier,
    VerificationContext,
    VerificationResult,
)
from orchify.harness.workspace import Workspace
from orchify.harness.isolation import (
    IsolationError,
    MergeConflict,
    copy_isolated_workspace,
    merge_isolated_workspace,
    remove_worktree_isolated_workspace,
    snapshot_workspace,
    worktree_isolated_workspace,
)


_ROLE_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')
_TEAM_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$')


class TeamError(RuntimeError):
    '''Base error for Team configuration and lifecycle failures.'''


class TeamClosed(TeamError):
    '''Raised when an operation targets a closed Team.'''


@dataclass
class Role:
    '''A worker role.

    Attributes:
        name (str): Role name used in the delegate tool.
        description (str): Short description shown to the Lead.
        instructions (str): Extra worker-only instructions appended to the
            worker's system prompt.
        max_steps (int): Per-task model/tool step cap for workers in this role.
    '''

    name: str
    description: str = ''
    instructions: str = ''
    max_steps: int = 20


@dataclass(frozen=True)
class WorkerSpec:
    '''Optional per-role overrides for a profile-configured worker.'''

    permission: Optional[str] = None
    isolation: Optional[str] = None
    instructions: str = ''
    max_steps: Optional[int] = None


@dataclass
class WorkerResult:
    '''Structured result of one delegated read-only task.'''

    role: str
    task: str
    status: str
    answer: str = ''
    error: str = ''
    run_id: str = ''
    session_id: str = ''
    stop_reason: str = ''
    steps: int = 0
    usage: Dict[str, Any] = field(default_factory=dict)
    budget: Optional[Dict[str, Any]] = None
    duration: float = 0.0
    changed_paths: List[str] = field(default_factory=list)
    verification: Optional[VerificationResult] = None
    merge_verification: Optional[VerificationResult] = None
    envelope: Optional[ResultEnvelope] = None

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly copy of the result.'''
        return {
            'role': self.role,
            'task': self.task,
            'status': self.status,
            'answer': self.answer,
            'error': self.error,
            'run_id': self.run_id,
            'session_id': self.session_id,
            'stop_reason': self.stop_reason,
            'steps': self.steps,
            'usage': dict(self.usage),
            'budget': dict(self.budget) if self.budget is not None else None,
            'duration': round(self.duration, 3),
            'changed_paths': list(self.changed_paths),
            'verification': (
                self.verification.as_dict()
                if self.verification is not None
                else None
            ),
            'merge_verification': (
                self.merge_verification.as_dict()
                if self.merge_verification is not None
                else None
            ),
            'envelope': (
                self.envelope.as_dict() if self.envelope is not None else None
            ),
        }


def _coerce_roles(
    roles: Optional[
        Union[
            Iterable[Role],
            Mapping[str, Union[Role, str]],
        ]
    ] = None,
) -> List[Role]:
    '''Normalize role input into an ordered list of :class:`Role` objects.'''
    if roles is None:
        return [Role('worker', description='General read-only investigator.')]
    if isinstance(roles, Mapping):
        values: List[Role] = []
        for name, value in roles.items():
            if isinstance(value, Role):
                role = value
                if not role.name:
                    role = Role(
                        name=str(name),
                        description=role.description,
                        instructions=role.instructions,
                        max_steps=role.max_steps,
                    )
            elif isinstance(value, str):
                role = Role(name=str(name), description=value)
            else:
                raise TeamError(
                    f'role {name!r} must be a Role or a description string'
                )
            values.append(role)
    else:
        values = list(roles)
        if any(not isinstance(role, Role) for role in values):
            raise TeamError('roles must contain Role instances')
    if not values:
        raise TeamError('at least one worker role is required')
    seen = set()
    for role in values:
        if not _ROLE_NAME_RE.match(role.name):
            raise TeamError(
                f'invalid role name {role.name!r}; use letters, digits, dot, '
                'underscore or dash'
            )
        if role.name in seen:
            raise TeamError(f'duplicate role name: {role.name}')
        seen.add(role.name)
        if (
            not isinstance(role.max_steps, int)
            or isinstance(role.max_steps, bool)
            or role.max_steps <= 0
        ):
            raise TeamError(f'role {role.name!r} max_steps must be a positive integer')
    return values


def _profile_label(profile: Any) -> str:
    '''Return the human-readable label for a profile selector.'''
    if profile is None:
        return 'coding'
    if isinstance(profile, str):
        return profile
    return str(getattr(profile, 'name', '') or 'custom')


def _coerce_worker_specs(
    specs: Optional[Mapping[str, Union[WorkerSpec, Mapping[str, Any]]]],
    roles: Sequence[Role],
) -> Dict[str, WorkerSpec]:
    '''Normalize per-role worker overrides and reject unknown role names.'''
    if specs is None:
        return {}
    if not isinstance(specs, Mapping):
        raise TeamError('worker_specs must be a mapping or None')
    names = {role.name for role in roles}
    result: Dict[str, WorkerSpec] = {}
    for name, value in specs.items():
        if str(name) not in names:
            raise TeamError(f'worker_specs references unknown role {name!r}')
        if isinstance(value, WorkerSpec):
            spec = value
        elif isinstance(value, Mapping):
            try:
                spec = WorkerSpec(**dict(value))
            except TypeError as exc:
                raise TeamError(
                    f'invalid worker spec for role {name!r}: {exc}'
                ) from exc
        else:
            raise TeamError(
                f'worker spec for role {name!r} must be a WorkerSpec or mapping'
            )
        result[str(name)] = spec
    return result


def _validate_worker_settings(
    role_name: str,
    permission: Optional[str],
    isolation: str,
    profile_label: str,
    max_steps: Optional[int],
) -> None:
    '''Validate effective execution settings for one worker role.'''
    if isolation not in ('none', 'copy', 'worktree'):
        raise TeamError(
            f'role {role_name!r} isolation must be none, copy or worktree'
        )
    if permission not in (
        None, 'read_only', 'workspace_write', 'full_access'
    ):
        raise TeamError(
            f'role {role_name!r} worker_permission must be None, read_only, '
            'workspace_write or full_access'
        )
    if isolation == 'none' and permission in (
        'workspace_write', 'full_access'
    ):
        raise TeamError(
            f'role {role_name!r}: write worker permissions require '
            'isolation="copy" or "worktree"'
        )
    if (
        profile_label == 'coding'
        and permission is None
        and isolation == 'none'
    ):
        raise TeamError(
            f'role {role_name!r}: coding workers need '
            'worker_permission="read_only" unless isolation is copy/worktree'
        )
    if max_steps is not None and (
        not isinstance(max_steps, int)
        or isinstance(max_steps, bool)
        or max_steps <= 0
    ):
        raise TeamError(
            f'role {role_name!r} worker spec max_steps must be a positive integer'
        )


class Team:
    '''Lead Session plus a small pool of transient worker Sessions.

    Args:
        workspace: Workspace root, or an existing Workspace.
        llm: Shared LLM client.  When omitted the Lead Session creates one from
            the environment and all workers reuse it.
        roles: Worker roles (iterable of :class:`Role`, or mapping name to
            Role/description string).  Defaults to one generic ``worker`` role.
        permission: Permission preset for the Lead.  ``None`` lets the profile
            choose (coding defaults to ``workspace_write``, research manages
            its own policy).
        profile: Harness profile name or object for the Lead.  Profiles may be
            given directly or by name (``coding``/``research``).
        profile_config: Optional mapping passed to a named profile.
        worker_profile: Optional profile name/object used by workers.  Defaults
            to the Lead's profile.
        worker_profile_config: Optional mapping for the worker profile.
        worker_permission: Permission preset for workers.  Defaults to
            ``read_only``.  For profiles that manage their own policy (research),
            pass ``None``.  Write presets require ``isolation='copy'`` or
            ``isolation='worktree'``.
        isolation: ``'none'`` (default), ``'copy'`` or ``'worktree'``.
            ``'copy'`` gives each worker its own workspace copy; ``'worktree'``
            gives it a detached git worktree mirroring the current files.
            Changed paths are merged back only when they do not conflict with
            changes in the original workspace.
        merge_verifier: Optional verifier object (or callable) run against the
            Lead workspace after an isolated worker's changes are merged.
        require_merge_verification: When true, a merged worker result is only
            ``ok`` if its merge verifier returns ``passed``.  Failed and
            inconclusive runs become ``merge_verification_failed`` and
            ``merge_unverified`` respectively.
        max_workers: Maximum concurrently running workers.
        worker_timeout: Per-delegated-task timeout in seconds.
        max_worker_calls: Maximum number of delegated tasks for this Team.
        max_worker_steps: Default per-worker step cap; a Role may override it.
        team_id: Stable id used in session ids; generated when omitted.
        state_dir: Explicit state directory for the Lead Session.
        max_steps: Default per-ask step cap for the Lead.
        name: Base Agent name for the Lead Session.
        instructions: Extra Lead instructions.  Team instructions are appended
            automatically.
        compaction: Enable the per-Session compaction plugin (Lead and workers).
        prompt_cache: Enable prompt cache hints on the Lead and workers.
        budget_tokens: Optional Team-lifetime token budget across Lead and
            workers.  Worker delegations are serialized while a Team budget is
            configured so workers cannot oversubscribe the shared budget.
        budget_usd: Optional Team-lifetime USD budget across Lead and workers.
        budget_seconds: Optional Team-lifetime time budget across Lead and
            workers, measured from Team construction.
        model: Model id shared by Lead and workers.
    '''

    def __init__(
        self,
        workspace: Union[str, Workspace],
        llm: Optional[Any] = None,
        *,
        roles: Optional[
            Union[Iterable[Role], Mapping[str, Union[Role, str]]]
        ] = None,
        permission: Optional[str] = None,
        profile: Optional[Any] = None,
        profile_config: Optional[Mapping[str, Any]] = None,
        worker_profile: Optional[Any] = None,
        worker_profile_config: Optional[Mapping[str, Any]] = None,
        worker_permission: Optional[str] = 'read_only',
        isolation: str = 'none',
        worker_specs: Optional[Mapping[str, Union[WorkerSpec, Mapping[str, Any]]]] = None,
        require_worker_verification: bool = False,
        merge_verifier: Optional[Any] = None,
        require_merge_verification: bool = False,
        max_workers: int = 4,
        worker_timeout: float = 600.0,
        max_worker_calls: int = 32,
        max_worker_steps: int = 20,
        team_id: Optional[str] = None,
        state_dir: Optional[str] = None,
        max_steps: int = 40,
        name: str = 'team',
        instructions: str = '',
        compaction: bool = True,
        prompt_cache: bool = True,
        budget_tokens: Optional[int] = None,
        budget_usd: Optional[float] = None,
        budget_seconds: Optional[float] = None,
        model: Optional[str] = None,
    ):
        if (
            not isinstance(max_workers, int)
            or isinstance(max_workers, bool)
            or max_workers <= 0
        ):
            raise TeamError('max_workers must be a positive integer')
        if (
            not isinstance(max_worker_calls, int)
            or isinstance(max_worker_calls, bool)
            or max_worker_calls <= 0
        ):
            raise TeamError('max_worker_calls must be a positive integer')
        if not isinstance(worker_timeout, (int, float)) or worker_timeout <= 0:
            raise TeamError('worker_timeout must be a positive number')
        if (
            not isinstance(max_worker_steps, int)
            or isinstance(max_worker_steps, bool)
            or max_worker_steps <= 0
        ):
            raise TeamError('max_worker_steps must be a positive integer')
        for label, value in (
            ('budget_tokens', budget_tokens),
            ('budget_usd', budget_usd),
            ('budget_seconds', budget_seconds),
        ):
            if value is not None and (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or value <= 0
            ):
                raise TeamError(f'{label} must be a positive number')
        if isolation not in ('none', 'copy', 'worktree'):
            raise TeamError("isolation must be 'none', 'copy' or 'worktree'")
        if profile_config is not None and not isinstance(profile_config, Mapping):
            raise TeamError('profile_config must be a mapping or None')
        if worker_profile_config is not None and not isinstance(
            worker_profile_config, Mapping
        ):
            raise TeamError('worker_profile_config must be a mapping or None')
        if merge_verifier is not None and not callable(merge_verifier):
            if not callable(getattr(merge_verifier, 'verify', None)):
                raise TeamError(
                    'merge_verifier must be callable or provide verify(context)'
                )
        elif merge_verifier is not None and not callable(
            getattr(merge_verifier, 'verify', None)
        ):
            merge_verifier = FunctionVerifier(
                merge_verifier,
                name=str(getattr(merge_verifier, '__name__', '') or 'merge'),
            )
        effective_profile = worker_profile if worker_profile is not None else profile
        worker_profile_label = _profile_label(effective_profile)
        if isolation == 'none' and worker_permission in (
            'workspace_write', 'full_access'
        ):
            raise TeamError(
                'write worker permissions require isolation="copy" or '
                '"worktree"'
            )
        if (
            worker_profile_label == 'coding'
            and worker_permission is None
            and isolation == 'none'
        ):
            raise TeamError(
                'coding workers need worker_permission="read_only" unless '
                'isolation="copy" or "worktree"'
            )
        if worker_permission not in (
            None, 'read_only', 'workspace_write', 'full_access'
        ):
            raise TeamError(
                'worker_permission must be None, read_only, workspace_write '
                'or full_access'
            )

        self.roles = _coerce_roles(roles)
        self.role_map = {role.name: role for role in self.roles}
        self.worker_specs = _coerce_worker_specs(worker_specs, self.roles)
        self.permission = permission
        self.profile = profile
        self.profile_config = (
            dict(profile_config) if profile_config is not None else None
        )
        self.worker_profile = worker_profile
        self.worker_profile_config = (
            dict(worker_profile_config)
            if worker_profile_config is not None
            else None
        )
        self.worker_permission = worker_permission
        self.isolation = isolation
        self.require_worker_verification = bool(require_worker_verification)
        self.require_merge_verification = bool(require_merge_verification)
        self._merge_verifier = merge_verifier
        for role_name, spec in self.worker_specs.items():
            permission = (
                spec.permission
                if spec.permission is not None
                else worker_permission
            )
            role_isolation = (
                spec.isolation if spec.isolation is not None else isolation
            )
            _validate_worker_settings(
                role_name,
                permission,
                role_isolation,
                worker_profile_label,
                spec.max_steps,
            )
        self._worker_profile_label = worker_profile_label
        self._merge_lock = threading.Lock()
        self.max_workers = max_workers
        self.worker_timeout = float(worker_timeout)
        self.max_worker_calls = max_worker_calls
        self.max_worker_steps = max_worker_steps
        self.compaction = bool(compaction)
        self.prompt_cache = bool(prompt_cache)
        self.budget_tokens = budget_tokens
        self.budget_usd = budget_usd
        self.budget_seconds = budget_seconds

        if team_id is None:
            team_id = 'team-' + uuid.uuid4().hex[:10]
        if not _TEAM_ID_RE.match(team_id):
            raise TeamError(
                'team_id must start with a letter or digit and contain only '
                'letters, digits, dot, underscore or dash (max 80 characters)'
            )
        self.team_id = team_id
        self._started = time.monotonic()
        self._lock = threading.Lock()
        self._results: List[WorkerResult] = []
        self._tokens_used = 0
        self._cost_used = 0.0
        self._worker_calls = 0
        self._worker_index = 0
        self._closed = False
        self._slots = threading.BoundedSemaphore(max_workers)
        self._budget_lock = threading.Lock()
        self._active_workers: Dict[str, Session] = {}

        delegate = Tool(
            func=self._delegate_tool,
            name='delegate',
            description=self._delegate_description(),
            parameters_schema={
                'type': 'object',
                'properties': {
                    'role': {
                        'type': 'string',
                        'enum': [role.name for role in self.roles],
                        'description': 'Worker role name.',
                    },
                    'task': {
                        'type': 'string',
                        'description': (
                            'A self-contained task. The worker cannot see '
                            'this conversation.'
                        ),
                    },
                },
                'required': ['role', 'task'],
                'additionalProperties': False,
            },
            cache=False,
        )
        self.delegate_tool = delegate

        lead_instructions = self._lead_instructions(instructions)
        session_kwargs: Dict[str, Any] = {
            'permission': permission,
            'profile': profile,
            'profile_config': profile_config,
            'allow_tools': ('delegate',),
            'extra_tools': [delegate],
            'instructions': lead_instructions,
            'max_steps': max_steps,
            'name': name,
            'compaction': compaction,
            'prompt_cache': prompt_cache,
            'model': model,
        }
        if state_dir is not None:
            session_kwargs['state_dir'] = state_dir
        if budget_tokens is not None:
            session_kwargs['budget_tokens'] = budget_tokens
        if budget_usd is not None:
            session_kwargs['budget_usd'] = budget_usd
        if budget_seconds is not None:
            session_kwargs['budget_seconds'] = budget_seconds
        try:
            self.lead = Session(
                workspace,
                llm,
                session_id=f'{team_id}-lead',
                **session_kwargs,
            )
        except Exception as exc:
            raise TeamError(f'could not create the Lead session: {exc}') from exc

        self.workspace = self.lead.workspace
        self.llm = self.lead.llm
        self.model = self.lead.model
        self.permission = self.lead.permission

    # -- public surface -----------------------------------------------------

    @property
    def results(self) -> List[WorkerResult]:
        '''All delegated results, oldest first.'''
        with self._lock:
            return list(self._results)

    @property
    def usage(self) -> Dict[str, Any]:
        '''Team-lifetime token/cost/time accounting.'''
        with self._lock:
            elapsed = time.monotonic() - self._started
            return {
                'total_tokens': self._tokens_used,
                'cost_usd': round(self._cost_used, 6),
                'elapsed': round(elapsed, 3),
                'worker_calls': self._worker_calls,
                'limits': {
                    'tokens': self.budget_tokens,
                    'usd': self.budget_usd,
                    'seconds': self.budget_seconds,
                },
            }

    def _role_settings(self, role_name: str) -> Tuple[Optional[str], str]:
        '''Return effective (permission, isolation) for one worker role.'''
        spec = self.worker_specs.get(role_name)
        permission = (
            spec.permission
            if spec is not None and spec.permission is not None
            else self.worker_permission
        )
        isolation = (
            spec.isolation
            if spec is not None and spec.isolation is not None
            else self.isolation
        )
        return permission, isolation

    def ask(
        self,
        user_input: str,
        *,
        max_steps: Optional[int] = None,
        timeout: Optional[float] = None,
        **run_kwargs: Any,
    ) -> SessionResult:
        '''Run the Lead and return its terminal SessionResult.'''
        self._ensure_open()
        budget_error = self._budget_error()
        if budget_error:
            raise TeamError(budget_error)
        if self.budget_seconds is not None:
            remaining = self._remaining_seconds()
            if remaining <= 0:
                raise TeamError('Team time budget exhausted')
            timeout = remaining if timeout is None else min(timeout, remaining)
        result = self.lead.ask(
            user_input, max_steps=max_steps, timeout=timeout, **run_kwargs
        )
        self._record_usage(result)
        return result

    def cancel(self, session_id: Optional[str] = None) -> bool:
        '''Request cancellation of one active worker or the whole Team.'''
        with self._lock:
            if session_id is None:
                workers = list(self._active_workers.values())
                lead = self.lead
            else:
                worker = self._active_workers.get(session_id)
                if worker is None:
                    return False
                workers = [worker]
                lead = None
        cancelled = False
        for worker in workers:
            try:
                cancelled = worker.cancel() or cancelled
            except Exception:
                pass
        if lead is not None:
            try:
                cancelled = lead.cancel() or cancelled
            except Exception:
                pass
        return cancelled

    @property
    def envelope(self) -> Optional[ResultEnvelope]:
        '''Merged claim/evidence view of all available Team results.'''
        envelopes: List[ResultEnvelope] = []
        lead_result = self.lead.last_result
        if lead_result is not None and lead_result.envelope is not None:
            envelopes.append(lead_result.envelope)
        for result in self.results:
            if result.envelope is not None:
                envelopes.append(result.envelope)
        if not envelopes:
            return None
        answer = ''
        if lead_result is not None:
            answer = lead_result.answer
        return merge_envelopes(envelopes, answer=answer)

    def eval_record(self) -> Optional[EvalRecord]:
        '''Build a Team-level evaluation record from Lead and worker data.'''
        if not self.results and self.lead.last_result is None:
            return None
        lead_result = self.lead.last_result
        envelope = self.envelope
        usage = self.usage
        task = None
        if lead_result is not None and lead_result.task is not None:
            if hasattr(lead_result.task, 'as_dict'):
                task = lead_result.task.as_dict()
            elif isinstance(lead_result.task, Mapping):
                task = dict(lead_result.task)
        verification = None
        if lead_result is not None and lead_result.verification is not None:
            verification = lead_result.verification.as_dict()
        elif self.results and self.results[-1].verification is not None:
            verification = self.results[-1].verification.as_dict()
        merge_verification = None
        for item in reversed(self.results):
            if item.merge_verification is not None:
                merge_verification = item.merge_verification.as_dict()
                break
        worker_meta = [
            {
                'session_id': item.session_id,
                'role': item.role,
                'status': item.status,
                'verification': (
                    item.verification.as_dict()
                    if item.verification is not None
                    else None
                ),
                'merge_verification': (
                    item.merge_verification.as_dict()
                    if item.merge_verification is not None
                    else None
                ),
            }
            for item in self.results
        ]
        return EvalRecord(
            profile='team',
            profile_version='1',
            model=self.model or '',
            provider=type(self.llm).__name__,
            parameters={
                'team_id': self.team_id,
                'roles': [role.name for role in self.roles],
                'max_workers': self.max_workers,
                'isolation': self.isolation,
            },
            permissions={'worker': self.worker_permission},
            context={'compaction': self.compaction, 'prompt_cache': self.prompt_cache},
            task=task,
            run_id=lead_result.run_id if lead_result is not None else '',
            budget=lead_result.budget if lead_result is not None else None,
            limits=usage['limits'],
            stop_reason=lead_result.stop_reason if lead_result is not None else '',
            status=lead_result.status if lead_result is not None else '',
            usage={
                'total_tokens': usage['total_tokens'],
                'cost_usd': usage['cost_usd'],
            },
            cost_usd=usage['cost_usd'],
            verification=verification,
            merge_verification=merge_verification,
            claim_counts=envelope.claim_counts() if envelope is not None else {},
            evidence_count=len(envelope.evidence) if envelope is not None else 0,
            conflict_count=len(envelope.conflicts) if envelope is not None else 0,
            artifact_count=len(envelope.artifacts) if envelope is not None else 0,
            metadata={
                'team_id': self.team_id,
                'elapsed': usage['elapsed'],
                'worker_calls': usage['worker_calls'],
                'worker_results': worker_meta,
            },
        )

    def delegate(self, role: str, task: str) -> WorkerResult:
        '''Run one worker task, serializing when a Team budget is active.'''
        if (
            self.budget_tokens is not None
            or self.budget_usd is not None
            or self.budget_seconds is not None
        ):
            with self._budget_lock:
                return self._delegate_locked(role, task)
        return self._delegate_locked(role, task)

    def _delegate_locked(self, role: str, task: str) -> WorkerResult:
        '''Run one worker task and return its structured result.'''
        self._ensure_open()
        if not isinstance(task, str) or not task.strip():
            raise TeamError('task must be a non-empty string')
        if role not in self.role_map:
            raise TeamError(
                f'unknown worker role {role!r}; available roles: '
                + ', '.join(self.role_map)
            )
        selected = self.role_map[role]
        role_permission, role_isolation = self._role_settings(role)
        spec = self.worker_specs.get(role)
        role_max_steps = (
            spec.max_steps
            if spec is not None and spec.max_steps is not None
            else selected.max_steps
        )

        with self._lock:
            if self._closed:
                raise TeamClosed('team is closed')
            if self._worker_calls >= self.max_worker_calls:
                return WorkerResult(
                    role=role,
                    task=task,
                    status='limit',
                    error='worker call limit reached',
                )
            self._worker_calls += 1
            self._worker_index += 1
            index = self._worker_index
            session_id = f'{self.team_id}-w{index}'
            if len(session_id) > 128:
                # The team id is capped at 80 but keep this defensive.
                session_id = session_id[-128:]

        budget_error = self._budget_error()
        if budget_error:
            result = WorkerResult(
                role=role,
                task=task,
                status='budget',
                error=budget_error,
                session_id=session_id,
            )
            self._append_result(result)
            return result

        wait_seconds = self._remaining_seconds()
        acquired = False
        if wait_seconds is None:
            acquired = self._slots.acquire(timeout=self.worker_timeout)
        else:
            acquired = self._slots.acquire(timeout=max(0.0, wait_seconds))
        if not acquired:
            result = WorkerResult(
                role=role,
                task=task,
                status='timeout',
                error='timed out waiting for a free worker slot',
                session_id=session_id,
            )
            self._append_result(result)
            return result

        started = time.monotonic()
        worker: Optional[Session] = None
        result: Optional[WorkerResult] = None
        worker_workspace = self.workspace
        baseline: Optional[Dict[str, str]] = None
        isolated_root: Optional[str] = None
        worktree_created = False
        merged = False
        try:
            if role_isolation in ('copy', 'worktree'):
                with self.workspace.read_lock():
                    baseline = snapshot_workspace(self.workspace)
                    isolated_root = tempfile.mkdtemp(
                        prefix=f'orchify-{self.team_id}-w{index}-'
                    )
                    isolated_path = Path(isolated_root) / 'workspace'
                    if role_isolation == 'copy':
                        worker_workspace = copy_isolated_workspace(
                            self.workspace,
                            isolated_path,
                        )
                    else:
                        worker_workspace = worktree_isolated_workspace(
                            self.workspace,
                            isolated_path,
                        )
                        worktree_created = True
            worker_kwargs: Dict[str, Any] = {
                'session_id': session_id,
                'events': False,
                'checkpoints': False,
                'permission': role_permission,
                'profile': (
                    self.worker_profile
                    if self.worker_profile is not None
                    else self.profile
                ),
                'profile_config': self._worker_profile_config(),
                'name': 'worker-' + role,
                'instructions': self._worker_instructions(
                    selected,
                    permission=role_permission,
                    isolation=role_isolation,
                    extra_instructions=spec.instructions if spec else '',
                ),
                'model': self.model,
                'max_steps': role_max_steps,
                'compaction': self.compaction,
                'prompt_cache': self.prompt_cache,
            }
            remaining_tokens = self._remaining_tokens()
            remaining_usd = self._remaining_usd()
            remaining_seconds = self._remaining_seconds()
            if remaining_tokens is not None:
                worker_kwargs['budget_tokens'] = max(1, remaining_tokens)
            if remaining_usd is not None:
                worker_kwargs['budget_usd'] = max(0.000001, remaining_usd)
            if remaining_seconds is not None:
                worker_kwargs['budget_seconds'] = max(0.001, remaining_seconds)
            timeout = self.worker_timeout
            if remaining_seconds is not None:
                timeout = min(timeout, max(0.001, remaining_seconds))
            worker = Session(worker_workspace, self.llm, **worker_kwargs)
            with self._lock:
                self._active_workers[session_id] = worker
            try:
                result = worker.ask(
                    task.strip(),
                    max_steps=role_max_steps,
                    timeout=timeout,
                )
            except RunTimeout as exc:
                result = WorkerResult(
                    role=role,
                    task=task,
                    status='timeout',
                    error=str(exc),
                    run_id=str(getattr(exc, 'run_id', '') or ''),
                    session_id=session_id,
                    duration=time.monotonic() - started,
                )
            except RunFailed as exc:
                result = WorkerResult(
                    role=role,
                    task=task,
                    status='error',
                    error=str(exc),
                    run_id=str(getattr(exc, 'run_id', '') or ''),
                    session_id=session_id,
                    duration=time.monotonic() - started,
                )
            except Exception as exc:
                result = WorkerResult(
                    role=role,
                    task=task,
                    status='error',
                    error=f'{type(exc).__name__}: {exc}',
                    session_id=session_id,
                    duration=time.monotonic() - started,
                )
            else:
                result = self._worker_result(role, task, result, session_id, started)
        except Exception as exc:
            result = WorkerResult(
                role=role,
                task=task,
                status='error',
                error=f'{type(exc).__name__}: {exc}',
                session_id=session_id,
                duration=time.monotonic() - started,
            )
        finally:
            with self._lock:
                self._active_workers.pop(session_id, None)
            if worker is not None:
                try:
                    worker.close()
                except SessionBusy:
                    # A timed-out Agent may still have a tool thread unwinding.
                    # Its Session is not allowed to keep a live hook forever.
                    try:
                        worker.agent.wait(result.run_id if result else None, timeout=2.0)
                    except Exception:
                        pass
                    try:
                        worker.close()
                    except Exception:
                        pass
                except Exception:
                    pass
            self._slots.release()

        assert result is not None
        if self.require_worker_verification and result.status == 'ok':
            verification = result.verification
            if verification is None or verification.status in (
                'unverified', 'unknown'
            ):
                result.status = 'unverified'
                feedback = (
                    verification.feedback if verification is not None else ''
                )
                result.error = 'worker result is not verified'
                if feedback:
                    result.error += f': {feedback}'
            elif verification.status == 'failed':
                result.status = 'verification_failed'
                result.error = 'worker verification failed'
                if verification.feedback:
                    result.error += f': {verification.feedback}'
        if isolated_root is not None:
            try:
                if (
                    result.status == 'ok'
                    and baseline is not None
                    and worker_workspace is not self.workspace
                ):
                    try:
                        with self._merge_lock:
                            result.changed_paths = merge_isolated_workspace(
                                self.workspace,
                                baseline,
                                worker_workspace,
                            )
                        merged = True
                    except MergeConflict as exc:
                        result.status = 'conflict'
                        result.error = str(exc)
                    except Exception as exc:
                        result.status = 'error'
                        result.error = f'{type(exc).__name__}: {exc}'
            finally:
                if worktree_created and worker_workspace is not self.workspace:
                    try:
                        remove_worktree_isolated_workspace(
                            self.workspace,
                            worker_workspace.root,
                        )
                    except Exception:
                        pass
                shutil.rmtree(isolated_root, ignore_errors=True)
        if merged:
            self._verify_merge(result, role, task, role_isolation)
        self._append_result(result)
        return result

    def _verify_merge(
        self,
        result: WorkerResult,
        role: str,
        task: str,
        isolation: str,
    ) -> None:
        '''Optionally verify the merged workspace after an isolated worker.'''
        verifier = self._merge_verifier
        if verifier is None:
            if not self.require_merge_verification:
                return
            outcome = VerificationResult.unverified(
                'no merge verifier configured',
                verifier='merge',
            )
        else:
            name = str(getattr(verifier, 'name', '') or 'merge')
            context = VerificationContext(
                task=TaskSpec(
                    goal=task,
                    metadata={'role': role, 'phase': 'merge'},
                ),
                workspace=self.workspace,
                artifacts=self.lead.artifacts,
                result=result,
                session_id=result.session_id,
                run_id=result.run_id,
                profile=self.lead.profile_name,
                profile_version=self.lead.profile_version,
                metadata={
                    'phase': 'merge',
                    'role': role,
                    'team_id': self.team_id,
                    'isolation': isolation,
                    'changed_paths': list(result.changed_paths),
                },
            )
            try:
                outcome = verifier.verify(context)
            except Exception as exc:
                outcome = VerificationResult.unknown(
                    f'merge verifier failed: {type(exc).__name__}: {exc}',
                    verifier=name,
                )
            if not isinstance(outcome, VerificationResult):
                outcome = VerificationResult.unknown(
                    'merge verifier returned an invalid result',
                    verifier=name,
                )
        result.merge_verification = outcome
        if not self.require_merge_verification or outcome.status == 'passed':
            return
        if outcome.status == 'failed':
            result.status = 'merge_verification_failed'
            result.error = 'merged workspace verification failed'
        else:
            result.status = 'merge_unverified'
            result.error = 'merged workspace is not verified'
        if outcome.feedback:
            result.error += f': {outcome.feedback}'

    def close(self) -> None:
        '''Close the Lead Session. Safe to call more than once.'''
        with self._lock:
            if self._closed:
                return
        self.lead.close()
        with self._lock:
            self._closed = True

    def __enter__(self) -> 'Team':
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    # -- delegate tool ------------------------------------------------------

    def _delegate_tool(self, role: str, task: str) -> str:
        try:
            result = self.delegate(role, task)
        except TeamError as exc:
            result = WorkerResult(
                role=str(role),
                task=str(task),
                status='error',
                error=str(exc),
            )
        except Exception as exc:
            result = WorkerResult(
                role=str(role),
                task=str(task),
                status='error',
                error=f'{type(exc).__name__}: {exc}',
            )
        return json.dumps(result.as_dict(), ensure_ascii=False)

    def _delegate_description(self) -> str:
        roles = '; '.join(
            f'{role.name} = {self._role_display(role)}'
            for role in self.roles
        )
        settings = [self._role_settings(role.name) for role in self.roles]
        all_read_only = all(
            permission == 'read_only' for permission, _ in settings
        )
        any_isolated = any(
            isolation in ('copy', 'worktree') for _, isolation in settings
        )
        if self._worker_profile_label == 'research':
            description = (
                'Delegate a self-contained research section to a fresh worker. '
                'Workers see only the task text; they can search, fetch '
                'sources and save notes, but cannot write the final report. '
                'Available roles: '
            )
        elif all_read_only:
            description = (
                'Delegate a self-contained read-only investigation to a fresh '
                'worker. Workers see only the task text, cannot write files, '
                'run commands or ask questions. Available roles: '
            )
        elif any_isolated:
            description = (
                'Delegate a self-contained task to a fresh worker with an '
                'isolated workspace copy. Workers see only the task '
                'text; their file changes are returned as changed_paths and '
                'merged by the Lead only when they do not conflict. Available '
                'roles: '
            )
        else:
            description = (
                'Delegate a self-contained task to a fresh worker. Workers '
                'see only the task text. Available roles: '
            )
        return description + roles + '.'

    def _role_display(self, role: Role) -> str:
        text = role.description or self._role_default_description(role.name)
        spec = self.worker_specs.get(role.name)
        if spec is not None:
            permission, isolation = self._role_settings(role.name)
            parts = []
            if permission is not None:
                parts.append(f'permission={permission}')
            if isolation != 'none':
                parts.append(f'isolation={isolation}')
            if parts:
                text += ' (' + ', '.join(parts) + ')'
        return text

    def _role_default_description(self, role_name: Optional[str] = None) -> str:
        if self._worker_profile_label == 'research':
            return 'research worker'
        if role_name is None:
            permission, isolation = self.worker_permission, self.isolation
        else:
            permission, isolation = self._role_settings(role_name)
        if permission == 'read_only':
            return 'read-only worker'
        if isolation in ('copy', 'worktree'):
            return 'isolated worker'
        return 'worker'

    def _lead_instructions(self, extra: str) -> str:
        settings = [self._role_settings(role.name) for role in self.roles]
        all_read_only = all(
            permission == 'read_only' for permission, _ in settings
        )
        any_isolated = any(
            isolation in ('copy', 'worktree') for _, isolation in settings
        )
        if self._worker_profile_label == 'research':
            block = [
                'Team delegation (research):',
                'You may call the delegate tool to send a self-contained '
                'research section to a worker. Workers only see your task '
                'text; they can search, fetch sources and save notes, but '
                'they cannot write the final report. Assemble their notes and '
                'write the final report yourself.',
                'Available roles:',
            ]
        elif all_read_only:
            block = [
                'Team delegation (M0):',
                'You may call the delegate tool to send a self-contained '
                'read-only task to a worker. Workers only see your task text; '
                'they cannot see this conversation, write files or run '
                'commands. Give them enough context in the task and verify '
                'their answers yourself.',
                'Available roles:',
            ]
        elif any_isolated:
            block = [
                'Team delegation (isolated):',
                'You may call the delegate tool to send a self-contained task '
                'to a worker with an isolated workspace copy. Workers '
                'only see your task text. Their file changes are returned as '
                'changed_paths and merged into the workspace only when they '
                'do not conflict; review and verify the result.',
                'Available roles:',
            ]
        else:
            block = [
                'Team delegation:',
                'You may call the delegate tool to send a self-contained task '
                'to a worker. Workers only see your task text. Give them '
                'enough context and verify their answers yourself.',
                'Available roles:',
            ]
        for role in self.roles:
            block.append(f'- {role.name}: {self._role_display(role)}')
        team_text = '\n'.join(block)
        extra_parts = [str(extra or '').strip()]
        for role_name, spec in self.worker_specs.items():
            text = str(spec.instructions or '').strip()
            if text:
                extra_parts.append(f'Worker role {role_name}: {text}')
        merged_extra = '\n'.join(part for part in extra_parts if part)
        return (merged_extra + '\n\n' + team_text) if merged_extra else team_text

    def _worker_instructions(
        self,
        role: Role,
        *,
        permission: Optional[str] = None,
        isolation: Optional[str] = None,
        extra_instructions: str = '',
    ) -> str:
        permission = self.worker_permission if permission is None else permission
        isolation = self.isolation if isolation is None else isolation
        if self._worker_profile_label == 'research':
            lines = [
                f'You are the research worker role "{role.name}".',
                'You only see the delegated task. Use search and fetch_url to '
                'gather evidence, and save your findings as note artifacts with '
                'save_note. Do not write the final report; the Lead assembles '
                'it. Cite fetched source ids as [src:<id>]. Return a concise '
                'summary of the findings and gaps.',
            ]
        elif permission == 'read_only':
            lines = [
                f'You are the read-only worker role "{role.name}".',
                'You only see the delegated task. Complete it using read_file, '
                'glob and grep. You cannot write files, edit files, run commands '
                'or ask questions. Return a concise, evidence-backed answer.',
            ]
        elif isolation in ('copy', 'worktree'):
            lines = [
                f'You are the worker role "{role.name}".',
                'You only see the delegated task and an isolated workspace '
                'copy. Complete it using the tools available. Your file '
                'changes are returned as changed_paths and merged by the Lead '
                'only if the original paths have not changed. Return a concise '
                'summary and test evidence.',
            ]
        else:
            lines = [
                f'You are the worker role "{role.name}".',
                'You only see the delegated task. Complete it using the tools '
                'available to your role and return a concise summary.',
            ]
        instructions = str(role.instructions or '').strip()
        if instructions:
            lines.append(instructions)
        extra = str(extra_instructions or '').strip()
        if extra:
            lines.append(extra)
        return '\n'.join(lines)

    def _worker_profile_config(self) -> Optional[Mapping[str, Any]]:
        if self.worker_profile_config is not None:
            return self.worker_profile_config
        if self.worker_profile is None:
            return self.profile_config
        return None

    # -- accounting and lifecycle ------------------------------------------

    def _ensure_open(self) -> None:
        with self._lock:
            if self._closed:
                raise TeamClosed('team is closed')

    def _append_result(self, result: WorkerResult) -> None:
        with self._lock:
            self._results.append(result)
            self._tokens_used += int((result.usage or {}).get('total_tokens') or 0)
            cost = (result.budget or {}).get('cost_usd')
            if cost is not None:
                try:
                    self._cost_used += float(cost)
                except (TypeError, ValueError):
                    pass

    def _record_usage(self, result: SessionResult) -> None:
        with self._lock:
            self._tokens_used += int((result.usage or {}).get('total_tokens') or 0)
            cost = (result.budget or {}).get('cost_usd')
            if cost is not None:
                try:
                    self._cost_used += float(cost)
                except (TypeError, ValueError):
                    pass

    def _worker_result(
        self,
        role: str,
        task: str,
        result: SessionResult,
        session_id: str,
        started: float,
    ) -> WorkerResult:
        status = 'budget' if result.stop_reason == 'budget' else 'ok'
        return WorkerResult(
            role=role,
            task=task,
            status=status,
            answer=result.answer,
            run_id=result.run_id,
            session_id=session_id,
            stop_reason=result.stop_reason,
            steps=result.steps,
            usage=dict(result.usage or {}),
            budget=dict(result.budget) if result.budget is not None else None,
            duration=time.monotonic() - started,
            verification=result.verification,
            envelope=result.envelope,
        )

    def _remaining_tokens(self) -> Optional[float]:
        if self.budget_tokens is None:
            return None
        with self._lock:
            return float(self.budget_tokens) - self._tokens_used

    def _remaining_usd(self) -> Optional[float]:
        if self.budget_usd is None:
            return None
        with self._lock:
            return float(self.budget_usd) - self._cost_used

    def _remaining_seconds(self) -> Optional[float]:
        if self.budget_seconds is None:
            return None
        return float(self.budget_seconds) - (time.monotonic() - self._started)

    def _budget_error(self) -> str:
        if self.budget_seconds is not None and self._remaining_seconds() <= 0:
            return 'Team time budget exhausted'
        if self.budget_tokens is not None:
            remaining = self._remaining_tokens()
            if remaining is not None and remaining <= 0:
                return 'Team token budget exhausted'
        if self.budget_usd is not None:
            remaining = self._remaining_usd()
            if remaining is not None and remaining <= 0:
                return 'Team USD budget exhausted'
        return ''


__all__ = ['Role', 'Team', 'TeamClosed', 'TeamError', 'WorkerResult']
