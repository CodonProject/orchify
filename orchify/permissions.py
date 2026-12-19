'''Permission presets and path-aware rules for file/workspace tools.

The policy is a path-aware allow/ask/deny layer that returns the same
:class:`orchify.policy.Decision` objects as the core ``ToolPolicy``, so
approvals and events keep working unchanged. It can live on a
:class:`orchify.workspace.Workspace` as an optional permission policy, or be
used by the harness directly.

Paths in a rule are workspace-relative globs. They are checked after the path
argument has been resolved through :class:`orchify.workspace.Workspace`, so
``..`` and symlink escapes cannot match a scoped rule. Rules apply to file
tools that have a ``path`` argument (and to ``grep``'s directory argument).
Tools such as ``glob`` and ``run_command`` are governed at the tool level.
'''

from __future__ import annotations

import fnmatch
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from orchify.policy import ACTIONS, ALLOW, ASK, DENY, Decision
from orchify.workspace import Workspace, WorkspaceError, match_glob, valid_relative_pattern


READ_TOOLS = ('read_file', 'glob', 'grep')
WRITE_TOOLS = ('write_file', 'edit_file', 'apply_patch')
EXEC_TOOLS = ('run_command',)
BUILTIN_TOOLS = READ_TOOLS + WRITE_TOOLS + EXEC_TOOLS

#: Tool argument that names the filesystem resource a path-scoped rule applies to.
PATH_ARGUMENTS = {
    'read_file': 'path',
    'write_file': 'path',
    'edit_file': 'path',
    'grep': 'path',
}

PRESETS = ('read_only', 'workspace_write', 'full_access')


class _PathBinding:
    '''Minimal path binding used when no ToolSpec metadata is supplied.'''

    kind = 'path'
    __slots__ = ('argument', 'default')

    def __init__(self, argument: str, default: Optional[str] = None) -> None:
        self.argument = argument
        self.default = default


def _as_tuple(value: Union[str, Sequence[str], None]) -> Tuple[str, ...]:
    '''Normalise a rule's tool list to a tuple of globs.'''
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value)


class PermissionRule:
    '''One path-aware rule for a permission policy.

    Attributes:
        tools (tuple): Tool-name globs; empty matches every tool.
        action (str): ``'allow'``, ``'ask'`` or ``'deny'``.
        paths (Optional[tuple]): Workspace-relative globs restricting the rule to
            certain resources. ``None`` means no path restriction.
        reason (str): Reason recorded on the resulting decision.
    '''

    def __init__(
        self,
        tools: Union[str, Sequence[str], None] = None,
        action: str = ASK,
        *,
        paths: Optional[Union[str, Sequence[str]]] = None,
        reason: str = '',
    ) -> None:
        normalised = str(action or '').strip().lower()
        if normalised not in ACTIONS:
            raise ValueError(
                f'Invalid permission action {action!r}; expected one of {ACTIONS}.'
            )
        self.tools = _as_tuple(tools)
        self.action = normalised
        self.paths: Optional[Tuple[str, ...]] = None
        if paths is not None:
            values = [paths] if isinstance(paths, str) else list(paths)
            self.paths = tuple(valid_relative_pattern(str(value)) for value in values)
            if not self.paths:
                raise ValueError('paths must not be empty')
        self.reason = str(reason or '')

    def matches_tool(self, tool_name: str) -> bool:
        '''Whether a tool name matches this rule, ignoring path arguments.'''
        if not self.tools:
            return True
        name = str(tool_name or '')
        return any(fnmatch.fnmatchcase(name, pattern) for pattern in self.tools)

    def matches(self, tool_name: str, args: Any, workspace: Workspace) -> bool:
        '''Whether this rule applies to one call.

        Path resolution is performed by the caller; ``args`` is a dict of parsed
        tool arguments. A rule with ``paths`` only matches a tool whose resource
        path argument resolves inside one of its globs.
        '''
        if not self.matches_tool(tool_name):
            return False
        if self.paths is None:
            return True
        argument = PATH_ARGUMENTS.get(tool_name)
        if argument is None:
            return False
        value = args.get(argument) if isinstance(args, dict) else None
        if value is None:
            if tool_name != 'grep':
                return False
            value = '.'
        try:
            target = workspace.resolve(str(value))
        except WorkspaceError:
            return False
        relative = workspace.display(target) or '.'
        return any(match_glob(relative, pattern) for pattern in self.paths)

    def __repr__(self) -> str:
        return (
            f'PermissionRule({self.tools!r}, {self.action!r}, '
            f'paths={self.paths!r})'
        )

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'tools': list(self.tools),
            'action': self.action,
            'paths': list(self.paths) if self.paths is not None else None,
            'reason': self.reason,
        }


class PermissionPolicy:
    '''Path-aware policy with allow/ask/deny decisions.

    The default applies only when no rule matches. If several rules match, the
    strictest action wins (``deny`` > ``ask`` > ``allow``): adding a permission
    rule can never relax a deny produced by another matching rule.
    '''

    def __init__(
        self,
        workspace: Workspace,
        rules: Optional[Iterable[Union[PermissionRule, dict, tuple]]] = None,
        *,
        default: str = DENY,
        deny_reason: str = '',
        tool_specs: Optional[Mapping[str, Any]] = None,
    ) -> None:
        normalised = str(default or '').strip().lower()
        if normalised not in ACTIONS:
            raise ValueError(
                f'Invalid permission default {default!r}; expected one of {ACTIONS}.'
            )
        self.workspace = workspace
        self.default = normalised
        self.deny_reason = str(deny_reason or 'tool is not permitted by the policy')
        self.rules: List[PermissionRule] = [self._coerce(rule) for rule in (rules or ())]
        self.tool_specs: Dict[str, Any] = dict(tool_specs or {})

    def _path_bindings(self, tool_name: str) -> Tuple[Any, ...]:
        '''Return path resource bindings for one tool.'''
        spec = self.tool_specs.get(tool_name)
        if spec is not None:
            return tuple(
                binding for binding in getattr(spec, 'resources', ())
                if getattr(binding, 'kind', None) == 'path'
            )
        # Backwards-compatible fallback for callers that construct a policy
        # without tool metadata (and for the original built-in tools).
        argument = PATH_ARGUMENTS.get(tool_name)
        if argument is None:
            return ()
        default = '.' if tool_name == 'grep' else None
        return (_PathBinding(argument, default),)

    def with_tool_specs(
        self,
        tool_specs: Optional[Mapping[str, Any]],
    ) -> 'PermissionPolicy':
        '''Return a copy of this policy bound to tool metadata.'''
        return PermissionPolicy(
            self.workspace,
            list(self.rules),
            default=self.default,
            deny_reason=self.deny_reason,
            tool_specs=tool_specs,
        )

    @staticmethod
    def _coerce(rule: Union[PermissionRule, dict, tuple, list]) -> PermissionRule:
        if isinstance(rule, PermissionRule):
            return rule
        if isinstance(rule, dict):
            data = dict(rule)
            tools = data.pop('tools', data.pop('tool', None))
            action = data.pop('action', ASK)
            return PermissionRule(tools, action, **data)
        if isinstance(rule, (tuple, list)) and len(rule) >= 2:
            tools, action = rule[0], rule[1]
            rest = dict(rule[2]) if len(rule) > 2 and isinstance(rule[2], dict) else {}
            return PermissionRule(tools, action, **rest)
        raise ValueError(f'Cannot build a PermissionRule from {rule!r}.')

    def decide(self, tool_name: str, args: Any = None) -> Decision:
        '''Return the decision for a tool call.

        The path argument, when present, is canonicalised through the workspace
        before path-scoped rules are evaluated. An escaping or protected path is
        denied immediately, regardless of other allow rules.
        '''
        name = str(tool_name or '')
        payload = args if isinstance(args, dict) else {}
        paths: List[str] = []
        for binding in self._path_bindings(name):
            value = payload.get(binding.argument)
            default = binding.default
            if value is None:
                value = default
            if value is None:
                continue
            try:
                target = self.workspace.resolve(str(value))
            except WorkspaceError as exc:
                return Decision(DENY, str(exc), None, name)
            paths.append(self.workspace.display(target) or '.')
        matched: List[PermissionRule] = []
        for rule in self.rules:
            if not rule.matches_tool(name):
                continue
            if rule.paths is None:
                matched.append(rule)
                continue
            if paths and any(
                match_glob(relative, pattern)
                for relative in paths
                for pattern in rule.paths
            ):
                matched.append(rule)
        if not matched:
            return Decision(
                self.default,
                self.deny_reason if self.default == DENY else '',
                None,
                name,
            )
        order = {DENY: 0, ASK: 1, ALLOW: 2}
        chosen = min(matched, key=lambda rule: order[rule.action])
        reason = chosen.reason or f'{name} is {chosen.action} by permission policy'
        return Decision(chosen.action, reason, chosen, name)

    def may_use(self, tool_name: str) -> bool:
        '''Whether a tool is worth exposing to the model under this policy.

        This is a static filter: it ignores path arguments and only tells the
        session whether some rule or the default could allow the tool. The
        per-call :meth:`decide` check remains authoritative.
        '''
        if self.default != DENY:
            return True
        return any(
            rule.action != DENY and rule.matches_tool(tool_name)
            for rule in self.rules
        )

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly permission snapshot.'''
        return {
            'default': self.default,
            'deny_reason': self.deny_reason,
            'rules': [rule.as_dict() for rule in self.rules],
        }

    def __repr__(self) -> str:
        return (
            f'PermissionPolicy(default={self.default!r}, '
            f'rules={self.rules!r})'
        )


def preset_policy(
    permission: str,
    workspace: Workspace,
    *,
    allow_tools: Iterable[str] = (),
    tool_specs: Optional[Mapping[str, Any]] = None,
) -> PermissionPolicy:
    '''Build one of the three named presets.

    Built-in tools not granted by the preset cannot be added with
    ``allow_tools``; use ``full_access`` or a custom :class:`PermissionPolicy`
    for ``run_command`` and other higher-risk tools. Extra tools attached by the
    application are denied unless named in ``allow_tools`` (``full_access``
    allows every attached tool).
    '''
    name = str(permission or '').strip().lower()
    if name not in PRESETS:
        raise ValueError(
            f'Unknown permission preset {permission!r}; expected one of {PRESETS}.'
        )
    allowed_builtin = set(READ_TOOLS)
    if name == 'workspace_write':
        allowed_builtin.update(WRITE_TOOLS)
    elif name == 'full_access':
        allowed_builtin.update(WRITE_TOOLS)
        allowed_builtin.update(EXEC_TOOLS)
    extras: List[str] = []
    for tool_name in allow_tools or ():
        tool_name = str(tool_name)
        if tool_name in BUILTIN_TOOLS:
            if tool_name not in allowed_builtin:
                raise ValueError(
                    f'allow_tools cannot grant built-in tool {tool_name!r} under '
                    f'the {name} preset; use full_access or a custom policy'
                )
            continue
        if tool_name not in extras:
            extras.append(tool_name)
    if name == 'full_access':
        return PermissionPolicy(
            workspace, [],
            default=ALLOW,
            deny_reason='tool is not permitted by the policy',
            tool_specs=tool_specs,
        )
    rules: List[PermissionRule] = [
        PermissionRule(READ_TOOLS, ALLOW, reason=f'{name} preset allows read tools')
    ]
    if name == 'workspace_write':
        rules.append(PermissionRule(WRITE_TOOLS, ALLOW, reason='workspace_write preset allows workspace edits'))
    if extras:
        rules.append(PermissionRule(tuple(extras), ALLOW, reason='explicitly allowed extra tool'))
    return PermissionPolicy(
        workspace, rules,
        default=DENY,
        deny_reason=f'tool is not permitted by the {name} preset',
        tool_specs=tool_specs,
    )


__all__ = [
    'BUILTIN_TOOLS',
    'EXEC_TOOLS',
    'PATH_ARGUMENTS',
    'PRESETS',
    'PermissionPolicy',
    'PermissionRule',
    'READ_TOOLS',
    'WRITE_TOOLS',
    'preset_policy',
]
