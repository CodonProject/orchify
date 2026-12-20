'''Internal helpers for wiring workspace permissions into standalone agents.'''

from __future__ import annotations

from typing import Any, Iterable, Optional

from orchify.policy import ALLOW, ASK, DENY, Decision, policy_from_env

_STRICTNESS = {DENY: 0, ASK: 1, ALLOW: 2}


def _strictest(first: Decision, second: Decision) -> Decision:
    '''Return the stricter of two decisions; ties keep the inner policy result.'''
    if _STRICTNESS.get(second.action, 1) < _STRICTNESS.get(first.action, 1):
        return second
    return first


class ScopedPermissionPolicy:
    '''Apply a workspace permission policy only to one plugin's tools.

    The wrapper can sit in front of an existing Agent tool policy. Decisions for
    tools outside ``tool_names`` are delegated unchanged; decisions for the
    plugin's own tools combine both policies using deny > ask > allow.
    '''

    def __init__(
        self,
        workspace: Any,
        tool_names: Iterable[str],
        inner: Optional[Any] = None,
    ) -> None:
        self.workspace = workspace
        self.tool_names = frozenset(str(name) for name in tool_names)
        self.inner = inner

    def _inner(self, tool_name: str, args: Any) -> Decision:
        if self.inner is None:
            return Decision(ALLOW, '', None, tool_name)
        return self.inner.decide(tool_name, args)

    def decide(self, tool_name: str, args: Any = None) -> Decision:
        payload = args if isinstance(args, dict) else {}
        base = self._inner(tool_name, payload)
        if tool_name not in self.tool_names:
            return base
        workspace_decision = self.workspace.decide(tool_name, payload)
        return _strictest(base, workspace_decision)

    def may_use(self, tool_name: str) -> bool:
        if self.inner is not None and hasattr(self.inner, 'may_use'):
            if not self.inner.may_use(tool_name):
                return False
        if tool_name in self.tool_names:
            return bool(self.workspace.may_use(tool_name))
        return True


def install_workspace_permission_policy(
    agent: Any,
    workspace: Any,
    tool_names: Iterable[str],
) -> None:
    '''Attach a scoped workspace policy to an Agent without covering other tools.'''
    names = frozenset(str(name) for name in tool_names)
    policy = getattr(agent, 'tool_policy', None)
    if policy is None:
        policy = policy_from_env()
    seen = policy
    while isinstance(seen, ScopedPermissionPolicy):
        if seen.workspace is workspace and seen.tool_names == names:
            return
        seen = seen.inner
    agent.tool_policy = ScopedPermissionPolicy(workspace, names, policy)


__all__ = ['ScopedPermissionPolicy', 'install_workspace_permission_policy']
