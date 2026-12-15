'''Profile contracts that separate generic harness mechanics from a domain.'''

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Tuple, Union

from orchify.harness.artifacts import ArtifactStore
from orchify.harness.eval import EvalRecord
from orchify.harness.permissions import PermissionPolicy
from orchify.harness.toolspec import ToolPack
from orchify.harness.verifier import Verifier
from orchify.harness.workspace import Workspace
from orchify.tool import Tool


class ProfileError(RuntimeError):
    '''Raised when a profile cannot be resolved or its configuration is invalid.'''


@dataclass(frozen=True)
class ContextPolicy:
    '''Compaction and pinning choices returned by a profile.'''

    max_prompt_tokens: Optional[int] = None
    reserve_tokens: int = 1024
    keep_recent: int = 2
    stages: Tuple[str, ...] = ('elide_tools', 'drop_turns')
    pins: Mapping[str, str] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'max_prompt_tokens': self.max_prompt_tokens,
            'reserve_tokens': self.reserve_tokens,
            'keep_recent': self.keep_recent,
            'stages': list(self.stages),
            'pins': sorted(self.pins),
        }


@dataclass
class RuntimeServices:
    '''Host services and already-validated session configuration.'''

    workspace: Workspace
    state_dir: Path
    session_id: str
    model: str
    max_steps: int
    permission: Optional[str]
    permission_policy: Optional[PermissionPolicy]
    allow_tools: Tuple[str, ...]
    extra_tools: Mapping[str, Tool]
    instructions: str
    prompt_cache: bool
    prompt_cache_key: str
    max_prompt_tokens: Optional[int]
    reserve_tokens: int
    keep_recent: int
    compaction_stages: Tuple[str, ...]
    compaction_summarizer: Optional[Any]
    command_timeout: float
    command_output_chars: int
    extra_command_env: Mapping[str, str]
    profile_config: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class ProfileBundle:
    '''Everything a profile contributes to one session.'''

    tools: ToolPack
    prompt: str
    permissions: PermissionPolicy
    permission_pin: str
    permission: str
    context: ContextPolicy
    artifacts: ArtifactStore
    verifier: Optional[Verifier] = None
    default_pressure: Mapping[str, str] = field(default_factory=dict)
    workers: Tuple[Any, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


class Profile(Protocol):
    '''A composable domain profile for the harness runtime.'''

    name: str
    version: str

    def bundle(self, services: RuntimeServices) -> ProfileBundle:
        '''Build the tools, prompt, policy and contracts for one session.'''


def resolve_profile(
    profile: Union[str, Profile, None] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> Profile:
    '''Resolve a built-in profile name or return an explicit profile object.'''
    cfg = dict(config or {})
    if profile is None:
        profile = 'coding'
    if isinstance(profile, str):
        name = profile.strip().lower()
        if name == 'coding':
            if cfg:
                raise ProfileError('the coding profile takes no profile_config')
            from orchify.harness.profiles.coding import CodingProfile
            return CodingProfile()
        if name == 'research':
            from orchify.harness.profiles.research import ResearchProfile
            try:
                return ResearchProfile(**cfg)
            except TypeError as exc:
                raise ProfileError(f'invalid research profile config: {exc}') from exc
        raise ProfileError(
            f'unknown harness profile {profile!r}; expected "coding" or "research"'
        )
    if cfg:
        raise ProfileError('profile_config is only valid with a built-in profile name')
    if callable(getattr(profile, 'bundle', None)):
        return profile  # type: ignore[return-value]
    raise ProfileError('profile must be "coding", "research" or an object with bundle()')
