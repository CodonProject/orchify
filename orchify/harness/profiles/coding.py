'''The coding profile: workspace files, search tools and a shell command.'''

from __future__ import annotations

from typing import Dict, Optional, Tuple

from orchify.harness.artifacts import WorkspaceArtifactStore
from orchify.permissions import PRESETS, PermissionPolicy, preset_policy
from orchify.harness.profile import (
    ContextPolicy,
    ProfileBundle,
    ProfileError,
    RuntimeServices,
)
from orchify.harness.prompt import build_system_prompt
from orchify.harness.tools import build_tools
from orchify.harness.toolspec import ResourceBinding, ToolPack, ToolSpec
from orchify.harness.verifier import Verifier
from orchify.tool import Tool


_PERMISSION_TEXT: Dict[str, str] = {
    'read_only': (
        'read_file, glob and grep may read or search the workspace; '
        'write_file, edit_file, apply_patch and run_command are not permitted.'
    ),
    'workspace_write': (
        'Read/search and workspace writes are permitted; run_command '
        'is not permitted by this preset.'
    ),
    'full_access': (
        'Read/search, workspace writes and run_command are permitted; '
        'commands run with the local user account and can affect paths '
        'outside the workspace.'
    ),
    'custom': (
        'A custom permission policy decides every tool call in code; '
        'only operations allowed by that policy may run.'
    ),
}

#: Tool effects and resource bindings for the built-in coding tool pack.
_BUILTIN_SPECS: Dict[str, Tuple[Tuple[str, ...], Tuple[ResourceBinding, ...]]] = {
    'read_file': (('read',), (ResourceBinding('path', 'path', required=True),)),
    'write_file': (('write',), (ResourceBinding('path', 'path', required=True),)),
    'edit_file': (('write',), (ResourceBinding('path', 'path', required=True),)),
    'apply_patch': (('write',), ()),
    'glob': (('read',), ()),
    'grep': (('read',), (ResourceBinding('path', 'path', default='.'),)),
    'run_command': (('exec',), ()),
}


class CodingProfile:
    '''The original coding harness, expressed as a :class:`Profile`.'''

    name = 'coding'
    version = '1'

    def __init__(self, verifier: Optional[Verifier] = None) -> None:
        self.verifier = verifier

    def _permission_label(self, services: RuntimeServices) -> str:
        if services.permission_policy is not None:
            return 'custom'
        if services.permission is not None:
            return services.permission.strip().lower()
        workspace = services.workspace
        label = getattr(workspace, 'permission', None)
        if label in PRESETS:
            return str(label)
        if getattr(workspace, 'permission_policy', None) is not None:
            return 'custom'
        return 'workspace_write'

    def _permission_pin(
        self,
        services: RuntimeServices,
        label: str,
        tool_names: Tuple[str, ...],
    ) -> str:
        tools = ', '.join(tool_names) if tool_names else '(none)'
        state = services.workspace.state_dir or services.state_dir
        lines = [
            'Harness permission policy (enforced in code; does not expire):',
            f'- Mode: {label}',
            f'- Allowed tools: {tools}',
            f'- {_PERMISSION_TEXT.get(label, _PERMISSION_TEXT["custom"])}',
            f'- Workspace root: {services.workspace.root}',
            f'- Protected paths: .git and {state} are inaccessible to file tools.',
        ]
        return '\n'.join(lines)

    def _tools(self, services: RuntimeServices) -> Tuple[Dict[str, Tool], Dict[str, ToolSpec]]:
        tools = build_tools(
            services.workspace,
            command_timeout=services.command_timeout,
            command_output_chars=services.command_output_chars,
            extra_command_env=services.extra_command_env,
        )
        specs: Dict[str, ToolSpec] = {}
        for name, tool in tools.items():
            effects, resources = _BUILTIN_SPECS[name]
            specs[name] = ToolSpec(tool, effects=effects, resources=resources)
        for name, tool in services.extra_tools.items():
            if name in tools:
                raise ProfileError(f'duplicate tool name: {name}')
            tools[name] = tool
            specs[name] = ToolSpec(
                tool,
                approval='required' if getattr(tool, 'needs_approval', False) else 'policy',
            )
        return tools, specs

    def bundle(self, services: RuntimeServices) -> ProfileBundle:
        '''Build coding tools, prompt, policy, artifact store and context policy.'''
        label = self._permission_label(services)
        all_tools, all_specs = self._tools(services)
        if services.permission_policy is not None:
            policy = services.permission_policy.with_tool_specs(all_specs)
        elif (
            services.permission is None
            and label == 'custom'
            and getattr(services.workspace, 'permission_policy', None) is not None
        ):
            policy = services.workspace.permission_policy.with_tool_specs(all_specs)
        else:
            try:
                policy = preset_policy(
                    label,
                    services.workspace,
                    allow_tools=services.allow_tools,
                    tool_specs=all_specs,
                )
            except ValueError as exc:
                raise ProfileError(str(exc)) from exc

        visible = [name for name in all_tools if policy.may_use(name)]
        tool_pack = ToolPack(all_tools, all_specs).subset(visible)
        tool_names = tuple(tool_pack.names)
        prompt = build_system_prompt(
            services.workspace,
            permission=label,
            tool_names=tool_names,
            max_steps=services.max_steps,
        )
        extra_instructions = str(services.instructions or '').strip()
        if extra_instructions:
            prompt = (
                prompt.rstrip()
                + '\n\nAdditional instructions:\n'
                + extra_instructions
            )
        context = ContextPolicy(
            max_prompt_tokens=services.max_prompt_tokens,
            reserve_tokens=services.reserve_tokens,
            keep_recent=services.keep_recent,
            stages=tuple(services.compaction_stages or ('elide_tools', 'drop_turns')),
        )
        return ProfileBundle(
            tools=tool_pack,
            prompt=prompt,
            permissions=policy,
            permission_pin=self._permission_pin(services, label, tool_names),
            permission=label,
            context=context,
            artifacts=WorkspaceArtifactStore(services.workspace),
            verifier=self.verifier,
            default_pressure={
                'verification': 'strong',
                'reversibility': 'free',
                'horizon': 'long',
                'environment': 'observable',
                'autonomy': 'low',
            },
            metadata={'profile': self.name, 'version': self.version},
        )


__all__ = ['CodingProfile']
