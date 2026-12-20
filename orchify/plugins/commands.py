'''Command tools, shipped as an opt-in Orchify plugin.

The plugin exposes synchronous and background shell tools bound to a
:class:`orchify.workspace.Workspace`. Commands use the local user account and
are not sandboxed; workspace permissions (``full_access`` for command tools)
and any Agent/harness approval layer still apply. Attaching the plugin to an
Agent installs its scoped workspace policy so ``ask`` decisions trigger the
normal approval flow.

Usage::

    from orchify import Agent, Workspace, orchify_plugins
    from orchify.plugins import CommandToolsPlugin

    plugin = CommandToolsPlugin(Workspace('.', permission='full_access'))
    orchify_plugins.register(plugin)
    agent = Agent(name='coder', llm=llm, plugins=[plugin.id])
'''

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Optional

from orchify.command import (
    DEFAULT_COMMAND_OUTPUT,
    DEFAULT_COMMAND_TIMEOUT,
    CommandExecutor,
)
from orchify.plugin import Plugin
from orchify.plugins._policy import install_workspace_permission_policy
from orchify.tool import Tool
from orchify.tool_catalog import COMMAND_TOOL_NAMES
from orchify.workspace import Workspace


RUN_COMMAND_SCHEMA = {
    'type': 'object',
    'properties': {
        'command': {
            'type': 'string',
            'description': 'Shell command line to run in the workspace root.',
        },
    },
    'required': ['command'],
}

START_COMMAND_SCHEMA = {
    'type': 'object',
    'properties': {
        'command': {
            'type': 'string',
            'description': 'Shell command line to start in the background.',
        },
    },
    'required': ['command'],
}

WAIT_COMMAND_SCHEMA = {
    'type': 'object',
    'properties': {
        'process_id': {
            'type': 'string',
            'description': 'Background command id returned by start_command.',
        },
        'timeout': {
            'type': 'number',
            'description': 'Seconds to wait (default 60, max 600).',
        },
    },
    'required': ['process_id'],
}

COMMAND_STATUS_SCHEMA = {
    'type': 'object',
    'properties': {
        'process_id': {
            'type': 'string',
            'description': 'Background command id; omit to list all commands.',
        },
    },
}

STOP_COMMAND_SCHEMA = {
    'type': 'object',
    'properties': {
        'process_id': {
            'type': 'string',
            'description': 'Background command id to stop.',
        },
    },
    'required': ['process_id'],
}


def build_command_tools(
    executor: CommandExecutor,
    *,
    tools: Optional[Iterable[str]] = None,
    cancel=None,
) -> Dict[str, Tool]:
    '''Create command tools bound to ``executor``.

    Args:
        executor: Shared command executor and background job registry.
        tools: Optional subset of :data:`COMMAND_TOOL_NAMES`.
        cancel: Optional ``threading.Event`` checked while ``wait_command``
            waits, so a stopped run or unloaded plugin can return promptly.
    '''

    def run_command_tool(command: str) -> str:
        '''Run a shell command in the workspace root.'''
        return executor.run(command)

    def start_command_tool(command: str) -> str:
        '''Start a shell command in the background.'''
        text = str(command or '').strip()
        if not text:
            return 'command must not be empty'
        job = executor.start(text)
        return json.dumps(
            {'id': job.id, 'pid': job.process.pid, 'state': 'running'},
            ensure_ascii=False,
        )

    def wait_command_tool(process_id: str, timeout: float = 60) -> str:
        '''Wait for a background command to finish.'''
        key = str(process_id or '').strip()
        try:
            limit = float(timeout)
        except (TypeError, ValueError):
            return 'timeout must be a number'
        limit = max(0.05, min(limit, 600.0))
        try:
            status = executor.wait(key, limit, cancel=cancel)
        except KeyError:
            return (
                'No background command '
                + key
                + '. Use command_status to list process ids.'
            )
        return json.dumps(status, ensure_ascii=False)

    def command_status_tool(process_id: str = '') -> str:
        '''Check one background command or list all commands.'''
        key = str(process_id or '').strip()
        if key:
            try:
                status = executor.status(key)
            except KeyError:
                return 'No background command ' + key + '.'
            return json.dumps(status, ensure_ascii=False)
        return json.dumps(executor.status(''), ensure_ascii=False)

    def stop_command_tool(process_id: str) -> str:
        '''Stop a background command and its child processes.'''
        key = str(process_id or '').strip()
        try:
            status = executor.stop(key)
        except KeyError:
            return 'No background command ' + key + '.'
        return json.dumps(status, ensure_ascii=False)

    built = {
        'run_command': Tool(
            run_command_tool,
            name='run_command',
            description=(
                'Run a shell command in the workspace root (cmd.exe on Windows, '
                '/bin/sh elsewhere). The command runs with the local user account '
                'and is NOT sandboxed; use only when command execution is granted. '
                'Returns exit code, stdout and stderr.'
            ),
            parameters_schema=RUN_COMMAND_SCHEMA,
            cache=False,
        ),
        'start_command': Tool(
            start_command_tool,
            name='start_command',
            description=(
                'Start a shell command in the background in the workspace root. '
                'Returns a process id; use wait_command to wait for it, '
                'command_status to inspect it, or stop_command to cancel it. The '
                'command runs with the local user account and is not sandboxed.'
            ),
            parameters_schema=START_COMMAND_SCHEMA,
            cache=False,
        ),
        'wait_command': Tool(
            wait_command_tool,
            name='wait_command',
            description=(
                'Wait up to timeout seconds (max 600) for a background command to '
                'finish. Returns state, exit_code and stdout/stderr tails; if '
                'still running, call again.'
            ),
            parameters_schema=WAIT_COMMAND_SCHEMA,
            cache=False,
        ),
        'command_status': Tool(
            command_status_tool,
            name='command_status',
            description=(
                'Check a background command without waiting. With an empty '
                'process_id, list all background commands for this run.'
            ),
            parameters_schema=COMMAND_STATUS_SCHEMA,
            cache=False,
        ),
        'stop_command': Tool(
            stop_command_tool,
            name='stop_command',
            description='Stop a background command and its child processes.',
            parameters_schema=STOP_COMMAND_SCHEMA,
            cache=False,
        ),
    }
    requested = tuple(tools) if tools is not None else COMMAND_TOOL_NAMES
    unknown = [item for item in requested if item not in built]
    if unknown:
        raise ValueError(
            'unknown command tool(s): ' + ', '.join(str(item) for item in unknown)
        )
    return {name: built[name] for name in requested}


class CommandToolsPlugin(Plugin):
    '''Official plugin exposing command tools on an Agent.

    Args:
        workspace: A :class:`Workspace`, or a directory path used to create
            one. With a path, the remaining keyword options are forwarded to
            the :class:`Workspace` constructor (for example ``permission``).
        tools: Optional subset of :data:`COMMAND_TOOL_NAMES`.
        name: Optional plugin id; defaults to ``'command_tools'``.
        timeout: Default synchronous command timeout in seconds.
        max_output_chars: Character cap for synchronous command output.
        extra_env: Extra environment entries merged into the safe env.
    '''

    name = 'command_tools'
    version = '0.1.0'
    description = 'Run synchronous and background shell commands inside a Workspace.'
    default_tools = COMMAND_TOOL_NAMES

    def __init__(
        self,
        workspace: Any = '.',
        *,
        tools: Optional[Iterable[str]] = None,
        name: Optional[str] = None,
        timeout: float = DEFAULT_COMMAND_TIMEOUT,
        max_output_chars: int = DEFAULT_COMMAND_OUTPUT,
        extra_env: Optional[dict] = None,
        **workspace_options: Any,
    ) -> None:
        super().__init__()
        if name:
            self.name = str(name)
        if isinstance(workspace, Workspace):
            if workspace_options:
                raise TypeError(
                    'workspace options are only valid when workspace is a path'
                )
            self.workspace = workspace
        else:
            self.workspace = Workspace(workspace, **workspace_options)
        self.executor = CommandExecutor(
            self.workspace,
            timeout=timeout,
            max_output_chars=max_output_chars,
            extra_env=extra_env,
        )
        requested = tuple(tools) if tools is not None else COMMAND_TOOL_NAMES
        unknown = [item for item in requested if item not in COMMAND_TOOL_NAMES]
        if unknown:
            raise ValueError(
                'unknown command tool(s): ' + ', '.join(str(item) for item in unknown)
            )
        self._tool_names = frozenset(requested)
        built = build_command_tools(self.executor, tools=requested)
        for tool_name in requested:
            self.add_tool(built[tool_name])

    def bind(self, agent):
        '''Bind the plugin and install its workspace permission policy.'''
        agent = super().bind(agent)
        install_workspace_permission_policy(agent, self.workspace, self._tool_names)
        return agent

    def on_unload(self) -> None:
        '''Stop any background commands owned by this plugin.'''
        self.executor.stop_all()


__all__ = [
    'CommandToolsPlugin',
    'COMMAND_TOOL_NAMES',
    'build_command_tools',
    'RUN_COMMAND_SCHEMA',
    'START_COMMAND_SCHEMA',
    'WAIT_COMMAND_SCHEMA',
    'COMMAND_STATUS_SCHEMA',
    'STOP_COMMAND_SCHEMA',
]
