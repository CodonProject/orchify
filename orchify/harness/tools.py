'''Compatibility wrapper for the harness tool pack.

The workspace file tools (``read_file``, ``write_file``, ``edit_file``,
``apply_patch``, ``glob`` and ``grep``) now live in the official plugin
:mod:`orchify.plugins.files`. This module keeps the historical
:func:`build_tools` API for harness profiles and adds the harness-owned
``run_command`` shell tool.
'''

from __future__ import annotations

from typing import Dict, Optional

from orchify.harness.shell import DEFAULT_COMMAND_OUTPUT, DEFAULT_COMMAND_TIMEOUT, run_command
from orchify.plugins.files import (
    APPLY_PATCH_SCHEMA,
    DEFAULT_GLOB_RESULTS,
    DEFAULT_READ_CHARS,
    DEFAULT_READ_LINES,
    DEFAULT_SEARCH_RESULTS,
    EDIT_FILE_SCHEMA,
    FILE_TOOL_NAMES,
    GLOB_SCHEMA,
    GREP_SCHEMA,
    READ_FILE_SCHEMA,
    WRITE_FILE_SCHEMA,
    build_file_tools,
)
from orchify.tool import Tool
from orchify.workspace import Workspace


BUILTIN_TOOL_NAMES = FILE_TOOL_NAMES + ('run_command',)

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


def build_tools(
    workspace: Workspace,
    *,
    command_timeout: float = DEFAULT_COMMAND_TIMEOUT,
    command_output_chars: int = DEFAULT_COMMAND_OUTPUT,
    extra_command_env: Optional[Dict[str, str]] = None,
    read_chars: int = DEFAULT_READ_CHARS,
    glob_limit: int = DEFAULT_GLOB_RESULTS,
    grep_limit: int = DEFAULT_SEARCH_RESULTS,
) -> Dict[str, Tool]:
    '''Create the harness tool pack bound to one workspace.

    File tools come from the official :mod:`orchify.plugins.files` plugin
    builder; ``run_command`` remains harness-owned because it uses the harness
    shell adapter.

    Args:
        workspace (Workspace): Shared workspace and lock.
        command_timeout (float): Seconds before a shell command is killed.
        command_output_chars (int): Character budget for command output.
        extra_command_env (Optional[Dict[str, str]]): Extra environment entries
            for commands; host secrets are still excluded by default.
        read_chars (int): Character cap for one ``read_file`` response.
        glob_limit (int): Maximum paths returned by ``glob``.
        grep_limit (int): Maximum matches returned by ``grep``.
    '''
    tools = build_file_tools(
        workspace,
        read_chars=read_chars,
        glob_limit=glob_limit,
        grep_limit=grep_limit,
    )

    def run_command_tool(command: str) -> str:
        '''Run a shell command in the workspace root.'''
        return run_command(
            workspace,
            command,
            timeout=command_timeout,
            max_output_chars=command_output_chars,
            extra_env=extra_command_env,
        )

    tools['run_command'] = Tool(
        run_command_tool, name='run_command',
        description=(
            'Run a shell command in the workspace root (cmd.exe on Windows, '
            '/bin/sh elsewhere). The command runs with the local user account '
            'and is NOT sandboxed; use only when command execution is granted. '
            'Returns exit code, stdout and stderr.'
        ),
        parameters_schema=RUN_COMMAND_SCHEMA, cache=False,
    )
    return tools


__all__ = [
    'BUILTIN_TOOL_NAMES',
    'build_tools',
    'RUN_COMMAND_SCHEMA',
    'READ_FILE_SCHEMA',
    'WRITE_FILE_SCHEMA',
    'EDIT_FILE_SCHEMA',
    'APPLY_PATCH_SCHEMA',
    'GLOB_SCHEMA',
    'GREP_SCHEMA',
    'DEFAULT_READ_LINES',
    'DEFAULT_READ_CHARS',
    'DEFAULT_SEARCH_RESULTS',
    'DEFAULT_GLOB_RESULTS',
]
