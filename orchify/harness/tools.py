'''Compatibility wrapper for the harness tool pack.

The workspace file tools (``read_file``, ``write_file``, ``edit_file``,
``apply_patch``, ``glob`` and ``grep``) now live in the official plugin
:mod:`orchify.plugins.files`; the synchronous ``run_command`` tool comes from
the official :mod:`orchify.plugins.commands` plugin builder. This module keeps
the historical :func:`build_tools` API for harness profiles.
'''

from __future__ import annotations

from typing import Dict, Optional

from orchify.command import (
    DEFAULT_COMMAND_OUTPUT,
    DEFAULT_COMMAND_TIMEOUT,
    CommandExecutor,
)
from orchify.plugins.files import (
    APPLY_PATCH_SCHEMA,
    DEFAULT_GLOB_RESULTS,
    DEFAULT_READ_CHARS,
    DEFAULT_READ_LINES,
    DEFAULT_SEARCH_RESULTS,
    EDIT_FILE_SCHEMA,
    GLOB_SCHEMA,
    GREP_SCHEMA,
    READ_FILE_SCHEMA,
    WRITE_FILE_SCHEMA,
    build_file_tools,
)
from orchify.plugins.commands import RUN_COMMAND_SCHEMA, build_command_tools
from orchify.tool_catalog import HARNESS_TOOL_NAMES
from orchify.workspace import Workspace


BUILTIN_TOOL_NAMES = HARNESS_TOOL_NAMES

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
    builder and ``run_command`` from :mod:`orchify.plugins.commands`; the
    harness default exposes only the synchronous command tool.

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
    executor = CommandExecutor(
        workspace,
        timeout=command_timeout,
        max_output_chars=command_output_chars,
        extra_env=extra_command_env,
    )
    tools.update(build_command_tools(executor, tools=('run_command',)))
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
