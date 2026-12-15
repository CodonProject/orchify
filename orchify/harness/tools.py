'''The six built-in coding tools exposed by the harness.

Every tool is a thin wrapper over :class:`orchify.harness.workspace.Workspace`
or :func:`orchify.harness.shell.run_command`. The tools enforce workspace
containment again at execution time; permission policy is an additional layer,
not the only gate.
'''

from __future__ import annotations

from typing import Any, Dict, List, Optional

from orchify.harness.shell import DEFAULT_COMMAND_OUTPUT, DEFAULT_COMMAND_TIMEOUT, run_command
from orchify.harness.workspace import Workspace, WorkspaceError
from orchify.tool import Tool


BUILTIN_TOOL_NAMES = ('read_file', 'write_file', 'edit_file', 'glob', 'grep', 'run_command')

DEFAULT_READ_LINES = 2000
DEFAULT_READ_CHARS = 80000
DEFAULT_SEARCH_RESULTS = 100
DEFAULT_GLOB_RESULTS = 200

READ_FILE_SCHEMA = {
    'type': 'object',
    'properties': {
        'path': {
            'type': 'string',
            'description': 'Workspace-relative path to the file.',
        },
        'offset': {
            'type': 'integer',
            'description': '1-based line number to start reading from (default 1).',
        },
        'limit': {
            'type': 'integer',
            'description': 'Maximum number of lines to return (default 2000).',
        },
    },
    'required': ['path'],
}

WRITE_FILE_SCHEMA = {
    'type': 'object',
    'properties': {
        'path': {
            'type': 'string',
            'description': 'Workspace-relative path to write.',
        },
        'content': {
            'type': 'string',
            'description': 'Complete UTF-8 file content.',
        },
    },
    'required': ['path', 'content'],
}

EDIT_FILE_SCHEMA = {
    'type': 'object',
    'properties': {
        'path': {
            'type': 'string',
            'description': 'Workspace-relative path to edit.',
        },
        'old': {
            'type': 'string',
            'description': 'Exact text to find; must be non-empty.',
        },
        'new': {
            'type': 'string',
            'description': 'Replacement text.',
        },
        'replace_all': {
            'type': 'boolean',
            'description': 'Replace every occurrence instead of requiring a unique match.',
        },
    },
    'required': ['path', 'old', 'new'],
}

GLOB_SCHEMA = {
    'type': 'object',
    'properties': {
        'pattern': {
            'type': 'string',
            'description': 'Workspace-relative glob such as "src/**/*.py"; patterns without "/" match basenames.',
        },
    },
    'required': ['pattern'],
}

GREP_SCHEMA = {
    'type': 'object',
    'properties': {
        'pattern': {
            'type': 'string',
            'description': 'Python regular expression.',
        },
        'path': {
            'type': 'string',
            'description': 'Optional file or directory within the workspace (default: root).',
        },
        'include': {
            'type': 'string',
            'description': 'Optional glob filter for file paths, e.g. "*.py".',
        },
    },
    'required': ['pattern'],
}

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


def _check_int(value: Any, name: str, default: int, minimum: int = 1) -> int:
    '''Coerce an optional integer argument, raising a clear workspace error.'''
    if value is None:
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise WorkspaceError(f'{name} must be an integer')
    if number < minimum:
        raise WorkspaceError(f'{name} must be at least {minimum}')
    return number


def _limit_output(text: str, limit: int) -> str:
    '''Cap a tool result by characters while preserving both ends.'''
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    omitted = len(text) - head - tail
    return f'{text[:head]}\n[... {omitted} chars omitted ...]\n{text[-tail:]}'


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
    '''Create the six built-in tools bound to one workspace.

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

    def read_file(path: str, offset: Any = None, limit: Any = None) -> str:
        '''Read a file as numbered lines.'''
        start = _check_int(offset, 'offset', 1, minimum=1)
        count = _check_int(limit, 'limit', DEFAULT_READ_LINES, minimum=1)
        count = min(count, DEFAULT_READ_LINES)
        text = workspace.read_text(path)
        relative = workspace.display(workspace.resolve(path))
        lines = text.splitlines()
        total = len(lines)
        if total == 0:
            return f'{relative}: empty file'
        if start > total:
            return f'{relative}: file has {total} line(s); offset {start} is past the end'
        end = min(total, start - 1 + count)
        selected = lines[start - 1:end]
        body = '\n'.join(f'{number}\t{line}' for number, line in enumerate(selected, start))
        if end < total:
            body += (
                f'\n[showing lines {start}-{end} of {total}; '
                f'call read_file with offset={end + 1} to continue]'
            )
        return _limit_output(f'{relative} ({total} lines)\n{body}', max(1000, read_chars))

    def write_file(path: str, content: str) -> str:
        '''Create or fully overwrite a file.'''
        target = workspace.write_text(path, content)
        return f'Wrote {len(content)} characters to {workspace.display(target)}'

    def edit_file(path: str, old: str, new: str, replace_all: bool = False) -> str:
        '''Replace exact text inside one file.'''
        count = workspace.edit_text(path, old, new, replace_all=bool(replace_all))
        relative = workspace.display(workspace.resolve(path))
        return f'Replaced {count} occurrence(s) in {relative}'

    def glob(pattern: str) -> str:
        '''Find files by workspace-relative glob.'''
        matches, truncated = workspace.glob(pattern, limit=glob_limit)
        if not matches:
            return 'No files matched.'
        text = '\n'.join(matches)
        if truncated:
            text += f'\n[truncated at {glob_limit} matches]'
        return text

    def grep(pattern: str, path: Optional[str] = None, include: Optional[str] = None) -> str:
        '''Search text files with a regular expression.'''
        matches, truncated = workspace.grep(
            pattern, path=path, include=include, limit=grep_limit
        )
        if not matches:
            return 'No matches found.'
        text = '\n'.join(matches)
        if truncated:
            text += f'\n[truncated at {grep_limit} matches]'
        return text

    def run_command_tool(command: str) -> str:
        '''Run a shell command in the workspace root.'''
        return run_command(
            workspace,
            command,
            timeout=command_timeout,
            max_output_chars=command_output_chars,
            extra_env=extra_command_env,
        )

    return {
        'read_file': Tool(
            read_file, name='read_file',
            description=(
                'Read a UTF-8 file inside the workspace. Returns numbered lines. '
                'Use offset (1-based) and limit to page through large files.'
            ),
            parameters_schema=READ_FILE_SCHEMA, cache=False,
        ),
        'write_file': Tool(
            write_file, name='write_file',
            description=(
                'Write complete UTF-8 content to a file inside the workspace. '
                'Creates parent directories and overwrites the file. Use for new '
                'files or full rewrites; use edit_file for local changes.'
            ),
            parameters_schema=WRITE_FILE_SCHEMA, cache=False,
        ),
        'edit_file': Tool(
            edit_file, name='edit_file',
            description=(
                'Replace exact text in a workspace file. old must be non-empty. '
                'If old occurs more than once, pass replace_all=true. Read the '
                'file first so the exact old text is known.'
            ),
            parameters_schema=EDIT_FILE_SCHEMA, cache=False,
        ),
        'glob': Tool(
            glob, name='glob',
            description=(
                'Find workspace files by glob pattern (e.g. "src/**/*.py"). '
                'Patterns without "/" match basenames at any depth. Ignores '
                '.git, virtualenvs, node_modules, caches and the state directory.'
            ),
            parameters_schema=GLOB_SCHEMA, cache=False,
        ),
        'grep': Tool(
            grep, name='grep',
            description=(
                'Search UTF-8 files with a Python regular expression. path may be '
                'a workspace file or directory (default root); include is an '
                'optional path glob filter. Returns path:line: text.'
            ),
            parameters_schema=GREP_SCHEMA, cache=False,
        ),
        'run_command': Tool(
            run_command_tool, name='run_command',
            description=(
                'Run a shell command in the workspace root (cmd.exe on Windows, '
                '/bin/sh elsewhere). The command runs with the local user account '
                'and is NOT sandboxed; use only when command execution is granted. '
                'Returns exit code, stdout and stderr.'
            ),
            parameters_schema=RUN_COMMAND_SCHEMA, cache=False,
        ),
    }


__all__ = ['BUILTIN_TOOL_NAMES', 'build_tools']
