'''Workspace file tools, shipped as an opt-in Orchify plugin.

The plugin exposes read/search/write/edit/patch tools bound to one
:class:`orchify.workspace.Workspace`. Attach it to any Agent, or use the
``build_file_tools()`` helper when composing a harness profile.

Permission checks are optional and live on the workspace itself: create
``Workspace(root, permission='read_only')`` (or pass a custom
``PermissionPolicy``) and every file tool below is enforced at the workspace
boundary. When the plugin is attached to an Agent, it installs its scoped
workspace policy on that Agent so ``ask`` decisions reach the normal approval
flow; tools outside the plugin are unaffected.

Usage::

    from orchify import Agent, Workspace, orchify_plugins
    from orchify.plugins import FileToolsPlugin

    plugin = FileToolsPlugin(Workspace('.', permission='workspace_write'))
    orchify_plugins.register(plugin)
    agent = Agent(name='editor', llm=llm, plugins=[plugin.id])
'''

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from orchify.patch import apply_patch as apply_workspace_patch
from orchify.plugin import Plugin
from orchify.plugins._policy import install_workspace_permission_policy
from orchify.tool import Tool
from orchify.tool_catalog import FILE_TOOL_NAMES
from orchify.workspace import Workspace, WorkspaceError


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

APPLY_PATCH_SCHEMA = {
    'type': 'object',
    'properties': {
        'patch': {
            'type': 'string',
            'description': (
                'Patch text wrapped in *** Begin Patch / *** End Patch with '
                '*** Add File, *** Update File (optional *** Move to and @@ '
                'hunks), or *** Delete File sections. Update hunks use a leading '
                'space for context, - for removed lines and + for added lines.'
            ),
        },
    },
    'required': ['patch'],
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


def build_file_tools(
    workspace: Workspace,
    *,
    read_chars: int = DEFAULT_READ_CHARS,
    glob_limit: int = DEFAULT_GLOB_RESULTS,
    grep_limit: int = DEFAULT_SEARCH_RESULTS,
) -> Dict[str, Tool]:
    '''Create the workspace file tools bound to ``workspace``.

    The tools delegate all confinement and optional permission checks to the
    workspace, so a workspace created with ``permission='read_only'`` (or a
    custom policy) rejects writes even when a caller invokes the tool directly.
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

    def apply_patch_tool(patch: str) -> str:
        '''Apply a structured multi-file patch inside the workspace.'''
        return apply_workspace_patch(workspace, patch)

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
        'apply_patch': Tool(
            apply_patch_tool, name='apply_patch',
            description=(
                'Edit files with one patch. Start with *** Begin Patch and a block '
                '*** Add File: path (lines start with +), *** Update File: path '
                '(optional *** Move to: new_path, then hunks with @@ or @@ context, '
                'space-prefixed context, + added, - removed lines), or *** Delete '
                'File: path; end with *** End Patch. The whole patch is validated '
                'before any write, so a bad hunk changes nothing. Include enough '
                'context to match one location and keep exact indentation. Use '
                '*** End of File to anchor the last hunk to the file end. Prefer '
                'apply_patch for multi-file or multi-region changes; use edit_file '
                'for one small exact replacement.'
            ),
            parameters_schema=APPLY_PATCH_SCHEMA, cache=False,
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
    }


class FileToolsPlugin(Plugin):
    '''Official plugin exposing workspace file tools on an Agent.

    Args:
        workspace: An existing :class:`Workspace`, or a directory path used to
            create one. When a path is given, ``permission`` /
            ``permission_policy`` / ``protected`` / ``state_dir`` and the other
            :class:`Workspace` options are forwarded to the constructor.
        tools: Optional subset of :data:`FILE_TOOL_NAMES` to expose.
        name: Optional plugin id; defaults to ``'file_tools'``.
        read_chars: Character cap for one ``read_file`` response.
        glob_limit: Maximum paths returned by ``glob``.
        grep_limit: Maximum matches returned by ``grep``.
    '''

    name = 'file_tools'
    version = '0.1.0'
    description = 'Read, search, write, edit and patch files inside a Workspace.'
    default_tools = FILE_TOOL_NAMES

    def __init__(
        self,
        workspace: Any = '.',
        *,
        tools: Optional[Iterable[str]] = None,
        name: Optional[str] = None,
        read_chars: int = DEFAULT_READ_CHARS,
        glob_limit: int = DEFAULT_GLOB_RESULTS,
        grep_limit: int = DEFAULT_SEARCH_RESULTS,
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
        built = build_file_tools(
            self.workspace,
            read_chars=read_chars,
            glob_limit=glob_limit,
            grep_limit=grep_limit,
        )
        requested = tuple(tools) if tools is not None else FILE_TOOL_NAMES
        unknown = [item for item in requested if item not in built]
        if unknown:
            raise ValueError(
                'unknown file tool(s): ' + ', '.join(str(item) for item in unknown)
            )
        self._tool_names = frozenset(requested)
        for tool_name in requested:
            self.add_tool(built[tool_name])

    def bind(self, agent):
        '''Bind the plugin and install its workspace permission policy.'''
        agent = super().bind(agent)
        install_workspace_permission_policy(agent, self.workspace, self._tool_names)
        return agent


__all__ = [
    'FileToolsPlugin',
    'FILE_TOOL_NAMES',
    'build_file_tools',
    'DEFAULT_READ_LINES',
    'DEFAULT_READ_CHARS',
    'DEFAULT_SEARCH_RESULTS',
    'DEFAULT_GLOB_RESULTS',
    'READ_FILE_SCHEMA',
    'WRITE_FILE_SCHEMA',
    'EDIT_FILE_SCHEMA',
    'APPLY_PATCH_SCHEMA',
    'GLOB_SCHEMA',
    'GREP_SCHEMA',
]
