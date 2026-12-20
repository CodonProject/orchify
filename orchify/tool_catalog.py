'''Canonical capability metadata for Orchify's built-in file and command tools.

This is the single Python source for tool names, effect groups, path bindings
and control-tool lists. The official plugins, permission presets, harness
profile specs and the web gateway derive their metadata from here instead of
maintaining parallel strings.

Resource entries are ``(argument, kind, default, required)`` tuples; the
harness turns them into ``ResourceBinding`` objects.
'''

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class ToolCapability:
    name: str
    effects: Tuple[str, ...] = ()
    resources: Tuple[Tuple[str, str, Optional[str], bool], ...] = ()


# The order matches the historical tool order exposed by the file plugin and
# the coding profile prompt/tool pack.
_TOOL_CAPABILITIES: Tuple[ToolCapability, ...] = (
    ToolCapability('read_file', ('read',), (('path', 'path', None, True),)),
    ToolCapability('write_file', ('write',), (('path', 'path', None, True),)),
    ToolCapability('edit_file', ('write',), (('path', 'path', None, True),)),
    ToolCapability('apply_patch', ('write',), ()),
    ToolCapability('glob', ('read',), ()),
    ToolCapability('grep', ('read',), (('path', 'path', '.', False),)),
    ToolCapability('run_command', ('exec',), ()),
    ToolCapability('start_command', ('exec',), ()),
    ToolCapability('wait_command', ('exec',), ()),
    ToolCapability('command_status', ('exec',), ()),
    ToolCapability('stop_command', ('exec',), ()),
)

_BY_NAME: Dict[str, ToolCapability] = {
    item.name: item for item in _TOOL_CAPABILITIES
}

FILE_TOOL_NAMES = (
    'read_file',
    'write_file',
    'edit_file',
    'apply_patch',
    'glob',
    'grep',
)

COMMAND_TOOL_NAMES = (
    'run_command',
    'start_command',
    'wait_command',
    'command_status',
    'stop_command',
)

#: Command tools that only inspect/stop jobs started by the same executor.
COMMAND_CONTROL_TOOLS = ('wait_command', 'command_status', 'stop_command')

BACKGROUND_COMMAND_TOOLS = ('start_command',) + COMMAND_CONTROL_TOOLS

HARNESS_TOOL_NAMES = FILE_TOOL_NAMES + ('run_command',)

READ_TOOLS = tuple(
    item.name for item in _TOOL_CAPABILITIES if 'read' in item.effects
)
WRITE_TOOLS = tuple(
    item.name for item in _TOOL_CAPABILITIES if 'write' in item.effects
)
EXEC_TOOLS = tuple(
    item.name for item in _TOOL_CAPABILITIES if 'exec' in item.effects
)
BUILTIN_TOOLS = READ_TOOLS + WRITE_TOOLS + EXEC_TOOLS

#: Tools whose first resource binding names a path argument.
PATH_ARGUMENTS: Dict[str, str] = {}
PATH_WRITE_TOOLS = []
PATH_READ_TOOLS = []
for _item in _TOOL_CAPABILITIES:
    if _item.resources:
        PATH_ARGUMENTS[_item.name] = _item.resources[0][0]
    if 'write' in _item.effects and _item.resources:
        PATH_WRITE_TOOLS.append(_item.name)
    if 'read' in _item.effects and _item.resources:
        PATH_READ_TOOLS.append(_item.name)
PATH_WRITE_TOOLS = tuple(PATH_WRITE_TOOLS)
PATH_READ_TOOLS = tuple(PATH_READ_TOOLS)


def get_tool_capability(name: str) -> ToolCapability:
    '''Return capability metadata for a known tool.

    Unknown names receive an empty capability so application extras can be
    described without adding them to this catalog.
    '''
    key = str(name or '')
    return _BY_NAME.get(key, ToolCapability(key))


__all__ = [
    'BACKGROUND_COMMAND_TOOLS',
    'BUILTIN_TOOLS',
    'COMMAND_CONTROL_TOOLS',
    'COMMAND_TOOL_NAMES',
    'EXEC_TOOLS',
    'FILE_TOOL_NAMES',
    'HARNESS_TOOL_NAMES',
    'PATH_ARGUMENTS',
    'PATH_READ_TOOLS',
    'PATH_WRITE_TOOLS',
    'READ_TOOLS',
    'ToolCapability',
    'WRITE_TOOLS',
    'get_tool_capability',
]
