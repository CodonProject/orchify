from orchify import permissions, tool_catalog
from orchify.command import COMMAND_TOOL_NAMES as command_names
from orchify.harness.tools import BUILTIN_TOOL_NAMES
from orchify.plugins import COMMAND_TOOL_NAMES as plugin_command_names
from orchify.plugins import FILE_TOOL_NAMES as plugin_file_names
from orchify.plugins import commands as command_plugin
from orchify.plugins import files as file_plugin


def test_tool_catalog_is_single_source_for_groups():
    assert tool_catalog.READ_TOOLS == ('read_file', 'glob', 'grep')
    assert tool_catalog.WRITE_TOOLS == ('write_file', 'edit_file', 'apply_patch')
    assert tool_catalog.EXEC_TOOLS == (
        'run_command',
        'start_command',
        'wait_command',
        'command_status',
        'stop_command',
    )
    assert permissions.READ_TOOLS == tool_catalog.READ_TOOLS
    assert permissions.WRITE_TOOLS == tool_catalog.WRITE_TOOLS
    assert permissions.EXEC_TOOLS == tool_catalog.EXEC_TOOLS
    assert permissions.PATH_ARGUMENTS == tool_catalog.PATH_ARGUMENTS


def test_plugins_and_harness_reuse_catalog_names():
    assert command_names == tool_catalog.COMMAND_TOOL_NAMES
    assert plugin_command_names == tool_catalog.COMMAND_TOOL_NAMES
    assert command_plugin.COMMAND_TOOL_NAMES == tool_catalog.COMMAND_TOOL_NAMES
    assert plugin_file_names == tool_catalog.FILE_TOOL_NAMES
    assert file_plugin.FILE_TOOL_NAMES == tool_catalog.FILE_TOOL_NAMES
    assert BUILTIN_TOOL_NAMES == tool_catalog.HARNESS_TOOL_NAMES
    assert tool_catalog.BACKGROUND_COMMAND_TOOLS == (
        'start_command',
        'wait_command',
        'command_status',
        'stop_command',
    )


def test_tool_catalog_capabilities():
    read_file = tool_catalog.get_tool_capability('read_file')
    assert read_file.effects == ('read',)
    assert read_file.resources == (('path', 'path', None, True),)
    grep = tool_catalog.get_tool_capability('grep')
    assert grep.resources == (('path', 'path', '.', False),)
    apply_patch = tool_catalog.get_tool_capability('apply_patch')
    assert apply_patch.effects == ('write',)
    assert apply_patch.resources == ()
    unknown = tool_catalog.get_tool_capability('not-a-core-tool')
    assert unknown.effects == ()
    assert unknown.resources == ()
