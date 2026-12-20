import json
import sys

import pytest

from orchify import Agent, Workspace
from orchify.plugin_manager import orchify_plugins
from orchify.plugins import (
    COMMAND_TOOL_NAMES,
    CommandToolsPlugin,
    build_command_tools,
)
from orchify.testing import FakeLLM, final
from orchify.workspace import WorkspaceError


def _python(script):
    return f'"{sys.executable}" -c "{script}"'


def _tools(plugin):
    return {tool.name: tool for tool in plugin._tools}


def test_command_plugin_attaches_and_runs_tools(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    plugin = CommandToolsPlugin(root, name='commands_test')
    orchify_plugins.register(plugin)
    try:
        agent = Agent(
            name='command-agent',
            llm=FakeLLM([[final('ok')]]),
            tools=[],
            plugins=[plugin.id],
        )
        orchify_plugins.attach(plugin.id, agent)
        assert set(COMMAND_TOOL_NAMES) <= set(agent.tools)

        tools = _tools(plugin)
        assert 'hello' in tools['run_command'].execute(
            command=_python("print('hello')")
        )
        started = json.loads(
            tools['start_command'].execute(
                command=_python(
                    "import time; print('bg', flush=True); time.sleep(0.3)"
                )
            )
        )
        assert started['id'] == 'cmd-1'
        assert started['state'] == 'running'
        waited = json.loads(
            tools['wait_command'].execute(process_id='cmd-1', timeout=10)
        )
        assert waited['state'] == 'exited'
        assert 'bg' in waited['stdout']
        status = json.loads(
            tools['command_status'].execute(process_id='cmd-1')
        )
        assert status['id'] == 'cmd-1'
        listed = json.loads(tools['command_status'].execute())
        assert [item['id'] for item in listed] == ['cmd-1']
    finally:
        orchify_plugins.unregister('commands_test')


def test_command_plugin_subset_permission_and_unload(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    subset = CommandToolsPlugin(
        root,
        tools=['start_command', 'wait_command'],
        name='commands_subset_test',
    )
    assert set(_tools(subset)) == {'start_command', 'wait_command'}
    with pytest.raises(ValueError):
        CommandToolsPlugin(root, tools=['missing_tool'])

    read_only = CommandToolsPlugin(Workspace(root, permission='read_only'))
    read_tools = _tools(read_only)
    with pytest.raises(WorkspaceError):
        read_tools['run_command'].execute(command='echo hi')
    with pytest.raises(WorkspaceError):
        read_tools['start_command'].execute(command=_python("print('no')"))
    orchify_plugins.register(read_only)
    try:
        ro_agent = Agent(
            name='read-only-command-agent',
            llm=FakeLLM([[final('ok')]]),
            tools=[],
            plugins=[read_only.id],
        )
        orchify_plugins.attach(read_only.id, ro_agent)
        assert ro_agent.tool_decision(
            ro_agent.tools['run_command'], {'command': 'echo hi'}
        ).denied
    finally:
        orchify_plugins.unregister(read_only.id)

    plugin = CommandToolsPlugin(root, tools=['start_command'], name='commands_cleanup_test')
    orchify_plugins.register(plugin)
    try:
        agent = Agent(
            name='cleanup-agent',
            llm=FakeLLM([[final('ok')]]),
            tools=[],
            plugins=[plugin.id],
        )
        orchify_plugins.attach(plugin.id, agent)
        started = json.loads(
            _tools(plugin)['start_command'].execute(
                command=_python('import time; time.sleep(30)')
            )
        )
        job = plugin.executor.get(started['id'])
        assert job.process.poll() is None
    finally:
        orchify_plugins.unregister('commands_cleanup_test')
    assert plugin.executor.status(started['id'])['state'] == 'stopped'


def test_build_command_tools_rejects_unknown_names(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    plugin = CommandToolsPlugin(root, tools=['run_command'])
    with pytest.raises(ValueError):
        build_command_tools(plugin.executor, tools=['nope'])
