import pytest

from orchify import Agent, Tool, Workspace
from orchify.permissions import PermissionPolicy, PermissionRule
from orchify.plugin_manager import orchify_plugins
from orchify.plugins import FileToolsPlugin
from orchify.policy import ToolPolicy, ToolRule
from orchify.testing import FakeLLM, final
from orchify.workspace import WorkspaceError


def test_file_tools_plugin_attaches_tools_and_respects_workspace_permission(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    plugin = FileToolsPlugin(root, permission='read_only', name='files_test')
    orchify_plugins.register(plugin)
    try:
        agent = Agent(
            name='files-agent',
            llm=FakeLLM([[final('ok')]]),
            tools=[],
            plugins=[plugin.id],
        )
        orchify_plugins.attach(plugin.id, agent)
        assert {'read_file', 'write_file', 'edit_file', 'apply_patch', 'glob', 'grep'} <= set(agent.tools)
        assert plugin.workspace.permission == 'read_only'

        (root / 'a.txt').write_text('hello\n', encoding='utf-8')
        tools = {tool.name: tool for tool in plugin._tools}
        read = tools['read_file'].execute(path='a.txt')
        assert '1\thello' in read
        with pytest.raises(WorkspaceError):
            tools['write_file'].execute(path='b.txt', content='x')
        assert not (root / 'b.txt').exists()
    finally:
        orchify_plugins.unregister('files_test')


def test_file_tools_plugin_can_select_tools_and_forward_workspace_options(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    plugin = FileToolsPlugin(
        root,
        tools=['read_file', 'glob'],
        name='files_subset_test',
        protected=('.env',),
    )
    orchify_plugins.register(plugin)
    try:
        agent = Agent(
            name='files-subset-agent',
            llm=FakeLLM([[final('ok')]]),
            tools=[],
            plugins=[plugin.id],
        )
        orchify_plugins.attach(plugin.id, agent)
        assert set(agent.tools) == {'read_file', 'glob'}
        (root / 'a.py').write_text('x = 1\n', encoding='utf-8')
        (root / '.env').write_text('SECRET=1', encoding='utf-8')
        assert '.env' not in agent.tools['glob'].execute(pattern='*')
        assert 'x = 1' in agent.tools['read_file'].execute(path='a.py')
        with pytest.raises(Exception):
            agent.tools['read_file'].execute(path='.env')
        with pytest.raises(ValueError):
            FileToolsPlugin(root, tools=['missing_tool'])
    finally:
        orchify_plugins.unregister('files_subset_test')


def test_file_tools_plugin_wires_workspace_permissions_into_agent(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    probe = Workspace(root)
    policy = PermissionPolicy(
        probe,
        [
            PermissionRule(('read_file', 'glob', 'grep'), 'allow'),
            PermissionRule('write_file', 'ask'),
        ],
        default='allow',
    )
    workspace = Workspace(root, permission_policy=policy)
    plugin = FileToolsPlugin(workspace, name='files_ask_test')
    orchify_plugins.register(plugin)
    try:
        custom = ToolPolicy([ToolRule('other', 'deny')], default='allow')
        agent = Agent(
            name='ask-agent',
            llm=FakeLLM([[final('ok')]]),
            tools=[],
            plugins=[plugin.id],
            tool_policy=custom,
        )
        orchify_plugins.attach(plugin.id, agent)
        assert agent.tool_decision(
            agent.tools['read_file'], {'path': 'a.txt'}
        ).allowed
        write = agent.tool_decision(
            agent.tools['write_file'], {'path': 'a.txt', 'content': 'x'}
        )
        assert write.needs_approval
        assert agent.tool_decision(
            Tool(func=lambda: 'x', name='other', description='other'), {}
        ).denied
    finally:
        orchify_plugins.unregister('files_ask_test')
