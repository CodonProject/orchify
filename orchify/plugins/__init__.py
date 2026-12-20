'''Opt-in plugins shipped with orchify.

Nothing here is loaded automatically: import the class you want and register it
with the plugin manager (or attach it to an agent), because every one of them
changes request behaviour or adds bookkeeping::

    from orchify.plugins import (
        CommandToolsPlugin, ContextWindowPlugin, CostPlugin, FileToolsPlugin,
    )
    from orchify import Workspace, orchify_plugins

    orchify_plugins.register(ContextWindowPlugin(max_prompt_tokens=16000))
    orchify_plugins.register(CostPlugin(max_run_cost=0.50))
    orchify_plugins.register(FileToolsPlugin(Workspace('.')))
    orchify_plugins.register(CommandToolsPlugin(Workspace('.', permission='full_access')))

    agent = Agent(
        name='assistant',
        plugins=['context_window', 'cost', 'file_tools', 'command_tools'],
    )

Attributes:
    ContextWindowPlugin (type): Keeps prompts inside a token budget.
    CostPlugin (type): Prices tokens and exposes spend per run.
    FileToolsPlugin (type): Exposes read/search/write/edit/patch tools bound
        to a Workspace; build_file_tools() is the harness-facing builder.
    CommandToolsPlugin (type): Exposes synchronous and background command tools
        bound to a Workspace; build_command_tools() is the shared builder.
'''

from orchify.plugins.context import ContextWindowPlugin, TrimResult
from orchify.plugins.compaction import (
    CompactionError,
    CompactionPlugin,
    CompactionResult,
)
from orchify.plugins.cost import CostPlugin
from orchify.plugins.commands import (
    COMMAND_TOOL_NAMES,
    CommandToolsPlugin,
    build_command_tools,
)
from orchify.plugins.files import FILE_TOOL_NAMES, FileToolsPlugin, build_file_tools

__all__ = ['CompactionError', 'CompactionPlugin', 'CompactionResult',
           'ContextWindowPlugin', 'CostPlugin', 'FileToolsPlugin',
           'FILE_TOOL_NAMES', 'CommandToolsPlugin', 'COMMAND_TOOL_NAMES',
           'TrimResult', 'build_file_tools', 'build_command_tools']
