"""Compatibility alias for :mod:`orchify.command`.

Command execution now lives in Orchify's core library so plugins and the web
gateway can share one implementation. Existing imports from
``orchify.harness.shell`` keep working.
"""

from orchify.command import (
    DEFAULT_COMMAND_OUTPUT,
    DEFAULT_COMMAND_TIMEOUT,
    MAX_COMMAND_TIMEOUT,
    SAFE_ENV_KEYS,
    command_env,
    run_command,
)
__all__ = [
    'DEFAULT_COMMAND_OUTPUT',
    'DEFAULT_COMMAND_TIMEOUT',
    'MAX_COMMAND_TIMEOUT',
    'SAFE_ENV_KEYS',
    'command_env',
    'run_command',
]
