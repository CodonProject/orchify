"""Compatibility alias for :mod:`orchify.permissions`.

The permission engine now lives in Orchify's core library so it can be attached
to a :class:`orchify.workspace.Workspace` as an optional option. Existing
imports from ``orchify.harness.permissions`` keep working.
"""

from orchify.permissions import (
    BUILTIN_TOOLS,
    EXEC_TOOLS,
    PATH_ARGUMENTS,
    PRESETS,
    READ_TOOLS,
    WRITE_TOOLS,
    PermissionPolicy,
    PermissionRule,
    preset_policy,
)
from orchify.permissions import __all__

__all__ = list(__all__)
