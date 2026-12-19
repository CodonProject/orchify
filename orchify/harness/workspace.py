"""Compatibility alias for :mod:`orchify.workspace`.

The implementation now lives in Orchify's core library. Existing imports from
``orchify.harness.workspace`` keep working, but new code should import from
``orchify.workspace`` (or from the top-level ``orchify`` package) instead.
"""

from orchify.workspace import (
    RWLock,
    Workspace,
    WorkspaceError,
    match_glob,
    valid_relative_pattern,
)
from orchify.workspace import __all__

__all__ = list(__all__)
