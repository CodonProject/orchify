"""Compatibility alias for :mod:`orchify.patch`.

The patch parser and applier now live in Orchify's core library so the file
tools plugin can use them outside the harness. Existing imports from
``orchify.harness.patch`` keep working.
"""

from orchify.patch import (
    END,
    END_OF_FILE,
    Hunk,
    Operation,
    apply_patch,
    parse_patch,
    patch_paths,
)
from orchify.patch import __all__

__all__ = list(__all__)
