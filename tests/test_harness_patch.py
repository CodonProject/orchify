import textwrap

import pytest

from orchify.harness.patch import apply_patch, parse_patch, patch_paths
from orchify.harness.tools import build_tools
from orchify.workspace import Workspace, WorkspaceError


def _workspace(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    return root, Workspace(root)


def _patch(text):
    return textwrap.dedent(text).strip('\n')


def test_apply_patch_add_update_move_delete(tmp_path):
    root, ws = _workspace(tmp_path)
    (root / 'a.txt').write_text('one\ntwo\nthree\n', encoding='utf-8')
    (root / 'old.txt').write_text('remove me\n', encoding='utf-8')
    patch = _patch(
        """\
        *** Begin Patch
        *** Add File: notes/new.md
        +# Title
        +
        +body
        *** Update File: a.txt
        @@
         one
        -two
        +TWO
         three
        *** Update File: a.txt
        *** Move to: renamed.txt
        @@
         TWO
        +two-and-a-half
        *** Delete File: old.txt
        *** End Patch
        """
    )
    summary = apply_patch(ws, patch)
    assert 'A notes/new.md' in summary
    assert 'R a.txt -> renamed.txt' in summary
    assert 'D old.txt' in summary
    assert (root / 'notes/new.md').read_text() == '# Title\n\nbody\n'
    assert (root / 'renamed.txt').read_text() == (
        'one\nTWO\ntwo-and-a-half\nthree\n'
    )
    assert not (root / 'a.txt').exists()
    assert not (root / 'old.txt').exists()


def test_apply_patch_rejects_whole_patch_on_bad_hunk(tmp_path):
    root, ws = _workspace(tmp_path)
    (root / 'a.txt').write_text('keep\n', encoding='utf-8')
    patch = _patch(
        """\
        *** Begin Patch
        *** Add File: added.txt
        +new content
        *** Update File: a.txt
        @@
        -missing
        +replacement
        *** End Patch
        """
    )
    with pytest.raises(WorkspaceError, match='did not match'):
        apply_patch(ws, patch)
    assert not (root / 'added.txt').exists()
    assert (root / 'a.txt').read_text() == 'keep\n'


def test_apply_patch_requires_unique_hunk_and_end_of_file(tmp_path):
    root, ws = _workspace(tmp_path)
    (root / 'dup.txt').write_text('same\nsame\n', encoding='utf-8')
    ambiguous = _patch(
        """\
        *** Begin Patch
        *** Update File: dup.txt
        @@
        -same
        +new
        *** End Patch
        """
    )
    with pytest.raises(WorkspaceError, match='2 locations'):
        apply_patch(ws, ambiguous)

    (root / 'tail.txt').write_text('a\nb\n', encoding='utf-8')
    eof_patch = _patch(
        """\
        *** Begin Patch
        *** Update File: tail.txt
        @@
         b
        +c
        *** End of File
        *** End Patch
        """
    )
    apply_patch(ws, eof_patch)
    assert (root / 'tail.txt').read_text() == 'a\nb\nc\n'
    assert patch_paths(eof_patch) == ['tail.txt']
    assert [op.kind for op in parse_patch(eof_patch)] == ['update']


def test_apply_patch_tool_is_builtin(tmp_path):
    root, ws = _workspace(tmp_path)
    tools = build_tools(ws)
    result = tools['apply_patch'].execute(
        patch='*** Begin Patch\n*** Add File: hello.txt\n+hi\n*** End Patch\n'
    )
    assert 'A hello.txt' in result
    assert (root / 'hello.txt').read_text() == 'hi\n'
