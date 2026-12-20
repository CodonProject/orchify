import subprocess
import sys
from pathlib import Path

import pytest

import orchify
from orchify import Workspace, WorkspaceError
from orchify.permissions import PermissionPolicy, PermissionRule, preset_policy
from orchify.workspace import match_glob, valid_relative_pattern


def test_core_workspace_exports_and_harness_compat():
    import orchify.harness
    import orchify.workspace
    from orchify.harness import workspace as legacy

    assert orchify.Workspace is orchify.workspace.Workspace
    assert orchify.WorkspaceError is orchify.workspace.WorkspaceError
    assert legacy.Workspace is orchify.workspace.Workspace
    assert legacy.WorkspaceError is orchify.workspace.WorkspaceError
    assert legacy.match_glob is match_glob
    assert legacy.valid_relative_pattern is valid_relative_pattern
    assert not hasattr(orchify.harness, 'Workspace')
    assert not hasattr(orchify.harness, 'WorkspaceError')
    assert 'Workspace' not in orchify.harness.__all__


def test_core_workspace_does_not_import_harness():
    root = Path(__file__).resolve().parents[1]
    code = (
        'import sys, orchify.workspace; '
        "print('orchify.harness' in sys.modules); "
        "print('orchify.workspace' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, '-c', code],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.split() == ['False', 'True']


def test_workspace_boundary_crlf_and_search(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    state = root / '.state'
    state.mkdir()
    ws = Workspace(root, state_dir=state, protected=('.env', 'data'))
    (root / '.env').write_text('SECRET=1', encoding='utf-8')
    (root / 'data').mkdir()

    assert ws.resolve('a.txt') == (root / 'a.txt').resolve()
    with pytest.raises(WorkspaceError):
        ws.resolve('../outside.txt')
    with pytest.raises(WorkspaceError):
        ws.resolve('.env')
    with pytest.raises(WorkspaceError):
        ws.resolve('data')
    with pytest.raises(WorkspaceError):
        ws.resolve('.state')

    ws.write_text('src/a.py', 'one\r\ntwo\r\n')
    assert (root / 'src/a.py').read_bytes() == b'one\r\ntwo\r\n'
    assert ws.edit_text('src/a.py', 'two', 'TWO') == 1
    assert (root / 'src/a.py').read_bytes() == b'one\r\nTWO\r\n'
    assert ws.glob('**/*.py') == (['src/a.py'], False)
    assert '.env' not in '\n'.join(ws.glob('*')[0])

    hits, truncated = ws.grep('TWO', path='src', include='*.py')
    assert hits == ['src/a.py:2: TWO']
    assert truncated is False
    assert match_glob('src/a.py', 'src/**/*.py')
    assert valid_relative_pattern('src\\*.py') == 'src/*.py'


def test_workspace_permission_presets(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    (root / 'existing.txt').write_text('hello\n', encoding='utf-8')

    read_only = Workspace(root, permission='read_only')
    assert read_only.permission == 'read_only'
    assert read_only.permission_policy is not None
    assert read_only.read_text('existing.txt') == 'hello\n'
    with pytest.raises(WorkspaceError):
        read_only.write_text('new.txt', 'x')
    with pytest.raises(WorkspaceError):
        read_only.edit_text('existing.txt', 'hello', 'bye')
    assert not (root / 'new.txt').exists()
    assert read_only.may_use('read_file')
    assert not read_only.may_use('write_file')
    assert read_only.decide('write_file', {'path': 'new.txt'}).action == 'deny'

    writable = Workspace(root, permission='workspace_write')
    writable.write_text('new.txt', 'x')
    assert writable.read_text('new.txt') == 'x'
    assert writable.edit_text('new.txt', 'x', 'y') == 1
    assert not writable.may_use('run_command')

    with pytest.raises(WorkspaceError):
        Workspace(root, permission='unknown')
    with pytest.raises(WorkspaceError):
        Workspace(
            root,
            permission='read_only',
            permission_policy=preset_policy('full_access', read_only),
        )


def test_workspace_custom_permission_policy(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    probe = Workspace(root)
    policy = PermissionPolicy(
        probe,
        [
            PermissionRule(('read_file', 'glob', 'grep'), 'allow'),
            PermissionRule('write_file', 'allow', paths='src/**'),
        ],
        default='deny',
    )
    ws = Workspace(root, permission_policy=policy)
    ws.write_text('src/a.txt', 'ok\n')
    assert ws.read_text('src/a.txt') == 'ok\n'
    assert ws.glob('**/*.txt')[0] == ['src/a.txt']
    with pytest.raises(WorkspaceError):
        ws.write_text('other.txt', 'no')
    with pytest.raises(WorkspaceError):
        ws.edit_text('src/a.txt', 'ok', 'no')
    # A policy bound to a different workspace is rejected.
    other_root = tmp_path / 'other'
    other_root.mkdir()
    other = Workspace(other_root)
    with pytest.raises(WorkspaceError):
        ws.set_permission_policy(PermissionPolicy(other, [], default='allow'))


def test_session_inherits_workspace_permission_option(tmp_path):
    from orchify.harness import Session
    from orchify.testing import FakeLLM, final

    root = tmp_path / 'repo'
    root.mkdir()
    (tmp_path / 'state').mkdir()
    workspace = Workspace(root, permission='read_only')
    llm = FakeLLM([[final('ok')]])
    with Session(
        workspace,
        llm,
        model='gpt-4o',
        state_dir=tmp_path / 'state',
        compaction=False,
        prompt_cache=False,
    ) as session:
        assert session.permission == 'read_only'
        assert 'read_file' in session.tool_names
        assert 'write_file' not in session.tool_names
        assert session.permission_policy is workspace.permission_policy


def test_session_explicit_permission_overrides_workspace_option(tmp_path):
    from orchify.harness import Session
    from orchify.testing import FakeLLM, final

    root = tmp_path / 'repo'
    root.mkdir()
    (tmp_path / 'state-explicit').mkdir()
    workspace = Workspace(root, permission='read_only')
    llm = FakeLLM([[final('ok')]])
    with Session(
        workspace,
        llm,
        model='gpt-4o',
        state_dir=tmp_path / 'state-explicit',
        compaction=False,
        prompt_cache=False,
        permission='workspace_write',
    ) as session:
        assert session.permission == 'workspace_write'
        assert 'write_file' in session.tool_names
        assert workspace.permission == 'workspace_write'
