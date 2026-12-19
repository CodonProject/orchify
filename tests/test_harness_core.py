import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchify.harness.permissions import PermissionPolicy, PermissionRule, preset_policy
from orchify.harness.shell import run_command
from orchify.harness.tools import build_tools
from orchify.workspace import Workspace, WorkspaceError


def _workspace(tmp_path):
    '''Return a workspace rooted in a fresh directory.'''
    root = tmp_path / 'repo'
    root.mkdir()
    return root, Workspace(root)


def test_workspace_rejects_escapes_protected_paths_and_crlf_edits(tmp_path):
    '''File operations stay inside the root and preserve CRLF edits.'''
    root = tmp_path / 'repo'
    root.mkdir()
    state = root / '.state'
    state.mkdir()
    outside = tmp_path / 'outside.txt'
    outside.write_text('outside', encoding='utf-8')
    ws = Workspace(root, state_dir=state)

    with pytest.raises(WorkspaceError, match='outside'):
        ws.resolve('../outside.txt')
    with pytest.raises(WorkspaceError, match='outside'):
        ws.resolve(str(outside))
    with pytest.raises(WorkspaceError, match='protected'):
        ws.resolve('.git/config')
    with pytest.raises(WorkspaceError, match='protected'):
        ws.resolve('.state/session.json')
    with pytest.raises(WorkspaceError, match='NUL'):
        ws.resolve('bad\x00name')

    target = ws.write_text('src/a.txt', 'hello\nworld\n')
    assert target.exists()
    assert ws.read_text('src/a.txt') == 'hello\nworld\n'

    ws.write_text('dup.txt', 'x x')
    with pytest.raises(WorkspaceError, match='occurs 2 times'):
        ws.edit_text('dup.txt', 'x', 'y')
    assert ws.edit_text('dup.txt', 'x', 'y', replace_all=True) == 2
    assert ws.read_text('dup.txt') == 'y y'
    with pytest.raises(WorkspaceError, match='not found'):
        ws.edit_text('dup.txt', 'missing', 'z')

    crlf = root / 'crlf.txt'
    crlf.write_bytes(b'one\r\ntwo\r\n')
    assert ws.read_text('crlf.txt') == 'one\ntwo\n'
    ws.edit_text('crlf.txt', 'two', 'TWO')
    assert crlf.read_bytes() == b'one\r\nTWO\r\n'


def test_workspace_search_ignores_dirs_and_supports_limits(tmp_path):
    '''glob/grep return relative results, skip noise and respect limits.'''
    root, ws = _workspace(tmp_path)
    ws.write_text('src/a.py', 'def one():\n    return 1\n')
    ws.write_text('src/b.py', 'def two():\n    return 2\n')
    ws.write_text('node_modules/n.py', 'def hidden():\n    return 3\n')
    ws.write_text('src/notes.txt', 'return not a python file\n')

    found, truncated = ws.glob('**/*.py')
    assert found == ['src/a.py', 'src/b.py']
    assert truncated is False
    found, truncated = ws.glob('**/*.py', limit=1)
    assert len(found) == 1
    assert truncated is True

    hits, truncated = ws.grep('return', include='*.py')
    assert [line.split(':', 1)[0] for line in hits] == ['src/a.py', 'src/b.py']
    assert truncated is False
    hits, truncated = ws.grep('return', limit=1)
    assert len(hits) == 1
    assert truncated is True
    with pytest.raises(WorkspaceError):
        ws.grep('(')


def test_workspace_protected_paths_are_rejected_and_hidden(tmp_path):
    '''Extra protected files and directories cannot be read or searched.'''
    root, _ = _workspace(tmp_path)
    (root / '.env').write_text('TOKEN=secret', encoding='utf-8')
    (root / 'app-data').mkdir()
    (root / 'app-data' / 'state.db').write_text('state', encoding='utf-8')
    (root / 'src').mkdir()
    (root / 'src' / 'a.py').write_text('def visible():\n    return 1\n', encoding='utf-8')
    ws = Workspace(root, protected=('.env', 'app-data'))

    with pytest.raises(WorkspaceError, match='protected'):
        ws.read_text('.env')
    with pytest.raises(WorkspaceError, match='protected'):
        ws.write_text('.env', 'changed')
    with pytest.raises(WorkspaceError, match='protected'):
        ws.resolve('app-data/state.db')

    found, _ = ws.glob('**/*')
    assert found == ['src/a.py']
    hits, _ = ws.grep('secret')
    assert hits == []
    hits, _ = ws.grep('visible', include='*.py')
    assert hits and hits[0].startswith('src/a.py:')


def test_workspace_rejects_symlink_escape(tmp_path):
    '''A symlink inside the root cannot be used to escape it.'''
    root, ws = _workspace(tmp_path)
    outside = tmp_path / 'outside-dir'
    outside.mkdir()
    (outside / 'secret.txt').write_text('secret', encoding='utf-8')
    link = root / 'link'
    try:
        os.symlink(str(outside), str(link), target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks are not available on this platform')
    with pytest.raises(WorkspaceError, match='outside'):
        ws.resolve('link/secret.txt')
    found, _ = ws.glob('**/*')
    assert not any(item.startswith('link/') for item in found)


def test_permission_presets_paths_and_strictest_action(tmp_path):
    '''Presets, custom path scopes and deny precedence behave as documented.'''
    root, ws = _workspace(tmp_path)
    read_only = preset_policy('read_only', ws)
    assert read_only.decide('read_file', {'path': 'a.txt'}).allowed
    assert read_only.decide('write_file', {'path': 'a.txt'}).denied
    assert read_only.may_use('read_file')
    assert not read_only.may_use('write_file')
    assert not read_only.may_use('run_command')

    write = preset_policy('workspace_write', ws)
    assert write.decide('write_file', {'path': 'src/a.txt'}).allowed
    assert write.decide('write_file', {'path': '.git/config'}).denied
    assert write.decide('read_file', {'path': '../x'}).denied
    assert not write.may_use('run_command')
    with pytest.raises(ValueError, match='cannot grant built-in'):
        preset_policy('read_only', ws, allow_tools=['run_command'])

    full = preset_policy('full_access', ws)
    assert full.decide('run_command', {'command': 'echo hi'}).allowed
    assert full.may_use('anything')

    custom = PermissionPolicy(
        ws,
        [
            PermissionRule(['read_file', 'write_file'], 'allow', paths=['src/**']),
            PermissionRule(['write_file'], 'deny', paths=['src/secret/**']),
            PermissionRule(['glob'], 'deny', reason='glob is not exposed here'),
        ],
        default='deny',
    )
    assert custom.decide('read_file', {'path': 'src/a.txt'}).allowed
    assert custom.decide('read_file', {'path': 'tests/a.txt'}).denied
    assert custom.decide('write_file', {'path': 'src/secret/key.txt'}).denied
    assert custom.decide('write_file', {'path': 'src/ok.txt'}).allowed
    assert not custom.may_use('glob')
    assert not custom.may_use('run_command')
    assert not custom.may_use('totally-unknown')


def test_tools_read_write_edit_glob_grep(tmp_path):
    '''The built-in harness tools operate through the workspace.'''
    root, ws = _workspace(tmp_path)
    tools = build_tools(ws, command_timeout=5.0, command_output_chars=500)
    assert set(tools) == {
        'read_file', 'write_file', 'edit_file', 'apply_patch',
        'glob', 'grep', 'run_command',
    }

    written = tools['write_file'].execute(path='src/a.py', content='one\ntwo\n')
    assert 'Wrote 8 characters' in written
    read = tools['read_file'].execute(path='src/a.py', offset=1, limit=1)
    assert '1\tone' in read
    assert '2\ttwo' not in read

    edited = tools['edit_file'].execute(
        path='src/a.py', old='two', new='TWO', replace_all=False
    )
    assert 'Replaced 1 occurrence' in edited
    assert 'TWO' in (root / 'src/a.py').read_text(encoding='utf-8')

    files = tools['glob'].execute(pattern='**/*.py')
    assert 'src/a.py' in files
    hits = tools['grep'].execute(pattern='TWO', path=None, include='*.py')
    assert 'src/a.py:2: TWO' in hits


def test_tools_command_env_and_timeout(tmp_path):
    '''run_command scrubs host secrets, caps output and kills timed-out trees.'''
    root, ws = _workspace(tmp_path)
    tools = build_tools(
        ws,
        command_timeout=5.0,
        command_output_chars=400,
        extra_command_env={'ORCHIFY_EXTRA': 'visible'},
    )
    command = tools['run_command']
    secret_name = 'ORCHIFY_TEST_SECRET_VALUE'
    old = os.environ.get(secret_name)
    os.environ[secret_name] = 'do-not-leak'
    try:
        (root / 'env_probe.py').write_text(
            "import os\n"
            "print(os.environ.get('ORCHIFY_TEST_SECRET_VALUE'))\n"
            "print(os.environ.get('ORCHIFY_EXTRA'))\n",
            encoding='utf-8',
        )
        output = command.execute(command=f'"{sys.executable}" env_probe.py')
    finally:
        if old is None:
            os.environ.pop(secret_name, None)
        else:
            os.environ[secret_name] = old
    assert 'exit_code: 0' in output
    assert 'None' in output
    assert 'visible' in output
    assert 'do-not-leak' not in output

    timed_out = run_command(
        ws,
        f'"{sys.executable}" -c "import time; time.sleep(10)"',
        timeout=0.3,
        max_output_chars=200,
    )
    assert 'timed_out: true' in timed_out

    big = run_command(
        ws,
        f'"{sys.executable}" -c "print(\'x\' * 2000)"',
        timeout=5.0,
        max_output_chars=200,
    )
    assert 'omitted' in big
