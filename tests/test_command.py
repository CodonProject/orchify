import sys
import threading
import time

import pytest

from orchify import Workspace
from orchify.command import CommandExecutor, run_command
from orchify.workspace import WorkspaceError


def _workspace(tmp_path, **options):
    root = tmp_path / 'repo'
    root.mkdir(parents=True, exist_ok=True)
    return root, Workspace(root, **options)


def _python(script):
    return f'"{sys.executable}" -c "{script}"'


def test_sync_command_reports_output_and_workspace_permission(tmp_path):
    _, ws = _workspace(tmp_path)
    output = CommandExecutor(ws).run(_python("print('hello')"))
    assert 'exit_code: 0' in output
    assert 'hello' in output

    read_only = Workspace(tmp_path / 'repo', permission='read_only')
    with pytest.raises(WorkspaceError):
        CommandExecutor(read_only).run('echo hi')
    with pytest.raises(WorkspaceError):
        CommandExecutor(Workspace(tmp_path / 'repo', permission='workspace_write')).run(
            'echo hi'
        )
    with pytest.raises(WorkspaceError):
        CommandExecutor(read_only).start('echo hi')

    full = CommandExecutor(Workspace(tmp_path / 'repo', permission='full_access'))
    assert 'exit_code: 0' in full.run(_python("print('ok')"))
    assert 'exit_code: 0' in run_command(
        full.workspace, _python("print('direct')")
    )


def test_background_jobs_wait_status_stop_and_cancel(tmp_path):
    _, ws = _workspace(tmp_path)
    executor = CommandExecutor(ws)
    first = executor.start(
        _python("import time; print('bg-first', flush=True); time.sleep(0.4); print('bg-second', flush=True)")
    )
    assert first.id == 'cmd-1'
    status = executor.wait(first.id, 20)
    assert status['state'] == 'exited'
    assert status['exit_code'] == 0
    assert 'bg-first' in status['stdout']
    assert 'bg-second' in status['stdout']
    assert executor.status(first.id)['id'] == 'cmd-1'
    assert [item['id'] for item in executor.list()] == ['cmd-1']

    sleeper = executor.start(_python("import time; time.sleep(30)"))
    cancel = threading.Event()
    cancel.set()
    quick = executor.wait(sleeper.id, 5, cancel=cancel)
    assert quick['state'] == 'running'
    stopped = executor.stop(sleeper.id)
    assert stopped['state'] == 'stopped'

    third = executor.start(_python("import time; time.sleep(30)"))
    executor.close()
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and third.process.poll() is None:
        time.sleep(0.05)
    assert third.process.poll() is not None
    with pytest.raises(WorkspaceError):
        executor.start(_python("print('after close')"))
    with pytest.raises(KeyError):
        executor.status(third.id)
    assert executor.status('') == []


def test_background_jobs_respect_permission_and_unknown_ids(tmp_path):
    _, ws = _workspace(tmp_path, permission='read_only')
    executor = CommandExecutor(ws)
    with pytest.raises(WorkspaceError):
        executor.start(_python("print('blocked')"))
    with pytest.raises(WorkspaceError):
        executor.wait('missing', 0.1)

    _, full = _workspace(tmp_path / 'full', permission='full_access')
    full_executor = CommandExecutor(full)
    with pytest.raises(KeyError):
        full_executor.wait('missing', 0.1)
    with pytest.raises(KeyError):
        full_executor.status('missing')
    job = full_executor.start(_python("import time; time.sleep(30)"))
    assert full_executor.stop(job.id)['state'] == 'stopped'
    full_executor.close()


def test_background_partial_output_is_visible_before_exit(tmp_path):
    _, ws = _workspace(tmp_path)
    executor = CommandExecutor(ws)
    job = executor.start(
        _python(
            "import sys, time; sys.stdout.write('partial-line'); "
            "sys.stdout.flush(); time.sleep(5)"
        )
    )
    deadline = time.monotonic() + 5
    status = None
    while time.monotonic() < deadline:
        status = executor.wait(job.id, 0.2)
        if 'partial-line' in status['stdout']:
            break
    assert status is not None
    assert 'partial-line' in status['stdout']
    assert status['state'] == 'running'
    executor.close()


def test_finished_jobs_are_pruned_at_max_jobs(tmp_path):
    _, ws = _workspace(tmp_path)
    executor = CommandExecutor(ws, max_jobs=2)
    first = executor.start(_python("print('one')"))
    executor.wait(first.id, 10)
    second = executor.start(_python("print('two')"))
    executor.wait(second.id, 10)
    third = executor.start(_python("print('three')"))
    executor.wait(third.id, 10)
    assert [item['id'] for item in executor.list()] == ['cmd-2', 'cmd-3']
    executor.close()
