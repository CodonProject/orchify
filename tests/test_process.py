"""Shared process helpers used by sandbox and command tools."""

import os
import subprocess
import sys
import time

from orchify.process import detach_kwargs, kill_tree, minimal_env


def test_detach_kwargs_are_platform_appropriate():
    kwargs = detach_kwargs()
    if os.name == 'nt':
        assert 'creationflags' in kwargs or kwargs == {}
    else:
        assert kwargs == {'start_new_session': True}


def test_minimal_env_excludes_secrets(monkeypatch):
    monkeypatch.setenv('ORCHIFY_TEST_SECRET', 'do-not-leak')
    env = minimal_env()
    assert 'ORCHIFY_TEST_SECRET' not in env
    assert 'PATH' in env
    assert all(key in (
        'PATH', 'SYSTEMROOT', 'SYSTEMDRIVE', 'WINDIR', 'TEMP', 'TMP',
        'LANG', 'LC_ALL',
    ) for key in env)


def test_kill_tree_terminates_a_running_process():
    process = subprocess.Popen(
        [sys.executable, '-c', 'import time; time.sleep(30)'],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **detach_kwargs(),
    )
    try:
        time.sleep(0.1)
        kill_tree(process)
        assert process.wait(timeout=5) is not None
    finally:
        if process.poll() is None:
            process.kill()
