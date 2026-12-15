'''Process helpers shared by the Python sandbox and command tools.

These are small, dependency-free building blocks for running a child process
in its own group, killing that whole group on timeout, and giving a child a
minimal environment without API keys or other host secrets.

The helpers are process isolation, not a security boundary: a child can still
read the filesystem and talk to the network.
'''

from __future__ import annotations

import os
import signal
import subprocess
from typing import Any, Dict, Iterable


#: Environment keys a child may need to import modules, launch binaries, and
#: resolve temporary directories. Everything else (API keys, tokens, user
#: configuration) stays out of the child environment.
MINIMAL_ENV_KEYS = (
    'PATH', 'SYSTEMROOT', 'SYSTEMDRIVE', 'WINDIR', 'TEMP', 'TMP',
    'LANG', 'LC_ALL',
)


def detach_kwargs() -> Dict[str, Any]:
    '''Return ``Popen`` kwargs that put the child in its own process group.

    On Windows that means a new process group, which ``taskkill /T`` can reap.
    On POSIX the child starts a new session, so a kill can target its group.
    '''
    if os.name == 'nt':
        flags = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
        return {'creationflags': flags} if flags else {}
    return {'start_new_session': True}


def kill_tree(process: subprocess.Popen) -> None:
    '''Kill a child process and every process it spawned.

    Failures are swallowed: callers use this on timeout paths where the child
    may already have exited. A final ``process.kill()`` is attempted when the
    group cannot be addressed.
    '''
    if process.poll() is not None:
        return
    if os.name == 'nt' and getattr(process, 'pid', None):
        try:
            subprocess.run(
                ['taskkill', '/F', '/T', '/PID', str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            return
        except Exception:
            pass
        try:
            process.kill()
        except Exception:
            pass
        return
    killpg = getattr(os, 'killpg', None)
    getpgid = getattr(os, 'getpgid', None)
    signal_kill = getattr(signal, 'SIGKILL', signal.SIGTERM)
    try:
        if killpg is None or getpgid is None:
            process.kill()
        else:
            killpg(getpgid(process.pid), signal_kill)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


def minimal_env(keys: Iterable[str] = MINIMAL_ENV_KEYS) -> Dict[str, str]:
    '''Return a copy of only the selected host environment variables.'''
    env: Dict[str, str] = {}
    for key in keys:
        value = os.environ.get(key)
        if value:
            env[key] = value
    return env
