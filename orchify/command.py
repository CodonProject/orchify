'''Command execution component for Orchify.

Commands run as local processes with the current user's operating-system
permissions. The workspace lock only serialises writes; it does not confine a
shell. Use OS-level sandboxing when that guarantee is required.

The module provides:

* :func:`run_command` — synchronous command execution used by the harness.
* :class:`CommandExecutor` — a reusable component that also owns background
  command jobs (start / wait / status / list / stop).
* :func:`command_env` — the restricted environment handed to child processes.
'''

from __future__ import annotations

import codecs
import locale
import os
import subprocess
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional

from orchify.process import MINIMAL_ENV_KEYS, detach_kwargs, kill_tree, minimal_env
from orchify.tool_catalog import COMMAND_TOOL_NAMES
from orchify.workspace import Workspace, WorkspaceError


SAFE_ENV_KEYS = MINIMAL_ENV_KEYS + (
    'HOME', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH', 'APPDATA', 'LOCALAPPDATA',
    'COMSPEC', 'SHELL', 'TERM', 'COLORTERM', 'VIRTUAL_ENV', 'CONDA_PREFIX',
    'PYTHONIOENCODING', 'PYTHONUTF8', 'PYTHONPATH',
)

DEFAULT_COMMAND_TIMEOUT = 60.0
MAX_COMMAND_TIMEOUT = 600.0
DEFAULT_COMMAND_OUTPUT = 30000

_BUFFER_LIMIT = 200000
_STDOUT_TAIL = 8000
_STDERR_TAIL = 4000


def _decode_output(data: bytes) -> str:
    '''Decode child output, preferring UTF-8 and falling back to the locale.'''
    if not data:
        return ''
    try:
        return data.decode('utf-8')
    except UnicodeDecodeError:
        encoding = locale.getpreferredencoding(False) or 'utf-8'
        return data.decode(encoding, errors='replace')


def _clip(text: str, limit: int) -> str:
    '''Keep both ends of an oversized output stream with an omission marker.'''
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    omitted = len(text) - head - tail
    return f'{text[:head]}\n[... {omitted} chars omitted ...]\n{text[-tail:]}'


def _command_tail(text: str, limit: int) -> str:
    '''Keep the end of a background command stream.'''
    text = str(text or '')
    return text if len(text) <= limit else "…[earlier output omitted]…\n" + text[-limit:]


def command_env(extra_env: dict = None) -> dict:
    '''Build the environment passed to a command.

    Host secrets are excluded: only the explicit allowlist and values supplied
    through ``extra_env`` reach the child. ``PATH`` and platform essentials
    remain so interpreters and build tools can start.
    '''
    env = minimal_env(SAFE_ENV_KEYS)
    env.setdefault('PYTHONIOENCODING', 'utf-8')
    env.setdefault('PYTHONUTF8', '1')
    if extra_env:
        for key, value in extra_env.items():
            if value is not None:
                env[str(key)] = str(value)
    return env


def _execute_sync(
    workspace: Workspace,
    command: str,
    *,
    timeout: float = DEFAULT_COMMAND_TIMEOUT,
    max_output_chars: int = DEFAULT_COMMAND_OUTPUT,
    extra_env: dict = None,
) -> str:
    '''Run a command synchronously under the workspace write lock.'''
    text = str(command or '').strip()
    if not text:
        raise WorkspaceError('command must not be empty')
    try:
        limit = float(timeout)
    except (TypeError, ValueError):
        raise WorkspaceError(f'invalid command timeout: {timeout!r}')
    if limit <= 0:
        raise WorkspaceError('command timeout must be positive')
    limit = min(limit, MAX_COMMAND_TIMEOUT)
    max_output = max(200, int(max_output_chars))
    env = command_env(extra_env)

    with workspace.write_lock():
        try:
            process = subprocess.Popen(
                text,
                shell=True,
                cwd=str(workspace.root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                **detach_kwargs(),
            )
        except OSError as exc:
            raise WorkspaceError(f'cannot start command: {exc}') from exc
        timed_out = False
        try:
            stdout_data, stderr_data = process.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_tree(process)
            try:
                stdout_data, stderr_data = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except OSError:
                    pass
                stdout_data, stderr_data = b'', b''
        exit_code = process.returncode
    stdout = _clip(_decode_output(stdout_data), max_output // 2)
    stderr = _clip(_decode_output(stderr_data), max_output // 2)
    lines = [f'exit_code: {exit_code}']
    if timed_out:
        lines.append(f'timed_out: true (after {limit:g}s)')
    if stdout:
        lines.append('stdout:\n' + stdout)
    if stderr:
        lines.append('stderr:\n' + stderr)
    if not stdout and not stderr:
        lines.append('(no output)')
    return '\n'.join(lines)


def run_command(
    workspace: Workspace,
    command: str,
    *,
    timeout: float = DEFAULT_COMMAND_TIMEOUT,
    max_output_chars: int = DEFAULT_COMMAND_OUTPUT,
    extra_env: dict = None,
) -> str:
    '''Run a shell command in the workspace and return exit status and output.

    The whole call holds the workspace write lock (reads and other writes wait),
    the process runs in its own process group, and a timeout kills the whole
    tree. stdout and stderr are bounded independently; both the beginning and
    end of oversized streams are kept. A workspace permission policy, when
    present, must allow ``run_command``.
    '''
    workspace.authorize('run_command', {'command': str(command or '')})
    return _execute_sync(
        workspace,
        command,
        timeout=timeout,
        max_output_chars=max_output_chars,
        extra_env=extra_env,
    )


class CommandJob:
    '''One background shell process with incrementally buffered stdout/stderr.'''

    def __init__(
        self,
        job_id: str,
        command: str,
        workspace: Workspace,
        *,
        extra_env: dict = None,
    ) -> None:
        self.id = job_id
        self.command = command
        self.workspace = workspace
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.stopped = False
        self.finished = threading.Event()
        self._stdout: deque = deque()
        self._stderr: deque = deque()
        self._stdout_len = 0
        self._stderr_len = 0
        env = command_env(extra_env)
        try:
            self.process = subprocess.Popen(
                command,
                shell=True,
                cwd=str(workspace.root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                **detach_kwargs(),
            )
        except OSError as exc:
            raise WorkspaceError(f'cannot start command: {exc}') from exc
        self.readers = [
            threading.Thread(
                target=self._drain, args=(self.process.stdout, True), daemon=True
            ),
            threading.Thread(
                target=self._drain, args=(self.process.stderr, False), daemon=True
            ),
        ]
        for reader in self.readers:
            reader.start()
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()

    def _append(self, is_stdout: bool, text: str) -> None:
        if not text:
            return
        with self.lock:
            chunks = self._stdout if is_stdout else self._stderr
            length = self._stdout_len if is_stdout else self._stderr_len
            chunks.append(text)
            length += len(text)
            while length > _BUFFER_LIMIT:
                first = chunks[0]
                overflow = length - _BUFFER_LIMIT
                if len(first) <= overflow:
                    chunks.popleft()
                    length -= len(first)
                else:
                    chunks[0] = first[overflow:]
                    length -= overflow
            if is_stdout:
                self._stdout_len = length
            else:
                self._stderr_len = length

    def _drain(self, stream, is_stdout):
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        try:
            fileno = stream.fileno()
            while True:
                # os.read returns whatever is available instead of waiting for
                # a newline, so progress output is visible while a job runs.
                chunk = os.read(fileno, 4096)
                if not chunk:
                    break
                self._append(is_stdout, decoder.decode(chunk))
        except (OSError, ValueError):
            pass
        finally:
            try:
                self._append(is_stdout, decoder.decode(b'', final=True))
            except Exception:
                pass
            try:
                stream.close()
            except OSError:
                pass

    def _monitor(self) -> None:
        try:
            self.process.wait()
        finally:
            for reader in self.readers:
                reader.join(timeout=1.0)
            self.finished.set()

    def stop(self) -> None:
        if self.process.poll() is None:
            self.stopped = True
            try:
                kill_tree(self.process)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass

    def join(self, timeout: float = 2.0) -> None:
        '''Wait briefly for the process and output readers to finish.'''
        try:
            self.process.wait(timeout=timeout)
        except Exception:
            pass
        for reader in self.readers:
            reader.join(timeout=timeout)

    def status(self) -> Dict[str, Any]:
        code = self.process.poll()
        if code is not None:
            for reader in self.readers:
                reader.join(timeout=0.5)
        with self.lock:
            stdout = ''.join(self._stdout)
            stderr = ''.join(self._stderr)
        return {
            'id': self.id,
            'command': self.command[:300],
            'state': 'stopped' if self.stopped else ('running' if code is None else 'exited'),
            'exit_code': code,
            'elapsed_seconds': round(time.monotonic() - self.started, 2),
            'stdout': _command_tail(stdout, _STDOUT_TAIL),
            'stderr': _command_tail(stderr, _STDERR_TAIL),
        }


class CommandExecutor:
    '''Run commands and manage background command jobs for one workspace.

    Attributes:
        workspace (Workspace): Workspace whose root is the working directory
            and whose optional permission policy gates every command tool.
        timeout (float): Default timeout for synchronous :meth:`run`.
        max_output_chars (int): Character budget for synchronous output.
        extra_env (dict): Extra environment entries merged into the safe env.
    '''

    def __init__(
        self,
        workspace,
        *,
        timeout: float = DEFAULT_COMMAND_TIMEOUT,
        max_output_chars: int = DEFAULT_COMMAND_OUTPUT,
        extra_env: Optional[dict] = None,
        max_jobs: Optional[int] = 200,
    ) -> None:
        self.workspace = (
            workspace if isinstance(workspace, Workspace) else Workspace(workspace)
        )
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self.extra_env = dict(extra_env or {})
        self.max_jobs = max_jobs
        self._lock = threading.RLock()
        self._jobs: Dict[str, CommandJob] = {}
        self._seq = 0
        self._closed = False

    def _check_open(self) -> None:
        if self._closed:
            raise WorkspaceError('command executor is closed')

    def _require(self, job_id: str) -> CommandJob:
        key = str(job_id or '').strip()
        job = self._jobs.get(key)
        if job is None:
            raise KeyError(key)
        return job

    def _prune_locked(self) -> None:
        if not self.max_jobs or len(self._jobs) < self.max_jobs:
            return
        for job_id, job in list(self._jobs.items()):
            if len(self._jobs) < self.max_jobs:
                break
            if job.process.poll() is not None:
                self._jobs.pop(job_id, None)
        if len(self._jobs) >= self.max_jobs:
            raise WorkspaceError(
                f'background command limit reached ({self.max_jobs}); '
                'stop a running command first'
            )

    def run(
        self,
        command: str,
        *,
        timeout: Optional[float] = None,
        extra_env: Optional[dict] = None,
    ) -> str:
        '''Run a command synchronously and return the legacy text report.'''
        self._check_open()
        text = str(command or '')
        self.workspace.authorize('run_command', {'command': text})
        return _execute_sync(
            self.workspace,
            text,
            timeout=self.timeout if timeout is None else timeout,
            max_output_chars=self.max_output_chars,
            extra_env=self.extra_env if extra_env is None else extra_env,
        )

    def start(self, command: str) -> CommandJob:
        '''Start a background command and return its job.'''
        text = str(command or '').strip()
        if not text:
            raise WorkspaceError('command must not be empty')
        self.workspace.authorize('start_command', {'command': text})
        with self._lock:
            self._check_open()
            self._prune_locked()
            self._seq += 1
            job_id = f'cmd-{self._seq}'
            job = CommandJob(job_id, text, self.workspace, extra_env=self.extra_env)
            self._jobs[job_id] = job
            return job

    def get(self, job_id: str) -> CommandJob:
        '''Return a background job by id, raising KeyError when unknown.'''
        return self._require(job_id)

    def wait(
        self,
        job_id: str,
        timeout: float = 60.0,
        *,
        cancel: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        '''Wait for a background command, returning its status snapshot.'''
        self.workspace.authorize('wait_command', {'process_id': str(job_id)})
        job = self._require(job_id)
        try:
            limit = float(timeout)
        except (TypeError, ValueError):
            raise WorkspaceError('timeout must be a number')
        limit = max(0.05, min(limit, 600.0))
        deadline = time.monotonic() + limit
        while True:
            if job.finished.is_set() or self._closed:
                break
            if cancel is not None and cancel.is_set():
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            job.finished.wait(min(remaining, 0.1))
        return job.status()

    def status(self, job_id: str = '') -> Any:
        '''Return one job status, or a list of all statuses for an empty id.'''
        key = str(job_id or '').strip()
        self.workspace.authorize(
            'command_status',
            {'process_id': key} if key else {},
        )
        if key:
            return self._require(key).status()
        with self._lock:
            jobs = list(self._jobs.values())
        return [job.status() for job in jobs]

    def list(self) -> List[Dict[str, Any]]:
        '''Return status snapshots for every known background command.'''
        return self.status('')

    def stop(self, job_id: str) -> Dict[str, Any]:
        '''Stop one background command and its children.'''
        self.workspace.authorize('stop_command', {'process_id': str(job_id)})
        job = self._require(job_id)
        job.stop()
        return job.status()

    def _stop_jobs(self, jobs: List[CommandJob], *, wait: bool) -> None:
        for job in jobs:
            try:
                job.stop()
            except Exception:
                pass
        if wait:
            for job in jobs:
                try:
                    job.join()
                except Exception:
                    pass

    def stop_all(self, *, wait: bool = False) -> None:
        '''Stop every background command without removing its status record.'''
        with self._lock:
            jobs = list(self._jobs.values())
        self._stop_jobs(jobs, wait=wait)

    def close(self) -> None:
        '''Stop all jobs, clear records and mark this executor closed.'''
        with self._lock:
            jobs = list(self._jobs.values())
            self._closed = True
            self._jobs.clear()
        self._stop_jobs(jobs, wait=True)

    def __enter__(self) -> 'CommandExecutor':
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = [
    'COMMAND_TOOL_NAMES',
    'CommandExecutor',
    'CommandJob',
    'DEFAULT_COMMAND_OUTPUT',
    'DEFAULT_COMMAND_TIMEOUT',
    'MAX_COMMAND_TIMEOUT',
    'SAFE_ENV_KEYS',
    'command_env',
    'run_command',
]
