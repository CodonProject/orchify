'''Command execution for the harness.

Commands run as local processes with the current user's operating-system
permissions. The workspace lock only serialises writes; it does not confine a
shell. Use OS-level sandboxing when that guarantee is required.
'''

from __future__ import annotations

import locale
import subprocess
from typing import Iterable

from orchify.harness.workspace import Workspace, WorkspaceError
from orchify.process import MINIMAL_ENV_KEYS, detach_kwargs, kill_tree, minimal_env


SAFE_ENV_KEYS = MINIMAL_ENV_KEYS + (
    'HOME', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH', 'APPDATA', 'LOCALAPPDATA',
    'COMSPEC', 'SHELL', 'TERM', 'COLORTERM', 'VIRTUAL_ENV', 'CONDA_PREFIX',
    'PYTHONIOENCODING', 'PYTHONUTF8', 'PYTHONPATH',
)

DEFAULT_COMMAND_TIMEOUT = 60.0
MAX_COMMAND_TIMEOUT = 600.0
DEFAULT_COMMAND_OUTPUT = 30000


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
    omitted = len(text) - len(text[:head]) - len(text[-tail:])
    return f'{text[:head]}\n[... {omitted} chars omitted ...]\n{text[-tail:]}'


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
    end of oversized streams are kept.
    '''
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
