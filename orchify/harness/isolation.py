'''Isolated-workspace snapshots, copies and serial merge for harness workers.

Isolation is an in-process, workspace-level mechanism: write workers get a
copy of the workspace, their file changes are reported as ``changed_paths``,
and the Team merges them only when the original files have not moved since
the worker started.  It is not an OS sandbox: a worker that is granted
``full_access`` can still execute commands that touch paths outside the copy.
Only file changes visible through the copied workspace are merged.
'''

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

from orchify.harness.workspace import Workspace


class IsolationError(RuntimeError):
    '''Raised when an isolated workspace cannot be created or inspected.'''


class MergeConflict(IsolationError):
    '''Raised when the original workspace changed a worker-touched path.'''

    def __init__(self, paths: Iterable[str], message: str = '') -> None:
        self.paths = sorted(set(paths))
        if not message:
            message = (
                'the workspace changed since the worker started: '
                + ', '.join(self.paths)
            )
        super().__init__(message)


def _extra_ignored() -> Set[str]:
    '''Directory names excluded from isolation copies and snapshots.'''
    return {'.orchify'}


def _ignored_for(workspace: Workspace) -> Set[str]:
    return set(getattr(workspace, '_ignored', ())) | _extra_ignored()


def _state_relative(workspace: Workspace) -> Optional[str]:
    '''Return the workspace-relative state directory, if it is inside the root.'''
    state_dir = workspace.state_dir
    if state_dir is None:
        return None
    try:
        return state_dir.relative_to(workspace.root).as_posix()
    except ValueError:
        return None


def _is_below(relative: str, prefix: str) -> bool:
    return relative == prefix or relative.startswith(prefix + '/')


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_workspace(workspace: Workspace) -> Dict[str, str]:
    '''Return relative path → SHA-256 for regular files in ``workspace``.

    Ignored directories, symlinks, special files and the workspace state
    directory are skipped.  The result contains no content and is suitable
    for a three-way merge against a worker snapshot.
    '''
    root = workspace.root
    ignored = _ignored_for(workspace)
    state_rel = _state_relative(workspace)
    files: Dict[str, str] = {}
    try:
        for current, dirnames, filenames in os.walk(
            str(root), topdown=True, followlinks=False
        ):
            current_path = Path(current)
            kept: List[str] = []
            for name in dirnames:
                child = current_path / name
                rel = child.relative_to(root).as_posix()
                if name in ignored or child.is_symlink():
                    continue
                if state_rel is not None and _is_below(rel, state_rel):
                    continue
                kept.append(name)
            dirnames[:] = kept
            for name in filenames:
                child = current_path / name
                if name == '.git' or child.is_symlink() or not child.is_file():
                    continue
                rel = child.relative_to(root).as_posix()
                if state_rel is not None and _is_below(rel, state_rel):
                    continue
                files[rel] = _hash_file(child)
    except OSError as exc:
        raise IsolationError(f'could not snapshot workspace: {exc}') from exc
    return files


def copy_isolated_workspace(
    source: Workspace,
    destination: Path,
) -> Workspace:
    '''Copy ``source`` into a fresh isolated workspace at ``destination``.

    The destination must not already exist.  The new workspace has its own
    ``.orchify`` state directory and ignores the source's ignored directories.
    '''
    dest = Path(destination).expanduser().resolve()
    source_root = source.root
    if dest == source_root:
        raise IsolationError('isolated workspace must not reuse the source root')
    try:
        dest.relative_to(source_root)
    except ValueError:
        pass
    else:
        raise IsolationError('isolated workspace must be outside the source root')
    if dest.exists():
        raise IsolationError(f'isolated workspace already exists: {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    ignored = _ignored_for(source)
    state_rel = _state_relative(source)

    def ignore(directory: str, names: Iterable[str]) -> Set[str]:
        current = Path(directory)
        skipped: Set[str] = set()
        for name in names:
            child = current / name
            if name == '.git':
                skipped.add(name)
                continue
            if child.is_symlink():
                skipped.add(name)
                continue
            if child.is_dir() and name in ignored:
                skipped.add(name)
                continue
            if state_rel is not None:
                rel = child.relative_to(source_root).as_posix()
                if _is_below(rel, state_rel):
                    skipped.add(name)
        return skipped

    try:
        shutil.copytree(
            str(source_root),
            str(dest),
            symlinks=False,
            ignore=ignore,
            copy_function=shutil.copy2,
        )
        return Workspace(
            str(dest),
            state_dir=str(dest / '.orchify'),
            ignored_dirs=tuple(ignored),
        )
    except OSError as exc:
        raise IsolationError(f'could not copy workspace: {exc}') from exc


def _run_git(root: Path, args: Sequence[str], *, timeout: float = 60.0):
    env = dict(os.environ)
    env.setdefault('GIT_TERMINAL_PROMPT', '0')
    try:
        return subprocess.run(
            ['git', '-C', str(root), *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except FileNotFoundError as exc:
        raise IsolationError(
            'git executable not found; worktree isolation is unavailable'
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise IsolationError(
            f'git command timed out: {" ".join(args)}'
        ) from exc


def worktree_isolated_workspace(
    source: Workspace,
    destination: Path,
) -> Workspace:
    '''Create a detached git worktree mirroring the current workspace files.

    The worktree starts from ``HEAD`` and is then overlaid with the source
    workspace's regular files, including uncommitted changes.  It therefore
    matches the snapshot used for merging while still giving the worker a real
    git worktree.  The source workspace must be the root of a git repository.
    The mirror ignores untracked/ignored directories, symlinks and the
    workspace state directory, just like :func:`copy_isolated_workspace`.
    Call :func:`remove_worktree_isolated_workspace` when done.
    '''
    dest = Path(destination).expanduser().resolve()
    source_root = source.root
    if dest == source_root:
        raise IsolationError('isolated workspace must not reuse the source root')
    try:
        dest.relative_to(source_root)
    except ValueError:
        pass
    else:
        raise IsolationError('isolated workspace must be outside the source root')
    if dest.exists():
        raise IsolationError(f'isolated workspace already exists: {dest}')
    top = _run_git(source_root, ('rev-parse', '--show-toplevel'))
    if top.returncode != 0:
        raise IsolationError('worktree isolation requires a git repository')
    try:
        top_root = Path(top.stdout.strip()).resolve()
    except OSError as exc:
        raise IsolationError(f'could not resolve git repository root: {exc}') from exc
    if os.path.normcase(str(top_root)) != os.path.normcase(str(source_root)):
        raise IsolationError(
            'worktree isolation requires the workspace root to be the git '
            'repository root'
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    added = _run_git(
        source_root,
        ('worktree', 'add', '--detach', '--quiet', str(dest), 'HEAD'),
    )
    if added.returncode != 0:
        detail = added.stderr.strip() or added.stdout.strip()
        raise IsolationError(f'could not create git worktree: {detail}')
    try:
        ignored = _ignored_for(source)
        source_files = snapshot_workspace(source)
        for relative in source_files:
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(str(source_root / relative), str(target))
            except OSError as exc:
                raise IsolationError(
                    f'could not copy {relative} into worktree: {exc}'
                ) from exc
        # HEAD may contain tracked files that the source workspace has deleted.
        for current, dirnames, filenames in os.walk(
            str(dest), topdown=True, followlinks=False
        ):
            current_path = Path(current)
            kept: List[str] = []
            for name in dirnames:
                child = current_path / name
                if name in ignored or name == '.git' or child.is_symlink():
                    continue
                kept.append(name)
            dirnames[:] = kept
            for name in filenames:
                if name == '.git':
                    continue
                child = current_path / name
                if child.is_symlink() or not child.is_file():
                    continue
                relative = child.relative_to(dest).as_posix()
                if relative not in source_files:
                    try:
                        child.unlink()
                    except OSError as exc:
                        raise IsolationError(
                            f'could not prepare worktree file {relative}: {exc}'
                        ) from exc
        return Workspace(
            str(dest),
            state_dir=str(dest / '.orchify'),
            ignored_dirs=tuple(ignored),
        )
    except Exception:
        try:
            remove_worktree_isolated_workspace(source, dest)
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
        raise


def remove_worktree_isolated_workspace(
    source: Workspace,
    destination: Path,
) -> None:
    '''Remove a worker worktree and prune git's worktree metadata.'''
    dest = Path(destination)
    result = _run_git(source.root, ('worktree', 'remove', '--force', str(dest)))
    if result.returncode != 0:
        shutil.rmtree(dest, ignore_errors=True)
    _run_git(source.root, ('worktree', 'prune'))


def changed_paths(
    baseline: Dict[str, str],
    worker_files: Dict[str, str],
) -> List[str]:
    '''Return the sorted paths added, removed or changed by a worker.'''
    paths = set(baseline) | set(worker_files)
    return sorted(
        path for path in paths
        if baseline.get(path) != worker_files.get(path)
    )


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(
        prefix='.orchify-merge-', dir=str(target.parent)
    )
    try:
        with os.fdopen(handle, 'wb') as stream:
            stream.write(data)
        os.replace(temp, str(target))
    except Exception:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


def merge_isolated_workspace(
    workspace: Workspace,
    baseline: Dict[str, str],
    worker_workspace: Workspace,
) -> List[str]:
    '''Merge a worker's file changes into ``workspace``, or fail without changes.

    Every path touched by the worker must still match ``baseline`` in the
    original workspace.  Any mismatch is reported as :class:`MergeConflict`
    before the first write.  Writes are serialised by the workspace write lock
    and rolled back on failure.
    '''
    with workspace.write_lock():
        current = snapshot_workspace(workspace)
        worker_files = snapshot_workspace(worker_workspace)
        paths = changed_paths(baseline, worker_files)
        conflicts = [
            path for path in paths
            if current.get(path) != baseline.get(path)
        ]
        if conflicts:
            raise MergeConflict(conflicts)
        if not paths:
            return []
        backups: Dict[str, Optional[bytes]] = {}
        try:
            for relative in paths:
                target = workspace.resolve(relative)
                backups[relative] = (
                    target.read_bytes() if target.is_file() else None
                )
            for relative in paths:
                target = workspace.resolve(relative)
                worker_path = worker_workspace.root / relative
                if relative in worker_files:
                    data = worker_path.read_bytes()
                    _atomic_write_bytes(target, data)
                elif target.is_file():
                    target.unlink()
        except Exception as exc:
            rollback_errors: List[str] = []
            for relative, original in backups.items():
                try:
                    target = workspace.resolve(relative)
                    if original is None:
                        if target.is_file():
                            target.unlink()
                    else:
                        _atomic_write_bytes(target, original)
                except Exception as rollback_exc:
                    rollback_errors.append(f'{relative}: {rollback_exc}')
            detail = str(exc)
            if rollback_errors:
                detail += '; rollback failures: ' + '; '.join(rollback_errors)
            raise IsolationError(f'could not merge isolated workspace: {detail}') from exc
        return paths


__all__ = [
    'IsolationError',
    'MergeConflict',
    'changed_paths',
    'copy_isolated_workspace',
    'merge_isolated_workspace',
    'remove_worktree_isolated_workspace',
    'snapshot_workspace',
    'worktree_isolated_workspace',
]
