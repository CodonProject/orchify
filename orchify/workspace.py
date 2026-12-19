'''Workspace boundaries, locking, and filesystem helpers.

The workspace keeps file tools inside one directory tree, hides VCS and
state directories, and serialises writes with commands. It is a guard against
model mistakes and prompt injection, not an operating-system sandbox: a process
launched through ``run_command`` is not confined by these checks.

This module is part of Orchify's core library and has no dependency on the
harness layer; :mod:`orchify.harness.workspace` remains as a compatibility
re-export.
'''

from __future__ import annotations

import contextlib
import fnmatch
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from orchify.policy import ALLOW, DENY, Decision


__all__ = [
    'RWLock',
    'Workspace',
    'WorkspaceError',
    'match_glob',
    'valid_relative_pattern',
]


class WorkspaceError(RuntimeError):
    '''Raised when an operation would leave the workspace or touch a protected path.'''


DEFAULT_IGNORED_DIRS = frozenset({
    '.git', '.hg', '.svn', '.venv', 'venv', 'node_modules', '__pycache__',
    '.mypy_cache', '.pytest_cache', '.ruff_cache', 'build', 'dist', '.tox',
})


def _normalise_pattern(pattern: str) -> str:
    '''Normalise slashes and reject patterns that could leave the workspace.'''
    text = str(pattern or '').replace('\\', '/').strip()
    if not text:
        raise WorkspaceError('path pattern must not be empty')
    if '\x00' in text:
        raise WorkspaceError('path pattern must not contain NUL bytes')
    if text.startswith('/') or re.match(r'^[A-Za-z]:', text):
        raise WorkspaceError(f'path pattern must be workspace-relative: {pattern!r}')
    parts = [part for part in text.split('/') if part not in ('', '.')]
    if not parts:
        raise WorkspaceError(f'path pattern is empty: {pattern!r}')
    if any(part == '..' for part in parts):
        raise WorkspaceError(f'path pattern must not contain "..": {pattern!r}')
    return '/'.join(parts)


def _path_match(parts: Sequence[str], pattern_parts: Sequence[str]) -> bool:
    '''Match path segments against a glob pattern where ``**`` spans directories.'''

    def walk(index: int, pindex: int) -> bool:
        if pindex >= len(pattern_parts):
            return index >= len(parts)
        piece = pattern_parts[pindex]
        if piece == '**':
            if walk(index, pindex + 1):
                return True
            return index < len(parts) and walk(index + 1, pindex)
        if index >= len(parts):
            return False
        return fnmatch.fnmatchcase(parts[index], piece) and walk(index + 1, pindex + 1)

    return walk(0, 0)


def match_glob(relative_path: str, pattern: str) -> bool:
    '''Whether a workspace-relative POSIX path matches a glob pattern.

    Patterns without a slash match a basename at any depth (the common meaning
    of ``*.py`` for a search). Patterns with a slash match the full relative
    path. ``**`` matches zero or more path segments.
    '''
    rel = str(relative_path or '').replace('\\', '/').strip().strip('/')
    text = str(pattern or '').replace('\\', '/').strip()
    if not rel or not text:
        return False
    if '/' not in text:
        return fnmatch.fnmatchcase(rel.rsplit('/', 1)[-1], text)
    parts = [part for part in rel.split('/') if part not in ('', '.')]
    pattern_parts = [part for part in text.split('/') if part not in ('', '.')]
    if any(part == '..' for part in pattern_parts):
        return False
    return _path_match(parts, pattern_parts)


def valid_relative_pattern(pattern: str) -> str:
    '''Return a normalised workspace-relative pattern, or raise WorkspaceError.'''
    return _normalise_pattern(pattern)


class RWLock:
    '''A writer-preferring reader/writer lock.

    Reads may run together. A write waits for readers, and new readers wait
    behind a waiting writer so a steady stream of reads cannot starve writes.
    The lock is not reentrant.
    '''

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.Lock())
        self._readers = 0
        self._writer = False
        self._waiting_writers = 0

    @contextlib.contextmanager
    def read(self) -> Iterator[None]:
        '''Acquire shared read access.'''
        with self._condition:
            while self._writer or self._waiting_writers:
                self._condition.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._condition:
                self._readers -= 1
                if self._readers == 0:
                    self._condition.notify_all()

    @contextlib.contextmanager
    def write(self) -> Iterator[None]:
        '''Acquire exclusive write access.'''
        with self._condition:
            self._waiting_writers += 1
            try:
                while self._writer or self._readers:
                    self._condition.wait()
                self._writer = True
            finally:
                self._waiting_writers -= 1
        try:
            yield
        finally:
            with self._condition:
                self._writer = False
                self._condition.notify_all()


class Workspace:
    '''One directory tree that the harness may read and modify.

    Args:
        root (Union[str, os.PathLike]): Existing directory that becomes the
            workspace root.
        state_dir (Optional[Union[str, os.PathLike]]): Harness state directory.
            When it lives inside ``root`` it is hidden from search and file
            tools may not read or write it.
        ignored_dirs (Optional[Iterable[str]]): Additional directory names to
            skip while searching.
        protected (Optional[Iterable[Union[str, os.PathLike]]]): Extra files
            or directories that file tools may not access. Relative entries
            are resolved against ``root``; absolute entries (for example the
            application's data directory) are also allowed. Matching entries
            are rejected by :meth:`resolve` and hidden from search.
        permission (Optional[Union[str, Any]]): Optional permission policy for
            file operations. A preset name (``'read_only'``,
            ``'workspace_write'`` or ``'full_access'``), a custom
            :class:`PermissionPolicy` (or any object implementing
            ``decide()`` / ``may_use()``), or ``None`` for no policy.
        permission_policy (Optional[Any]): Explicit custom policy; mutually
            exclusive with ``permission``.

    Attributes:
        root (Path): Resolved absolute workspace root.
        state_dir (Optional[Path]): Resolved state directory, when supplied.
        protected_paths (Tuple[Path, ...]): Extra protected paths.
        lock (RWLock): Reader/writer lock shared by tools and commands.
        permission (Optional[str]): Preset label, ``'custom'`` or None.
        permission_policy (Optional[Any]): Active permission policy, or None.
    '''

    def __init__(
        self,
        root: Union[str, os.PathLike] = '.',
        *,
        state_dir: Optional[Union[str, os.PathLike]] = None,
        ignored_dirs: Optional[Iterable[str]] = None,
        protected: Optional[Iterable[Union[str, os.PathLike]]] = None,
        permission: Optional[Any] = None,
        permission_policy: Optional[Any] = None,
    ) -> None:
        if permission is not None and permission_policy is not None:
            raise WorkspaceError(
                'pass either permission or permission_policy, not both'
            )
        resolved = Path(root).expanduser().resolve()
        if not resolved.is_dir():
            raise WorkspaceError(f'workspace root is not a directory: {resolved}')
        self.root = resolved
        self.state_dir = Path(state_dir).expanduser().resolve() if state_dir else None
        if self.state_dir is not None and self.state_dir == self.root:
            raise WorkspaceError('state_dir must not be the workspace root itself')
        protected_paths: List[Path] = []
        for entry in protected or ():
            candidate = Path(entry).expanduser()
            if not candidate.is_absolute():
                candidate = self.root / candidate
            resolved_entry = candidate.resolve(strict=False)
            if resolved_entry == self.root:
                raise WorkspaceError('protected path must not be the workspace root itself')
            if not self._inside(resolved_entry, self.root):
                # Paths outside the root are already unreachable by file tools.
                continue
            protected_paths.append(resolved_entry)
        self.protected_paths = tuple(protected_paths)
        self._ignored = DISTINGUISHED_IGNORED | frozenset(str(name) for name in (ignored_dirs or ()))
        self.lock = RWLock()
        self.permission: Optional[str] = None
        self.permission_policy: Optional[Any] = None
        if permission_policy is not None:
            self.set_permission_policy(permission_policy, permission='custom')
        elif permission is not None:
            if isinstance(permission, str):
                from orchify.permissions import PRESETS, preset_policy

                label = permission.strip().lower()
                if label not in PRESETS:
                    raise WorkspaceError(
                        f'unknown permission preset {permission!r}; '
                        f'expected one of {PRESETS}'
                    )
                self.set_permission_policy(
                    preset_policy(label, self), permission=label
                )
            else:
                self.set_permission_policy(permission, permission='custom')

    # -- permissions -------------------------------------------------------

    def set_permission_policy(
        self, policy: Optional[Any], *, permission: Optional[str] = None
    ) -> None:
        '''Attach or replace the optional workspace permission policy.'''
        if policy is not None:
            if not callable(getattr(policy, 'decide', None)) or not callable(
                getattr(policy, 'may_use', None)
            ):
                raise WorkspaceError(
                    'permission policy must implement decide() and may_use()'
                )
            owner = getattr(policy, 'workspace', None)
            owner_root = getattr(owner, 'root', None)
            if owner_root is not None:
                try:
                    same = Path(owner_root).resolve(strict=False) == self.root
                except OSError:
                    same = False
                if not same:
                    raise WorkspaceError(
                        'permission policy belongs to a different workspace'
                    )
        self.permission_policy = policy
        if permission is not None:
            self.permission = permission
        elif policy is None:
            self.permission = None
        elif self.permission is None:
            self.permission = 'custom'

    def decide(self, tool_name: str, args: Any = None) -> Decision:
        '''Return the permission decision for a tool call in this workspace.'''
        policy = self.permission_policy
        if policy is None:
            return Decision(ALLOW, '', None, str(tool_name))
        return policy.decide(tool_name, args)

    def may_use(self, tool_name: str) -> bool:
        '''Whether the workspace policy allows exposing ``tool_name``.'''
        policy = self.permission_policy
        if policy is None:
            return True
        return bool(policy.may_use(tool_name))

    def authorize(self, tool_name: str, args: Any = None) -> Decision:
        '''Check one tool call and raise WorkspaceError on a deny.

        ``ask`` decisions are returned unchanged; an Agent or harness layer is
        responsible for the approval flow. Only ``deny`` blocks here.
        '''
        decision = self.decide(tool_name, args)
        if getattr(decision, 'action', None) == DENY:
            raise WorkspaceError(
                getattr(decision, 'reason', '')
                or f'{tool_name} is denied by the workspace permission policy'
            )
        return decision

    # -- path checks -------------------------------------------------------

    @staticmethod
    def _inside(target: Path, root: Path) -> bool:
        '''Whether ``target`` is equal to or below ``root`` after path normalisation.'''
        try:
            a = os.path.normcase(str(root))
            b = os.path.normcase(str(target))
            return os.path.commonpath([a, b]) == a
        except ValueError:
            return False

    def _protected_reason(self, target: Path) -> str:
        '''Return a reason when ``target`` is a protected path, else ''.'''
        try:
            rel = target.relative_to(self.root)
        except ValueError:
            return 'outside workspace'
        if any(part == '.git' for part in rel.parts):
            return 'the .git directory is protected'
        if self.state_dir is not None and self.state_dir != self.root:
            try:
                self.state_dir.relative_to(self.root)
                inside_root = True
            except ValueError:
                inside_root = False
            if inside_root and self._inside(target, self.state_dir):
                return 'the harness state directory is protected'
        for guarded in self.protected_paths:
            if self._inside(target, guarded):
                return 'this path is protected'
        return ''

    def resolve(self, path: Union[str, os.PathLike] = '.') -> Path:
        '''Resolve ``path`` inside the workspace and reject escapes/protected paths.

        Relative paths are joined to the workspace root. Existing symlinks or
        junctions are resolved before checking containment. Nonexistent paths
        are resolved through their existing parent.
        '''
        if path is None:
            path = '.'
        raw = os.fspath(path)
        if not isinstance(raw, str):
            raw = str(raw)
        if '\x00' in raw:
            raise WorkspaceError('path must not contain NUL bytes')
        raw = raw.strip() or '.'
        expanded = Path(os.path.expanduser(raw))
        if not expanded.is_absolute():
            expanded = self.root / expanded
        try:
            target = expanded.resolve(strict=False)
        except OSError as exc:
            raise WorkspaceError(f'cannot resolve path {raw!r}: {exc}') from exc
        if not self._inside(target, self.root):
            raise WorkspaceError(f'path is outside the workspace: {raw!r}')
        reason = self._protected_reason(target)
        if reason:
            raise WorkspaceError(f'cannot access {raw!r}: {reason}')
        return target

    def display(self, target: Path) -> str:
        '''Return a workspace-relative POSIX path for logs and messages.'''
        try:
            return target.relative_to(self.root).as_posix()
        except ValueError:
            return str(target)

    # -- locking -----------------------------------------------------------

    @contextlib.contextmanager
    def read_lock(self) -> Iterator[None]:
        '''Context manager for shared workspace access.'''
        with self.lock.read():
            yield

    @contextlib.contextmanager
    def write_lock(self) -> Iterator[None]:
        '''Context manager for exclusive workspace access.'''
        with self.lock.write():
            yield

    # -- search helpers ----------------------------------------------------

    def _skip_dir(self, path: Path) -> bool:
        '''Whether a walk should prune this directory.'''
        if path.name in self._ignored:
            return True
        if os.path.islink(str(path)):
            return True
        if path.name == '.git':
            return True
        if self.state_dir is not None and self._inside(self.state_dir, self.root):
            if self._inside(path, self.state_dir):
                return True
        for guarded in self.protected_paths:
            if self._inside(path, guarded):
                return True
        return False

    def _safe_file(self, path: Path) -> bool:
        '''Skip symlinks, non-regular files and protected paths while searching.'''
        try:
            if path.is_symlink() or not path.is_file():
                return False
        except OSError:
            return False
        return not any(self._inside(path, guarded) for guarded in self.protected_paths)

    # -- file operations ---------------------------------------------------

    def read_text(self, path: Union[str, os.PathLike]) -> str:
        '''Read a UTF-8 text file under shared access.'''
        self.authorize('read_file', {'path': path})
        with self.read_lock():
            target = self.resolve(path)
            if not target.exists():
                raise WorkspaceError(f'file not found: {self.display(target)}')
            if target.is_dir():
                raise WorkspaceError(f'not a file: {self.display(target)}')
            try:
                return target.read_text(encoding='utf-8')
            except UnicodeDecodeError as exc:
                raise WorkspaceError(
                    f'file is not valid UTF-8 text: {self.display(target)}'
                ) from exc
            except OSError as exc:
                raise WorkspaceError(f'cannot read {self.display(target)}: {exc}') from exc

    def write_text(self, path: Union[str, os.PathLike], content: str) -> Path:
        '''Atomically write UTF-8 text, creating parent directories inside the workspace.'''
        if not isinstance(content, str):
            raise WorkspaceError('content must be a string')
        self.authorize('write_file', {'path': path})
        with self.write_lock():
            target = self.resolve(path)
            if target == self.root:
                raise WorkspaceError('cannot write to the workspace root itself')
            parent = target.parent
            try:
                parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise WorkspaceError(
                    f'cannot create parent directory for {self.display(target)}: {exc}'
                ) from exc
            self._write_atomic(target, content)
            return target

    def edit_text(
        self,
        path: Union[str, os.PathLike],
        old: str,
        new: str,
        *,
        replace_all: bool = False,
    ) -> int:
        '''Replace exact text in one file under exclusive access.

        Returns:
            int: Number of replacements made (one unless ``replace_all`` is true).
        '''
        if not isinstance(old, str) or not isinstance(new, str):
            raise WorkspaceError('old and new must be strings')
        if old == '':
            raise WorkspaceError('old text must not be empty')
        self.authorize('edit_file', {'path': path})
        with self.write_lock():
            target = self.resolve(path)
            if not target.exists():
                raise WorkspaceError(f'file not found: {self.display(target)}')
            if target.is_dir():
                raise WorkspaceError(f'not a file: {self.display(target)}')
            try:
                with open(target, 'r', encoding='utf-8', newline='') as handle:
                    original = handle.read()
            except UnicodeDecodeError as exc:
                raise WorkspaceError(
                    f'file is not valid UTF-8 text: {self.display(target)}'
                ) from exc
            except OSError as exc:
                raise WorkspaceError(f'cannot read {self.display(target)}: {exc}') from exc
            count = original.count(old)
            if count == 0:
                raise WorkspaceError(
                    f'old text was not found in {self.display(target)}'
                )
            if count > 1 and not replace_all:
                raise WorkspaceError(
                    f'old text occurs {count} times in {self.display(target)}; '
                    'pass replace_all=true to replace every occurrence'
                )
            updated = original.replace(old, new) if replace_all else original.replace(old, new, 1)
            self._write_atomic(target, updated)
            return count if replace_all else 1

    def _write_atomic(self, target: Path, content: str) -> None:
        '''Write ``content`` to ``target`` via a temporary file and os.replace.'''
        parent = target.parent
        fd, temporary = tempfile.mkstemp(prefix='.orchify-', suffix='.tmp', dir=str(parent))
        try:
            with os.fdopen(fd, 'w', encoding='utf-8', newline='') as handle:
                handle.write(content)
            os.replace(temporary, target)
        except OSError as exc:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise WorkspaceError(f'cannot write {self.display(target)}: {exc}') from exc

    # -- search ------------------------------------------------------------

    def glob(self, pattern: str, *, limit: int = 200) -> Tuple[List[str], bool]:
        '''Find workspace-relative files whose path matches ``pattern``.

        Returns:
            Tuple[List[str], bool]: Sorted matches and whether more were omitted.
        '''
        pattern = valid_relative_pattern(pattern)
        self.authorize('glob')
        limit = max(1, int(limit))
        matches: List[str] = []
        with self.read_lock():
            for directory, dirnames, filenames in os.walk(str(self.root), topdown=True, followlinks=False):
                base = Path(directory)
                dirnames[:] = sorted(
                    name for name in dirnames if not self._skip_dir(base / name)
                )
                for name in sorted(filenames):
                    file_path = base / name
                    if not self._safe_file(file_path):
                        continue
                    relative = file_path.relative_to(self.root).as_posix()
                    if match_glob(relative, pattern):
                        matches.append(relative)
                        if len(matches) > limit:
                            break
                if len(matches) > limit:
                    break
        matches.sort()
        return matches[:limit], len(matches) > limit

    def grep(
        self,
        pattern: str,
        *,
        path: Optional[str] = None,
        include: Optional[str] = None,
        limit: int = 100,
        max_line_chars: int = 400,
    ) -> Tuple[List[str], bool]:
        '''Search UTF-8 text files for a regular expression.

        Searches ``path`` (a file or directory) inside the workspace. Symlinks
        and ignored directories are skipped. Returns root-relative
        ``path:line: text`` entries.
        '''
        self.authorize('grep', {'path': path if path is not None else '.'})
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise WorkspaceError(f'invalid regular expression: {exc}') from exc
        include_pattern = None
        if include:
            include_pattern = valid_relative_pattern(include)
        limit = max(1, int(limit))
        results: List[str] = []
        truncated = False
        with self.read_lock():
            base = self.resolve(path or '.')
            if not base.exists():
                raise WorkspaceError(f'path not found: {self.display(base)}')
            files: List[Path]
            if base.is_file():
                files = [base]
            else:
                files = []
                for directory, dirnames, filenames in os.walk(str(base), topdown=True, followlinks=False):
                    current = Path(directory)
                    dirnames[:] = sorted(
                        name for name in dirnames if not self._skip_dir(current / name)
                    )
                    for name in sorted(filenames):
                        candidate = current / name
                        if self._safe_file(candidate):
                            files.append(candidate)
            for file_path in files:
                relative = file_path.relative_to(self.root).as_posix()
                if include_pattern and not match_glob(relative, include_pattern):
                    continue
                try:
                    with open(file_path, 'r', encoding='utf-8', errors='replace') as handle:
                        for line_number, line in enumerate(handle, 1):
                            if regex.search(line):
                                results.append(
                                    f'{relative}:{line_number}: '
                                    f'{line.rstrip()[:max_line_chars]}'
                                )
                                if len(results) >= limit:
                                    truncated = True
                                    break
                except OSError:
                    continue
                if truncated:
                    break
        return results, truncated


DISTINGUISHED_IGNORED = DEFAULT_IGNORED_DIRS
