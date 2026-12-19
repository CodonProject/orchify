"""Structured multi-file patching for the harness.

The patch format mirrors a compact apply_patch syntax::

    *** Begin Patch
    *** Add File: path/to/new.py
    +line
    *** Update File: path/to/existing.py
    *** Move to: path/to/renamed.py
    @@ optional context anchor
     context line
    -removed line
    +added line
    *** Delete File: path/to/old.py
    *** End Patch

The whole patch is parsed and every hunk is matched against an in-memory view
of the workspace before any file is written. A syntax or matching error rejects
the entire patch without touching disk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from orchify.workspace import Workspace, WorkspaceError

BEGIN = '*** Begin Patch'
END = '*** End Patch'
END_OF_FILE = '*** End of File'


@dataclass
class Hunk:
    anchor: str = ''
    lines: List[Tuple[str, str]] = field(default_factory=list)
    end_of_file: bool = False

    def old_lines(self) -> List[str]:
        return [text for op, text in self.lines if op in (' ', '-')]

    def new_lines(self) -> List[str]:
        return [text for op, text in self.lines if op in (' ', '+')]


@dataclass
class Operation:
    kind: str  # add | update | delete
    path: str
    hunks: List[Hunk] = field(default_factory=list)
    move_to: Optional[str] = None
    add_lines: List[str] = field(default_factory=list)


def _directive(line: str) -> Optional[str]:
    if line.startswith('*** Add File:'):
        return 'add'
    if line.startswith('*** Update File:'):
        return 'update'
    if line.startswith('*** Delete File:'):
        return 'delete'
    if line.startswith('*** Move to:'):
        return 'move'
    if line == END_OF_FILE:
        return 'eof'
    return None


def parse_patch(text: str) -> List[Operation]:
    """Parse patch text into operations, raising WorkspaceError on bad syntax."""
    if not isinstance(text, str):
        raise WorkspaceError('patch must be a string')
    raw = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')
    start = next((i for i, line in enumerate(raw) if line.strip() == BEGIN), None)
    if start is None:
        raise WorkspaceError(f'patch must start with {BEGIN}')
    end = next(
        (i for i in range(len(raw) - 1, start, -1) if raw[i].strip() == END),
        None,
    )
    if end is None:
        raise WorkspaceError(f'patch is missing {END}')
    lines = raw[start + 1:end]
    operations: List[Operation] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        kind = _directive(line)
        if kind in ('add', 'update', 'delete'):
            path = line.split(':', 1)[1].strip()
            if not path:
                raise WorkspaceError(f'{line.strip()} requires a path')
            if kind == 'add':
                i += 1
                added: List[str] = []
                while i < len(lines) and _directive(lines[i]) is None:
                    item = lines[i]
                    if item.startswith('+'):
                        added.append(item[1:])
                    elif item == '':
                        added.append('')
                    else:
                        raise WorkspaceError(
                            f"Add File lines must start with '+': {item!r}"
                        )
                    i += 1
                operations.append(Operation('add', path, add_lines=added))
            elif kind == 'delete':
                operations.append(Operation('delete', path))
                i += 1
            else:
                i += 1
                move_to = None
                if i < len(lines) and _directive(lines[i]) == 'move':
                    move_to = lines[i].split(':', 1)[1].strip()
                    if not move_to:
                        raise WorkspaceError('Move to requires a path')
                    i += 1
                hunks: List[Hunk] = []
                current: Optional[Hunk] = None
                while i < len(lines) and _directive(lines[i]) is None:
                    item = lines[i]
                    if item.startswith('@@'):
                        current = Hunk(anchor=item[2:].strip())
                        hunks.append(current)
                        i += 1
                        continue
                    if current is not None and current.end_of_file:
                        raise WorkspaceError(
                            f'no lines are allowed after {END_OF_FILE}'
                        )
                    if item.startswith(' '):
                        op, content = ' ', item[1:]
                    elif item.startswith('+'):
                        op, content = '+', item[1:]
                    elif item.startswith('-'):
                        op, content = '-', item[1:]
                    elif item == '':
                        op, content = ' ', ''
                    else:
                        raise WorkspaceError(
                            'Update File lines must start with space, +, - or @@: '
                            f'{item!r}'
                        )
                    if current is None:
                        current = Hunk()
                        hunks.append(current)
                    current.lines.append((op, content))
                    i += 1
                if i < len(lines) and _directive(lines[i]) == 'eof':
                    if current is None:
                        current = Hunk()
                        hunks.append(current)
                    current.end_of_file = True
                    i += 1
                if not hunks and not move_to:
                    raise WorkspaceError(
                        f'Update File requires a hunk or Move to: {path}'
                    )
                operations.append(
                    Operation('update', path, hunks=hunks, move_to=move_to)
                )
        else:
            raise WorkspaceError(f'unknown patch directive: {line!r}')
    if not operations:
        raise WorkspaceError('patch contains no file operations')
    return operations


def _read_text(path: Path, workspace: Workspace) -> str:
    try:
        with open(path, 'r', encoding='utf-8', newline='') as handle:
            return handle.read()
    except UnicodeDecodeError as exc:
        raise WorkspaceError(
            f'file is not valid UTF-8 text: {workspace.display(path)}'
        ) from exc
    except OSError as exc:
        raise WorkspaceError(
            f'cannot read {workspace.display(path)}: {exc}'
        ) from exc


def _find_matches(lines: List[str], old: List[str], start: int) -> List[int]:
    if not old:
        return []
    size = len(old)
    first = old[0]
    matches: List[int] = []
    for index in range(start, len(lines) - size + 1):
        if lines[index] == first and lines[index:index + size] == old:
            matches.append(index)
    return matches


def _apply_hunks(
    lines: List[str], hunks: List[Hunk], label: str
) -> List[str]:
    cursor = 0
    for hunk in hunks:
        old = hunk.old_lines()
        new = hunk.new_lines()
        if hunk.end_of_file:
            if not old:
                lines = lines + new
                cursor = len(lines)
                continue
            start = len(lines) - len(old)
            if start < cursor or start < 0 or lines[start:] != old:
                raise WorkspaceError(
                    f'{END_OF_FILE} hunk does not match the end of {label}'
                )
            lines = lines[:start] + new
            cursor = start + len(new)
            continue
        if not old:
            raise WorkspaceError(
                f'hunk in {label} has no context or removed lines; '
                'add context around the change'
            )
        matches = _find_matches(lines, old, cursor)
        if hunk.anchor:
            anchored: List[int] = []
            for match in matches:
                for index in range(cursor, match + 1):
                    if hunk.anchor in lines[index]:
                        anchored.append(match)
                        break
            if anchored:
                matches = anchored
        if not matches:
            raise WorkspaceError(
                f'hunk did not match {label}: {old[0]!r}'
            )
        if len(matches) > 1:
            raise WorkspaceError(
                f'hunk matched {len(matches)} locations in {label}; '
                'add more context to make it unique'
            )
        start = matches[0]
        lines = lines[:start] + new + lines[start + len(old):]
        cursor = start + len(new)
    return lines


def _add_content(lines: List[str]) -> str:
    if not lines:
        return ''
    return '\n'.join(lines) + '\n'


def apply_patch(workspace: Workspace, text: str) -> str:
    """Validate and apply a structured patch; return a short change summary."""
    workspace.authorize('apply_patch', {'patch': text})
    operations = parse_patch(text)
    summary: List[str] = []
    with workspace.write_lock():
        virtual: Dict[Path, Optional[str]] = {}

        def current(target: Path) -> Optional[str]:
            if target in virtual:
                return virtual[target]
            if target.exists():
                if target.is_dir():
                    raise WorkspaceError(
                        f'not a file: {workspace.display(target)}'
                    )
                return _read_text(target, workspace)
            return None

        def display(path: Path) -> str:
            return workspace.display(path)

        mutations: List[Tuple[str, Path, Optional[str]]] = []
        for op in operations:
            source = workspace.resolve(op.path)
            if op.kind == 'add':
                if current(source) is not None:
                    raise WorkspaceError(
                        f'Add File: {display(source)} already exists; '
                        'use Update File instead'
                    )
                content = _add_content(op.add_lines)
                virtual[source] = content
                mutations.append(('write', source, content))
                summary.append('A ' + display(source))
                continue
            if op.kind == 'delete':
                if current(source) is None:
                    raise WorkspaceError(
                        f'Delete File: {display(source)} does not exist'
                    )
                virtual[source] = None
                mutations.append(('delete', source, None))
                summary.append('D ' + display(source))
                continue
            existing = current(source)
            if existing is None:
                raise WorkspaceError(
                    f'Update File: {display(source)} does not exist'
                )
            newline = '\r\n' if '\r\n' in existing else '\n'
            ends_newline = existing.endswith(('\n', '\r'))
            updated = _apply_hunks(
                existing.splitlines(), op.hunks, display(source)
            )
            content = newline.join(updated)
            if updated and ends_newline:
                content += newline
            destination = source
            if op.move_to:
                destination = workspace.resolve(op.move_to)
                if destination != source:
                    if current(destination) is not None:
                        raise WorkspaceError(
                            f'Move to: {display(destination)} already exists'
                        )
                    virtual[source] = None
                    virtual[destination] = content
                    mutations.append(('write', destination, content))
                    mutations.append(('delete', source, None))
                    summary.append(
                        'R ' + display(source) + ' -> ' + display(destination)
                    )
                    continue
            virtual[source] = content
            mutations.append(('write', source, content))
            summary.append('M ' + display(source))

        for kind, target, content in mutations:
            if kind == 'write':
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise WorkspaceError(
                        f'cannot create parent directory for {display(target)}: {exc}'
                    ) from exc
                workspace._write_atomic(target, content or '')
            else:
                try:
                    target.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise WorkspaceError(
                        f'cannot delete {display(target)}: {exc}'
                    ) from exc
    return 'Success. Updated the following files:\n' + '\n'.join(summary)


def patch_paths(text: str) -> List[str]:
    """Return file paths named by a patch, for diff tracking and summaries."""
    paths: List[str] = []
    for line in str(text or '').splitlines():
        match = re.match(
            r'^\*\*\* (?:Add|Update|Delete) File:\s*(.+?)\s*$', line
        )
        if not match:
            match = re.match(r'^\*\*\* Move to:\s*(.+?)\s*$', line)
        if match and match.group(1) not in paths:
            paths.append(match.group(1))
    return paths


__all__ = ['apply_patch', 'parse_patch', 'patch_paths', 'Operation', 'Hunk']
