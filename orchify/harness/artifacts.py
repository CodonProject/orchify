'''Artifact storage and provenance for harness runs.

An artifact is durable data produced or collected by a tool.  The in-memory
contract is deliberately small: ``put`` stores bytes, ``get`` reads them back
and ``list`` returns the latest reference for every stored artifact.  A
reference carries a SHA-256 digest and optional :class:`Provenance` so traces
can explain where an artifact came from without keeping its full text in the
model's context.
'''

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Union

from orchify.harness.workspace import Workspace, WorkspaceError


_KIND_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]*$')


class ArtifactError(RuntimeError):
    '''Base error for artifact storage and integrity failures.'''


def _clean_filename(value: str, fallback: str) -> str:
    '''Return a single safe filename, preserving unicode letters and digits.'''
    raw = str(value or '').replace('\\', '/').rsplit('/', 1)[-1].strip()
    cleaned = ''.join(
        char if (char.isalnum() or char in '._-') else '_'
        for char in raw
    ).strip('._')
    if not cleaned or cleaned in ('.', '..'):
        return fallback
    return cleaned


@dataclass
class Provenance:
    '''Where an artifact came from.

    Attributes:
        source (str): Logical source, for example ``'fetch'`` or ``'agent'``.
        created_at (float): Unix timestamp when the artifact was stored.
        run_id (str): Harness run that produced it, when known.
        tool (str): Tool that produced it, when known.
        url (str): Source URL for fetched content.
        content_digest (str): SHA-256 of the stored bytes.
        metadata (Dict[str, Any]): Additional JSON-friendly details.
    '''

    source: str = ''
    created_at: float = field(default_factory=time.time)
    run_id: str = ''
    tool: str = ''
    url: str = ''
    content_digest: str = ''
    metadata: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'source': self.source,
            'created_at': self.created_at,
            'run_id': self.run_id,
            'tool': self.tool,
            'url': self.url,
            'content_digest': self.content_digest,
            'metadata': dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Any) -> 'Provenance':
        '''Rebuild provenance from a stored dictionary.'''
        if not isinstance(data, dict):
            return cls()
        return cls(
            source=str(data.get('source') or ''),
            created_at=float(data.get('created_at') or 0.0),
            run_id=str(data.get('run_id') or ''),
            tool=str(data.get('tool') or ''),
            url=str(data.get('url') or ''),
            content_digest=str(data.get('content_digest') or ''),
            metadata=dict(data.get('metadata') or {}),
        )


@dataclass
class ArtifactRef:
    '''Stable reference to one stored artifact.'''

    id: str
    kind: str
    digest: str = ''
    size: int = 0
    created_at: float = 0.0
    uri: str = ''
    name: str = ''
    provenance: Optional[Provenance] = None

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'id': self.id,
            'kind': self.kind,
            'digest': self.digest,
            'size': self.size,
            'created_at': self.created_at,
            'uri': self.uri,
            'name': self.name,
            'provenance': self.provenance.as_dict() if self.provenance is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Any) -> 'ArtifactRef':
        '''Rebuild a reference from a stored dictionary.'''
        if not isinstance(data, dict):
            raise ArtifactError(f'invalid artifact reference: {data!r}')
        provenance = data.get('provenance')
        return cls(
            id=str(data.get('id') or ''),
            kind=str(data.get('kind') or ''),
            digest=str(data.get('digest') or ''),
            size=int(data.get('size') or 0),
            created_at=float(data.get('created_at') or 0.0),
            uri=str(data.get('uri') or ''),
            name=str(data.get('name') or ''),
            provenance=(
                Provenance.from_dict(provenance)
                if provenance is not None
                else None
            ),
        )


class ArtifactStore(Protocol):
    '''Storage interface used by profiles, tools and verifiers.'''

    def put(
        self,
        kind: str,
        data: Union[bytes, str],
        *,
        name: str = '',
        provenance: Optional[Provenance] = None,
    ) -> ArtifactRef:
        '''Store bytes and return their reference.'''

    def get(self, ref: ArtifactRef) -> bytes:
        '''Read the bytes behind one reference.'''

    def list(self, kind: Optional[str] = None) -> List[ArtifactRef]:
        '''Return the latest reference for each artifact, optionally by kind.'''


class WorkspaceArtifactStore:
    '''File-backed artifact store confined to a :class:`Workspace`.

    Args:
        workspace (Workspace): Workspace that owns the files.
        directory (str): Workspace-relative directory for artifact files.  An
            empty string stores artifacts in ``<kind>/`` directories directly
            under the workspace root.
    '''

    def __init__(self, workspace: Workspace, *, directory: str = '.orchify/artifacts'):
        raw_directory = str(directory or '').replace('\\', '/')
        if Path(raw_directory).is_absolute() or raw_directory.startswith('/'):
            raise ValueError('artifact directory must be workspace-relative')
        parts = [part for part in raw_directory.split('/') if part and part != '.']
        if any(part == '..' for part in parts):
            raise ValueError('artifact directory must not contain ".."')
        self.workspace = workspace
        self.directory = '/'.join(parts)
        self.manifest = (
            f'{self.directory}/index.jsonl'
            if self.directory
            else '.orchify/artifacts.jsonl'
        )
        self._lock = threading.RLock()

    def _uri(self, kind: str, filename: str) -> str:
        if self.directory:
            return f'{self.directory}/{kind}/{filename}'
        return f'{kind}/{filename}'

    def _write_bytes(self, uri: str, data: bytes) -> Path:
        with self.workspace.write_lock():
            target = self.workspace.resolve(uri)
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(
                prefix='.artifact-', suffix='.tmp', dir=str(target.parent)
            )
            try:
                with os.fdopen(fd, 'wb') as handle:
                    handle.write(data)
                os.replace(temporary, target)
            except Exception:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
                raise
            return target

    def _append_manifest(self, ref: ArtifactRef) -> None:
        line = json.dumps(ref.as_dict(), ensure_ascii=False, sort_keys=True) + '\n'
        with self.workspace.write_lock():
            target = self.workspace.resolve(self.manifest)
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, 'a', encoding='utf-8') as handle:
                handle.write(line)

    def put(
        self,
        kind: str,
        data: Union[bytes, str],
        *,
        name: str = '',
        provenance: Optional[Provenance] = None,
    ) -> ArtifactRef:
        '''Store bytes and return their reference.'''
        kind_name = str(kind or '').strip()
        if not _KIND_RE.match(kind_name):
            raise ValueError(
                'artifact kind must contain only letters, digits, "_" or "-"'
            )
        raw = data.encode('utf-8') if isinstance(data, str) else bytes(data)
        artifact_id = uuid.uuid4().hex[:12]
        filename = _clean_filename(name, artifact_id) if name else artifact_id
        digest = hashlib.sha256(raw).hexdigest()
        now = time.time()
        record = provenance or Provenance(
            source='artifact', tool='artifact_store'
        )
        if not record.content_digest:
            record = replace(record, content_digest=digest)
        if not record.created_at:
            record = replace(record, created_at=now)
        ref = ArtifactRef(
            id=artifact_id,
            kind=kind_name,
            digest=digest,
            size=len(raw),
            created_at=now,
            uri=self._uri(kind_name, filename),
            name=str(name or ''),
            provenance=record,
        )
        with self._lock:
            self._write_bytes(ref.uri, raw)
            self._append_manifest(ref)
        return ref

    def get(self, ref: ArtifactRef) -> bytes:
        '''Read the bytes behind one reference and verify its digest.'''
        if not isinstance(ref, ArtifactRef):
            raise TypeError('ref must be an ArtifactRef')
        with self.workspace.read_lock():
            try:
                target = self.workspace.resolve(ref.uri)
                data = target.read_bytes()
            except (WorkspaceError, OSError) as exc:
                raise ArtifactError(f'cannot read artifact {ref.uri!r}: {exc}') from exc
        if ref.digest:
            digest = hashlib.sha256(data).hexdigest()
            if digest != ref.digest:
                raise ArtifactError(
                    f'artifact {ref.uri!r} failed its digest check'
                )
        return data

    def list(self, kind: Optional[str] = None) -> List[ArtifactRef]:
        '''Return the latest reference for every artifact, optionally by kind.'''
        with self.workspace.read_lock():
            try:
                target = self.workspace.resolve(self.manifest)
                if not target.exists():
                    return []
                lines = target.read_text(encoding='utf-8').splitlines()
            except (WorkspaceError, OSError) as exc:
                raise ArtifactError(
                    f'cannot read artifact manifest {self.manifest!r}: {exc}'
                ) from exc
        latest: Dict[str, ArtifactRef] = {}
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                ref = ArtifactRef.from_dict(json.loads(line))
            except (ValueError, TypeError, KeyError):
                continue
            if kind is not None and ref.kind != kind:
                continue
            latest[ref.uri] = ref
        return sorted(latest.values(), key=lambda item: item.created_at)

    def __repr__(self) -> str:
        return (
            f'WorkspaceArtifactStore(workspace={str(self.workspace.root)!r}, '
            f'directory={self.directory!r})'
        )
