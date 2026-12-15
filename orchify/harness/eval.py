'''Evaluation records for harness runs.'''

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class EvalRecord:
    '''A self-describing record of one harness run and its configuration.'''

    profile: str = ''
    profile_version: str = ''
    model: str = ''
    provider: str = ''
    parameters: Dict[str, Any] = field(default_factory=dict)
    tools: List[Dict[str, Any]] = field(default_factory=list)
    permissions: Dict[str, Any] = field(default_factory=dict)
    context: Dict[str, Any] = field(default_factory=dict)
    task: Optional[Dict[str, Any]] = None
    run_id: str = ''
    budget: Optional[Dict[str, Any]] = None
    limits: Dict[str, Any] = field(default_factory=dict)
    stop_reason: str = ''
    status: str = ''
    usage: Dict[str, Any] = field(default_factory=dict)
    cost_usd: Optional[float] = None
    verification: Optional[Dict[str, Any]] = None
    merge_verification: Optional[Dict[str, Any]] = None
    claim_counts: Dict[str, int] = field(default_factory=dict)
    evidence_count: int = 0
    conflict_count: int = 0
    artifact_count: int = 0
    provenance_complete: bool = True
    human_review: Optional[bool] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    profile_config: Dict[str, Any] = field(default_factory=dict)
    steps: int = 0
    error: str = ''

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'profile': self.profile,
            'profile_version': self.profile_version,
            'model': self.model,
            'provider': self.provider,
            'parameters': dict(self.parameters),
            'tools': [dict(item) for item in self.tools],
            'permissions': dict(self.permissions),
            'context': dict(self.context),
            'task': dict(self.task) if self.task is not None else None,
            'run_id': self.run_id,
            'budget': dict(self.budget) if self.budget is not None else None,
            'limits': dict(self.limits),
            'stop_reason': self.stop_reason,
            'status': self.status,
            'usage': dict(self.usage),
            'cost_usd': self.cost_usd,
            'verification': (
                dict(self.verification)
                if self.verification is not None
                else None
            ),
            'merge_verification': (
                dict(self.merge_verification)
                if self.merge_verification is not None
                else None
            ),
            'claim_counts': dict(self.claim_counts),
            'evidence_count': self.evidence_count,
            'conflict_count': self.conflict_count,
            'artifact_count': self.artifact_count,
            'provenance_complete': self.provenance_complete,
            'human_review': self.human_review,
            'metadata': dict(self.metadata),
            'profile_config': dict(self.profile_config),
            'steps': self.steps,
            'error': self.error,
        }
