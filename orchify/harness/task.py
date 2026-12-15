'''Task descriptors for general harness runs.'''

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, Mapping, Tuple


#: Names suggested for the five pressure dimensions.  Profiles may use their
#: own keys; these are conventions rather than an allow-list.
PRESSURE_KEYS = (
    'verification',
    'reversibility',
    'horizon',
    'environment',
    'autonomy',
)


def _text(value: Any) -> str:
    '''Convert an optional value to a stripped string.'''
    return str(value).strip() if value is not None else ''


@dataclass(frozen=True)
class TaskSpec:
    '''What one harness task is trying to achieve and how it is judged.

    Args:
        goal (str): Required natural-language objective.
        deliverable (str): Explicit output or file expected from the run.
        constraints (Tuple[str, ...]): Hard requirements that must remain true.
        acceptance (Tuple[str, ...]): Checks that define completion.
        pressure (Mapping[str, str]): Task pressure tags; profile defaults are
            merged with task overrides by the session.
        metadata (Mapping[str, Any]): Extra JSON-friendly task data.
    '''

    goal: str
    deliverable: str = ''
    constraints: Tuple[str, ...] = ()
    acceptance: Tuple[str, ...] = ()
    pressure: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        goal = _text(self.goal)
        if not goal:
            raise ValueError('TaskSpec.goal must be a non-empty string')
        constraints = tuple(
            str(item).strip() for item in (self.constraints or ()) if str(item).strip()
        )
        acceptance = tuple(
            str(item).strip() for item in (self.acceptance or ()) if str(item).strip()
        )
        pressure = {
            str(key): str(value)
            for key, value in dict(self.pressure or {}).items()
        }
        metadata = dict(self.metadata or {})
        object.__setattr__(self, 'goal', goal)
        object.__setattr__(self, 'deliverable', _text(self.deliverable))
        object.__setattr__(self, 'constraints', constraints)
        object.__setattr__(self, 'acceptance', acceptance)
        object.__setattr__(self, 'pressure', pressure)
        object.__setattr__(self, 'metadata', metadata)

    @classmethod
    def from_prompt(cls, prompt: str) -> 'TaskSpec':
        '''Create the compatibility task used for a bare ``Session.ask`` prompt.'''
        return cls(goal=prompt)

    def merged_pressure(self, defaults: Mapping[str, str]) -> 'TaskSpec':
        '''Return a copy with profile pressure defaults under task overrides.'''
        merged = {
            str(key): str(value)
            for key, value in dict(defaults or {}).items()
        }
        merged.update({str(key): str(value) for key, value in self.pressure.items()})
        return replace(self, pressure=merged)

    def pin_text(self) -> str:
        '''Return the stable text pinned into context for this task.'''
        if (
            not self.deliverable
            and not self.constraints
            and not self.acceptance
        ):
            return self.goal
        lines = [f'Task goal: {self.goal}']
        if self.deliverable:
            lines.append(f'Deliverable: {self.deliverable}')
        if self.constraints:
            lines.append('Constraints:')
            lines.extend(f'- {item}' for item in self.constraints)
        if self.acceptance:
            lines.append('Acceptance:')
            lines.extend(f'- {item}' for item in self.acceptance)
        return '\n'.join(lines)

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'goal': self.goal,
            'deliverable': self.deliverable,
            'constraints': list(self.constraints),
            'acceptance': list(self.acceptance),
            'pressure': dict(self.pressure),
            'metadata': dict(self.metadata),
        }
