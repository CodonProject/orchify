"""Select a strategy only from paired evidence for the requested model and task."""
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Trial:
    case: str
    thinking: bool
    split: bool
    valid: bool
    correct: bool
    tokens: int
    truncated: bool = False


@dataclass(frozen=True)
class CapabilityProfile:
    model: str
    family: str
    ceiling: int
    samples: int
    thinking: bool
    split: bool
    successes: int
    valid: int
    truncations: int
    mean_tokens: float

    @classmethod
    def calibrate(cls, model: str, family: str, ceiling: int,
                  trials: Iterable[Trial], min_samples=4):
        if not model or not family or ceiling <= 0 or min_samples < 1:
            raise ValueError('invalid calibration scope')
        groups = {}
        for row in trials:
            if not row.case or not 0 < row.tokens <= ceiling or (row.correct and not row.valid):
                raise ValueError('inconsistent calibration record')
            group = groups.setdefault((row.thinking,row.split), {})
            if row.case in group:
                raise ValueError('duplicate case in arm')
            group[row.case] = row
        if len(groups) < 2:
            raise ValueError('at least two strategies required')
        cases = set.intersection(*(set(g) for g in groups.values()))
        if len(cases) < min_samples:
            raise ValueError('too few paired calibration cases')
        candidates = []
        for (thinking,split), group in groups.items():
            rows = [group[k] for k in cases]
            candidates.append(cls(model,family,ceiling,len(rows),thinking,split,
                                  sum(x.correct for x in rows),sum(x.valid for x in rows),
                                  sum(x.truncated for x in rows),
                                  sum(x.tokens for x in rows)/len(rows)))
        return min(candidates, key=lambda p: (-p.successes, p.truncations, -p.valid,
                                              p.mean_tokens, p.split, p.thinking))

    def matches(self, model, family, ceiling):
        return (self.model, self.family, self.ceiling) == (model, family, ceiling)
