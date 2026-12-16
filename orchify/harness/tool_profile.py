"""Tool exposure is a request hint. Session authorization and budgets still apply."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolProfile:
    model: str
    family: str
    limit: int
    names: tuple
    focused: bool
    pairs: int = 0

    def __post_init__(self):
        if not self.model or not self.family or type(self.limit) is not int or self.limit < 0:
            raise ValueError('invalid profile scope')
        if not isinstance(self.names, tuple) or not all(isinstance(n,str) and n for n in self.names):
            raise ValueError('expected tuple of tool names')
        if type(self.focused) is not bool:
            raise ValueError('invalid strategy')

    @classmethod
    def calibrate(cls, model, family, limit, names, trials, minimum=4):
        """Paired (case, focused, strict success, wasted requests, total tokens)."""
        groups = {False:{}, True:{}}
        for case, focus, success, wasted, tokens in trials:
            if (not case or type(focus) is not bool or type(success) is not bool
                    or type(wasted) is not int or wasted < 0 or type(tokens) is not int
                    or tokens <= 0 or case in groups[focus]):
                raise ValueError('invalid or duplicate calibration trial')
            groups[focus][case] = (int(success), -wasted, -tokens)
        keys = groups[True].keys() & groups[False].keys()
        if minimum < 1 or len(keys) < minimum:
            raise ValueError('insufficient paired trials')
        def rank(focus):
            return tuple(map(sum,zip(*(groups[focus][k] for k in keys))))
        return cls(model,family,limit,names,rank(True)>rank(False),len(keys))

    def select(self, offered, model, family, budget):
        if (not self.focused or budget is None or
                (model,family,budget.limit) != (self.model,self.family,self.limit)):
            return offered
        return [t for t in offered or [] if t.get('function',t).get('name') in self.names] or None
