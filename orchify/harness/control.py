"""Policy components shared by Session and offline controlled experiments."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ReasoningBudget:
    """Aggregate generated tokens, including reasoning as reported by the provider."""
    output_tokens: int
    answer_reserve: int = 512

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (self.output_tokens, self.answer_reserve)):
            raise ValueError('output_tokens and answer_reserve must be positive integers')
        if self.answer_reserve > self.output_tokens:
            raise ValueError('answer_reserve exceeds output_tokens')

    def remaining(self, usage):
        return max(0, self.output_tokens - usage.get('completion_tokens', 0))

    def cap(self, usage, planning=False):
        left = self.remaining(usage)
        return max(0, min(256, left - self.answer_reserve)) if planning else left


class AdaptivePlanning:
    @staticmethod
    def branches(decomposable, available, reserve, overhead=0):
        """A split must fund two useful answers and both prompt allowances."""
        if overhead < 0 or reserve <= 0 or available < 0:
            raise ValueError('invalid allocation')
        return 2 if decomposable and available >= 2 * (reserve + overhead) else 1

    @staticmethod
    def should_plan(decomposable, blocked, available, reserve):
        return (decomposable or blocked) and available >= reserve + 128


class Verification:
    """A caller-supplied deterministic parser may decline by returning None."""
    def __init__(self, normalizer=None):
        if normalizer is not None and not callable(normalizer):
            raise TypeError('answer_normalizer must be callable')
        self.normalizer = normalizer

    def normalize(self, text):
        if self.normalizer is None:
            return text
        parsed = self.normalizer(text)
        if parsed is None:
            return text
        if not isinstance(parsed, str) or not parsed.strip():
            raise ValueError('answer_normalizer must return nonempty text or None')
        return parsed


class VerificationRouting:
    @staticmethod
    def route(outcome):
        if outcome.recovery == 'pending':
            return 'wait'
        return {'format': 'reformat', 'content': 'reason', 'evidence': 'explore',
                'constraint': 'reason'}.get(outcome.issue, 'review')


class AdaptiveStopping:
    @staticmethod
    def decide(outcome, repeated, adaptive):
        if outcome.status == 'passed':
            return 'verified'
        if adaptive and outcome.recovery == 'terminal':
            return 'terminal'
        if outcome.status == 'unknown' and outcome.recovery not in ('pending','recoverable'):
            return 'inconclusive'
        if adaptive and repeated and outcome.recovery == 'unspecified':
            return 'no_progress'
        return ''


class EffortController:
    """Combine independent controls without modifying the agent's stored settings."""
    def __init__(self, policy, decomposable=False, normalizer=None, *, model='', family=''):
        self.model = model
        self.family = family
        self.policy = policy
        self.decomposable = decomposable
        self.verification = Verification(normalizer)
        self.budget: Optional[ReasoningBudget] = policy.budget
        self.route = 'initial'
        self.events = []

    def strategy(self, total, prompt_allowance):
        """Use a matched model profile, falling back to an unsplit automatic request."""
        if not self.budget or total <= prompt_allowance or prompt_allowance < 0:
            raise ValueError('a configured budget and usable allocation are required')
        profile = self.policy.capability
        if not profile or not profile.matches(self.model, self.family, total):
            return 'auto', [min(total - prompt_allowance, self.budget.output_tokens)]
        mode = 'enabled' if profile.thinking else 'disabled'
        return mode, self.allocate(total, prompt_allowance)

    def allocate(self, total, prompt_allowance):
        """Return per-branch generation ceilings for an independent search."""
        if not self.budget or total <= prompt_allowance or prompt_allowance < 0:
            raise ValueError('a configured budget and usable allocation are required')
        available = min(total, self.budget.output_tokens + prompt_allowance)
        profile = self.policy.capability
        split_ok = not profile or (profile.matches(self.model, self.family, total) and profile.split)
        n = AdaptivePlanning.branches(self.decomposable and self.policy.adaptive_planning and split_ok,
                                      available, self.budget.answer_reserve, prompt_allowance)
        return [available // n - prompt_allowance] * n

    def planning_allowed(self, usage):
        if not self.policy.adaptive_planning:
            return True
        profile=self.policy.capability
        if (profile and self.budget and profile.matches(self.model,self.family,self.budget.output_tokens)
                and not profile.split and self.route=='initial'):
            return False
        if self.route in ('wait' , 'reformat', 'reason'):
            return False
        return AdaptivePlanning.should_plan(
            self.decomposable, self.route == 'explore',
            self.budget.remaining(usage) if self.budget else float('inf'),
            self.budget.answer_reserve if self.budget else 0)

    def configure(self, request, usage, planning):
        if self.budget:
            cap = self.budget.cap(usage, planning)
            if request.get('max_tokens') is not None:
                cap = min(cap, request['max_tokens'])
            if cap <= 0:
                raise ValueError('no generation budget')
            request['max_tokens'] = cap
        profile = self.policy.capability
        matched = bool(self.policy.route_model_effort and profile and self.budget and self.route == 'initial' and not planning
                       and request.get('thinking', 'auto') == 'auto'
                       and profile.matches(request.get('model') or self.model, self.family,
                                           request.get('max_tokens')))
        if matched:
            request['thinking'] = 'enabled' if profile.thinking else 'disabled'
        if self.policy.route_verification and self.policy.route_model_effort and not planning:
            if self.route == 'reason':
                request.update(thinking='enabled', effort='high')
            elif self.route == 'reformat':
                request.update(thinking='disabled', effort='minimal')
        self.events.append(dict(calibrated=matched, route='plan' if planning else self.route,
                                thinking=request.get('thinking'), cap=request.get('max_tokens')))
