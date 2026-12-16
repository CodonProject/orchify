"""Composable controls shared by run-local Session effort policies."""

from dataclasses import dataclass, replace
from typing import Optional
from .capability import CapabilityProfile
from .joint import JointPolicy
from .control import ReasoningBudget
from .proposals import ReviewBenefit, StabilityProfile
from .tool_profile import ToolProfile


@dataclass(frozen=True)
class HarnessOptions:
    """Optional components. A per-ask instance replaces the session options."""

    budget: Optional[ReasoningBudget] = None
    requests: Optional[int] = None
    prompt: str = "minimal"
    stable_prefix: bool = False
    context: str = "session"
    record_tool: str = ""
    record_mode: str = "revision"
    tools: str = "full"
    catalog_min: int = 30
    required_tools: tuple = ()
    tool_profile: Optional[ToolProfile] = None
    capability: Optional[CapabilityProfile] = None
    review_profile: Optional[object] = None
    review_tools: bool = False
    recover_truncation: bool = True
    skills: tuple = ()
    joint: Optional[JointPolicy] = None

    def __post_init__(self):
        if self.requests is not None and (
            type(self.requests) is not int or self.requests < 1
        ):
            raise ValueError("requests must be a positive integer")
        if type(self.catalog_min) is not int or self.catalog_min < 2:
            raise ValueError("catalog_min must be at least two")
        for name, choices in [
            ("prompt", ("minimal", "structured", "protocol", "adaptive")),
            ("context", ("session", "fixed", "adaptive")),
            ("tools", ("full", "progressive", "adaptive")),
            ("record_mode", ("arrival", "revision", "query", "multi")),
        ]:
            if getattr(self, name) not in choices:
                raise ValueError("invalid " + name)
        for name, kind in [
            ("joint", JointPolicy),
            ("budget", ReasoningBudget),
            ("tool_profile", ToolProfile),
            ("capability", CapabilityProfile),
            ("review_profile", (ReviewBenefit, StabilityProfile)),
        ]:
            value = getattr(self, name)
            if value is not None and not isinstance(value, kind):
                raise TypeError("invalid " + name)
        if any(
            type(v) is not bool
            for v in (self.stable_prefix, self.review_tools, self.recover_truncation)
        ):
            raise TypeError("expected boolean switches")
        if not isinstance(self.required_tools, tuple) or not all(
            isinstance(k, str) and k for k in self.required_tools
        ):
            raise TypeError("required_tools must be a tuple of names")
        if not isinstance(self.skills, tuple) or not all(
            isinstance(s, Skill) for s in self.skills
        ):
            raise TypeError("skills must be a tuple of Skill instances")
        if len({s.name for s in self.skills}) != len(self.skills):
            raise ValueError("duplicate skill")

    def compose(self, policy):
        if self.joint:
            policy=replace(policy,route_model_effort=False)
        return replace(
            policy,
            **{
                k: getattr(self, k)
                for k in ("budget", "tool_profile", "capability")
                if getattr(self, k) is not None
            },
        )


@dataclass(frozen=True)
class Skill:
    """Trusted, application-supplied instructions. No file discovery or execution."""

    name: str
    family: str
    instructions: str

    def __post_init__(self):
        if not all(
            isinstance(s, str) and s.strip()
            for s in (self.name, self.family, self.instructions)
        ):
            raise ValueError("skills need a name, task family and instructions")
