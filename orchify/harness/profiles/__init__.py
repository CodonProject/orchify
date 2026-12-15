'''Built-in harness profiles.

A profile packages the domain-specific half of a harness session: tools,
prompt, policy, artifact backend, context choices and optional verification.
'''

from orchify.harness.profiles.coding import CodingProfile
from orchify.harness.profiles.research import ResearchProfile

__all__ = ['CodingProfile', 'ResearchProfile']
