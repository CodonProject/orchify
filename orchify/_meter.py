"""Per-request instrumentation shared by transports and session middleware."""
from contextvars import ContextVar

current_meter = ContextVar('orchify_current_meter', default=None)


class EffortLimit(Exception):
    """Stop before sending a request that would exceed its run allowance."""


def note_retry():
    meter = current_meter.get()
    if meter is not None:
        meter.retry()
