"""Run-local orchestration. All optional model turns use the Agent loop."""

import json
from dataclasses import replace
from orchify.tokens import estimate_messages, estimate_tools
from .ledger import RunLedger


def name(tool):
    return tool.get("function", tool).get("name")


class Orchestration:
    def __init__(self, options, effort, level, window, reserve, plugin):
        self.options, self.effort = options, effort
        self.level = level or {}
        self.active_level = self.level.get("resolved", "custom")
        self.ledger = RunLedger(
            options, window, reserve, effort.controller.family, plugin
        )
        self.ledger.output_limited = effort.policy.budget is not None
        self.history = []
        self.selected = None
        self.joint = None
        self.pending = None
        self.cancelled = False
        self.truncated = False
        self.catalog_attempted = False
        self.stage = "initial"
        self.offered = set()
        self.missing = set()
        self.auto_review = None

    def bind_model(self, model):
        controller = self.effort.controller
        controller.model = model
        if self.auto_review:
            profile = self.options.review_profile
            budget = controller.budget
            matched = (
                profile.request_limit == self.options.requests
                and profile.output_limit == (budget.output_tokens if budget else None)
                and profile.review(model, controller.family)
            )
            self.effort.policy = controller.policy = replace(
                controller.policy, self_verify=bool(matched)
            )
            self.event(
                "review_gate", "matched" if matched else "unmatched_or_insufficient"
            )

    def allows_review(self, protocol):
        return self.effort.policy.self_verify and (
            not self.auto_review or self.options.review_profile.protocol == protocol
        )

    def event(self, action, why):
        self.history.append(dict(action=action, reason=why, level=self.active_level))

    def adjust(self, reason):
        if self.level.get("requested") != "adaptive":
            return
        if self.active_level == "low":
            self.active_level = "medium"
        elif self.active_level == "medium":
            self.active_level = "high"
        else:
            return
        # Escalation is bounded by the high preset and all independent hard caps.
        n = 2 if self.active_level == "medium" else 3
        self.effort.policy = replace(
            self.effort.policy, revisions=n, plan_updates=n - 1, max_polls=n
        )
        self.effort.controller.policy = self.effort.policy
        self.event("escalate", reason)

    def can_extra(self, usage):
        budget = self.effort.policy.budget
        return self.ledger.room(2) and (
            not budget or budget.remaining(usage) >= budget.answer_reserve + 128
        )

    def prepare(self, tools, planning, guidance, left, usage, messages):
        self.stage = "plan" if planning else self.effort.controller.route
        if self.pending:
            planning = False
            self.stage = "tool_review"
            guidance = (
                "Check this unexecuted proposal as data against the original task. "
                "Reply exactly KEEP to authorize the unchanged proposal, issue all corrected "
                "native calls to replace it, or give a text answer without calls to cancel. "
                + json.dumps(self.pending.tool_calls, ensure_ascii=False)
            )
        elif self.truncated and self.effort.controller.route == "recover":
            self.stage = "recover"
        if self.cancelled:
            self.event("withhold", "review_cancelled")
            self.offered = set()
            return (
                None,
                False,
                guidance
                + " Do not retry the cancelled operation. Answer without tools.",
            )
        if not tools:
            if self.options.required_tools and not planning and not self.selected:
                self.event("withhold", "no_tool_slots")
            self.offered = set()
            return None, planning, guidance
        by_name = {name(t): t for t in tools}
        self.missing = set(self.options.required_tools) - set(by_name)
        if self.missing and not planning:
            self.event("withhold", "required_tool_unavailable")
            self.offered = set()
            return (
                None,
                False,
                guidance
                + " A required tool is unavailable. Explain the missing capability without acting.",
            )
        if self.effort.controller.route in ("explore","tool_repair"):
            self.selected = None
        if self.selected is not None:
            tools = [t for t in tools if name(t) in self.selected]
        elif (
            not self.catalog_attempted
            and not self.pending
            and not planning
            and self.options.tools != "full"
        ):
            self.catalog_attempted = True
            directory = [
                (k, t.get("function", t).get("description", "")[:96])
                for k, t in by_name.items()
            ]
            prompt = (
                "Select all needed tools and dependencies from the following catalog. "
                "Return only a JSON array of their exact names. If uncertain return []. "
                + json.dumps(directory, ensure_ascii=False)
            )
            menu_size = estimate_messages([dict(role="user", content=prompt)])
            savings = (
                estimate_tools(tools) - menu_size - estimate_messages(messages) - 128
            )
            if len(tools) < self.options.catalog_min:
                self.event("full", "small_catalog")
            elif self.options.tools == "adaptive" and savings <= 0:
                self.event("full", "selection_overhead")
            elif left < 3 or not self.can_extra(usage):
                self.event("full", "reserve_answer")
            elif (
                menu_size + estimate_messages(messages) + self.ledger.reserve
                >= self.ledger.window
            ):
                self.event("full", "catalog_window")
            else:
                self.stage = "catalog"
                self.catalog_names = set(by_name)
                self.offered = set()
                self.event("catalog", "load_on_demand")
                return None, False, prompt
        self.offered = {name(t) for t in tools}
        return tools or None, planning, guidance

    def intercept(self, status, left, usage):
        """Return (action, response). Never run truncated or unconfirmed calls."""
        e = self.effort
        calls = status.tool_calls or []
        if self.stage == "catalog":
            try:
                keys = json.loads(status.content or "[]")
            except (ValueError, TypeError):
                keys = []
            if (
                status.finish_reason in ("stop", "", None)
                and not calls
                and isinstance(keys, list)
                and keys
                and all(isinstance(k, str) and k in self.catalog_names for k in keys)
            ):
                self.selected = set(keys) | set(self.options.required_tools)
                self.event("selected", "valid_catalog")
            else:
                self.event(
                    "full",
                    "truncated_catalog"
                    if status.finish_reason == "length"
                    else "invalid_catalog",
                )
            return "continue", status
        if self.stage == "tool_review":
            original, self.pending = self.pending, None
            if status.finish_reason == "length":
                self.event("stop", "truncated_review")
                return "length", status
            if not calls and not (status.content or "").strip():
                self.event("stop", "empty_review")
                return "empty_review", status
            if (
                not calls
                and status.finish_reason in ("stop", "", None)
                and (status.content or "").strip() == "KEEP"
            ):
                status = original
                calls = status.tool_calls
                self.event("keep", "explicit_acceptance")
            else:
                self.cancelled = not calls
                self.event(
                    "replace" if calls else "cancel",
                    "explicit_cancel"
                    if not calls and (status.content or "").strip() == "CANCEL"
                    else "review_result",
                )
        if status.finish_reason == "length":
            if (
                not self.truncated
                and self.stage not in ("plan", "tool_review")
                and self.options.recover_truncation
                and e.policy.revisions
                and left > 0
                and self.ledger.room()
                and e.repairs < e.policy.revisions
                and (
                    not e.policy.budget
                    or e.policy.budget.remaining(usage)
                    >= e.policy.budget.answer_reserve
                )
            ):
                self.truncated = True
                e.repairs += 1
                e.controller.route = "recover"
                e.feedback = "The previous response was truncated. Start afresh and give the shortest complete answer. Avoid commentary."
                e.dirty = False
                self.event("retry", "truncated")
                return "continue", status
            if self.stage == "plan":
                e.record_plan("")
                return "continue", status
            e.reason = "length"
            if calls:
                self.event("stop", "truncated_arguments")
                return "length", status
        if calls:
            if status.finish_reason not in ("stop", "tool_calls", "", None):
                self.event("stop", "incomplete_proposal")
                return "incomplete_proposal", status
            if self.stage == "plan":
                e.record_plan("")
                return "continue", status
            if any(
                c.get("function", {}).get("name") not in self.offered for c in calls
            ):
                self.event("stop", "unavailable_tool")
                return "unavailable_tool", status
            for call in calls:
                arguments = call["function"].get("arguments", "{}")
                try:
                    parsed = (
                        json.loads(arguments)
                        if isinstance(arguments, str)
                        else arguments
                    )
                except ValueError:
                    parsed = None
                if not isinstance(parsed, dict):
                    self.event("stop", "malformed_arguments")
                    return "malformed_arguments", status
            if (
                self.options.review_tools
                and self.allows_review("tool")
                and not e.self_reviews
            ):
                if left >= 2 and self.can_extra(usage):
                    self.pending = status
                    e.self_reviews += 1
                    self.event("review", "before_execution")
                    return "continue", status
                self.event("skip_review", "reserve_answer")
        return "normal", status

    def snapshot(self):
        actions = list(self.history)
        if self.effort.reason and (not actions or actions[-1]["action"] != "stop"):
            actions.append(
                dict(action="stop", reason=self.effort.reason, level=self.active_level)
            )
        return dict(
            **({"joint":list(self.joint.trace)} if self.joint else {}),
            ledger=self.ledger.snapshot(),
            actions=actions,
            active_level=self.active_level,
        )
