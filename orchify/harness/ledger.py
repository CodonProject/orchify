"""A request ledger scoped to one ask. No credentials or message bodies."""

import copy
import time
from orchify._meter import EffortLimit, current_meter
from orchify.plugins.compaction import CompactionError
from orchify.tokens import estimate_messages, estimate_tools
from .request_policy import RequestPolicy, digest


class RunLedger:
    def __init__(self, options, window, reserve, family, plugin):
        self.joint = None
        self.options = options
        self.window = window
        self.reserve = reserve
        self.family = family
        self.plugin = plugin
        self.entries = []
        self.previous = 0
        self.attempts = 0
        self.active = None
        self.loaded = [s for s in options.skills if s.family == family]
        self.last_hit = None
        self.output_limited = False
        self.in_summary = False
        self.summary_usage = {}

    def settle_summaries(self, usage):
        for key, value in self.summary_usage.items():
            usage[key] += value
        self.summary_usage.clear()

    def room(self, count=1):
        return (
            self.options.requests is None
            or self.attempts + count <= self.options.requests
        )

    def begin(self, stage):
        if not self.room():
            raise EffortLimit("request_budget")
        self.attempts += 1
        self.active = dict(
            stage=stage,
            requests_left=None
            if self.options.requests is None
            else self.options.requests - self.attempts,
            status="interrupted",
            read=None,
            write=None,
            start=time.monotonic(),
        )
        self.entries.append(self.active)

    def close(self):
        if self.active is not None:
            self.active["seconds"] = round(
                time.monotonic() - self.active.pop("start"), 5
            )
            self.active = None

    def retry(self):
        self.active["status"] = "transport_error"
        self.close()
        self.begin("retry")

    def layout(self, kwargs, stage):
        data = dict(kwargs)
        messages = list(data["messages"])
        if self.loaded:
            extra = "\n".join(s.instructions for s in self.loaded)
            if (
                messages
                and messages[0]["role"] == "system"
                and isinstance(messages[0]["content"], str)
            ):
                messages[0] = dict(
                    messages[0], content=messages[0]["content"] + "\n" + extra
                )
            else:
                messages.insert(0, dict(role="system", content=extra))
        data["messages"] = messages
        prompt = self.options.prompt
        if prompt == "adaptive":
            prompt = (
                "protocol"
                if stage == "reformat"
                else ("structured" if stage in ("reason", "explore") else "minimal")
            )
        if stage in ("catalog", "plan", "tool_review"):
            prompt = "minimal"
        policy = RequestPolicy(
            max(self.window, 2),
            1,
            prompt=prompt,
            stable=self.options.stable_prefix,
            record_tool=self.options.record_tool,
            record_mode=self.options.record_mode,
        )
        data, projection = policy.layout(data)
        self.active.update(
            prompt=prompt,
            projection=projection,
            tools_hash=digest(data.get("tools")),
            tools=len(data.get("tools") or []),
        )
        return data

    async def compact(self, plugin, kwargs):
        """Use one plugin, with request-specific soft target and hard output reserve."""
        mode = self.options.context
        local = copy.copy(plugin)
        if mode != "session":
            local.reserve_tokens = max(
                plugin.reserve_tokens, kwargs.get("max_tokens") or 0
            )
        schema = estimate_tools(kwargs.get("tools"))
        hard = local.budget - schema
        size = estimate_messages(kwargs["messages"])
        if hard <= 0:
            raise EffortLimit("context_budget")
        growth = max(0, size - self.previous) if self.previous else 0
        self.previous = size
        margin = 0
        if mode == "fixed":
            margin = hard // 5
        elif mode == "adaptive":
            margin = min(hard // 3, growth)
            if self.last_hit and self.last_hit >= 0.5:
                margin //= 2
        if mode != "session":
            local.target_tokens = max(1, int(hard * 0.6))
            local.max_prompt_tokens -= margin
        # External summarizers may have private billing. Do not launch unmetered
        # nested work when a hard run allowance is active.
        if local.summarizer is not None and (
            self.options.requests or self.output_limited
        ):
            local.summarizer = None
            self.active["summary_skip"] = "unmetered_under_limit"
        try:
            try:
                res = await local.acompact(
                    kwargs["messages"], kwargs.get("tools"), kwargs.get("run_id") or ""
                )
            except CompactionError:
                if not margin:
                    raise
                local.max_prompt_tokens += margin
                res = await local.acompact(
                    kwargs["messages"], kwargs.get("tools"), kwargs.get("run_id") or ""
                )
        except CompactionError as exc:
            raise EffortLimit("context_budget") from exc
        plugin._record(res)
        if res.changed:
            kwargs["messages"] = res.messages
            if (
                self.active.get("stage") == "initial"
                and not self.loaded
                and not self.options.record_tool
                and self.active.get("prompt") == "minimal"
            ):
                plugin._maybe_persist(kwargs.get("run_id"), res)
        self.active.update(
            before=res.before,
            after=res.after,
            stages=res.stages,
            summarized=res.summarized,
            window_limit=hard,
            margin=margin,
        )
        if (res.summarized or res.summary_fallback) and not any(
            e["stage"] == "summary"
            for e in self.entries[self.entries.index(self.active) :]
        ):
            self.entries.append(
                dict(
                    stage="summary",
                    status="complete" if res.summarized else "fallback",
                    input=None,
                    output=None,
                    read=None,
                    write=None,
                )
            )

    async def summary(self, llm, **kwargs):
        parent = self.active
        self.in_summary = True
        try:
            self.begin("summary")
            async for response in llm.request(**kwargs):
                if response.is_final:
                    f = response.final_status
                    for key in (
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                        "prompt_cache_hit_tokens",
                        "prompt_cache_miss_tokens",
                    ):
                        self.summary_usage[key] = self.summary_usage.get(key, 0) + (
                            getattr(f, key, 0) or 0
                        )
                    self.active.update(
                        status=f.finish_reason or "complete",
                        input=f.prompt_tokens,
                        output=f.completion_tokens,
                        read=f.cache_read_tokens,
                        write=f.cache_write_tokens,
                    )
                yield response
        finally:
            if self.active is not parent:
                self.close()
            self.active = parent
            self.in_summary = False

    async def stream(self, llm, stage, **kwargs):
        self.begin(stage)
        token = current_meter.set(self)
        try:
            data = self.layout(kwargs, stage)
            self.active["output_cap"] = data.get("max_tokens")
            if not self.plugin and self.options.context != "session":
                if (
                    estimate_messages(data["messages"])
                    + estimate_tools(data.get("tools"))
                    + max(self.reserve, data.get("max_tokens") or 0)
                    > self.window
                ):
                    raise EffortLimit("context_budget")
            async for response in llm.request(**data):
                if response.is_final:
                    f = response.final_status
                    self.active.update(
                        status=f.finish_reason or "complete",
                        input=f.prompt_tokens,
                        output=f.completion_tokens,
                        read=f.cache_read_tokens,
                        write=f.cache_write_tokens,
                    )
                    if self.joint:
                        self.joint.observe(self.active,data.get("model"),data.get("thinking")=="enabled")
                    self.last_hit = (
                        f.cache_read_tokens / f.prompt_tokens
                        if f.prompt_tokens and f.cache_read_tokens is not None
                        else None
                    )
                current_meter.reset(token)
                token = None
                try:
                    yield response
                finally:
                    token = current_meter.set(self)
        except EffortLimit as exc:
            if self.active is not None:
                self.active["status"] = str(exc)
            raise
        finally:
            self.close()
            if token is not None:
                current_meter.reset(token)

    def snapshot(self):
        return dict(
            requests=self.attempts,
            skills=[s.name for s in self.loaded],
            entries=list(self.entries),
            input=sum(e.get("input") or 0 for e in self.entries),
            output=sum(e.get("output") or 0 for e in self.entries),
            cache_reported=sum(e.get("read") is not None for e in self.entries),
        )
