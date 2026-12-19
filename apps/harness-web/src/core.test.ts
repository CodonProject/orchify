import { describe, it, expect } from "vitest";
import {
  choose,
  defaults,
  conflicts,
  busy,
  formatDuration,
  replyRounds,
  researchPatch,
  traceSteps,
} from "./core";
describe("capabilities", () => {
  it("resets unsupported capabilities and persistent", () => {
    const c = choose(
      { ...defaults, persistent: "native" },
      { id: "q", model: "test", mode: "none", tools: false },
    );
    expect([c.thinking, c.tools, c.persistent]).toEqual([
      "disabled",
      [],
      "off",
    ]);
  });
  it("prevents incompatible attachments", () => {
    expect(
      conflicts(defaults, { vision: false }, [{ mime: "image/png" }]),
    ).toBe(true);
    expect(conflicts(defaults, { vision: true }, [{ mime: "image/png" }])).toBe(
      false,
    );
  });
  it("distinguishes approval and stop", () => {
    expect(busy({ state: "approval" })).toBe(true);
    expect(busy({ state: "stopped" })).toBe(false);
  });
  it("builds a persistent deep research preset without overriding budget", () => {
    const base = {
      ...defaults,
      model: "gpt-4o",
      tools: ["read_file"],
      requests: 5,
      tokens: 1000,
      minutes: 10,
      interval: 9,
    };
    const c = { ...base, ...researchPatch(base) };
    expect(c.mode).toBe("research");
    expect(c.persistent).toBe("harness");
    expect(c.tools).toEqual(
      expect.arrayContaining([
        "read_file",
        "web_search",
        "web_read",
        "write_file",
        "manage_work",
        "present_file",
        "stop_persistent",
      ]),
    );
    expect([c.requests, c.tokens, c.minutes, c.interval, c.effort]).toEqual([
      5, 1000, 10, 0, base.effort,
    ]);
    expect(c.window).toBe(128000);
    expect(c.cap).toBe(16384);
    expect((c as any).unlimited).toBe(true);
  });
  it("applies catalog context limits when choosing a model", () => {
    const c = choose(
      { ...defaults, cap: 8000 },
      {
        id: "openai",
        model: "gpt-4o",
        mode: "levels",
        levels: ["minimal", "low", "medium", "high"],
        tools: true,
      },
      "gpt-4o",
    );
    expect(c.window).toBe(128000);
    expect(c.cap).toBe(16384);
    const small = choose(
      { ...defaults, cap: 9000 },
      {
        id: "openai",
        model: "gpt-4",
        mode: "levels",
        levels: ["low", "medium", "high"],
        tools: true,
      },
      "gpt-4",
    );
    expect(small.window).toBe(8192);
    expect(small.cap).toBe(8191);
  });
  it("leaves research mode when switching provider", () => {
    const c = choose(
      { ...defaults, mode: "research", persistent: "harness" },
      { id: "q", model: "test", mode: "none", tools: true },
    );
    expect([c.mode, c.persistent]).toEqual(["chat", "off"]);
  });
  it("renders each research round as its own reply card", () => {
    const rounds = replyRounds({
      state: "running",
      events: [
        { id: "a", type: "tool" },
        {
          id: "b",
          type: "checkpoint",
          text: "first round\n\n我将继续研究下去\n[CONTINUE]",
        },
        { id: "c", type: "tool" },
        { id: "d", type: "tool" },
      ],
      partial: "second round",
      answer: "",
    });
    expect(rounds.map((x) => x.text)).toEqual(["first round", "second round"]);
    expect(rounds[0].events.map((e: any) => e.id)).toEqual(["a"]);
    expect(rounds[1].events.map((e: any) => e.id)).toEqual(["c", "d"]);
    expect(rounds[1].live).toBe(true);
  });
  it("pairs tool calls and results into readable trace rows", () => {
    const steps = traceSteps([
      {
        id: "t1",
        type: "tool",
        text: "web_search",
        params: JSON.stringify({ query: "并行 token" }),
      },
      { id: "r1", type: "result", name: "web_search", text: "1. 结果" },
      {
        id: "t2",
        type: "tool",
        text: "write_file",
        params: JSON.stringify({ path: "research/a.md", content: "x" }),
      },
      { id: "d2", type: "diff", text: "--- a\n+++ b" },
      { id: "r2", type: "result", name: "write_file", text: "Wrote 1 chars" },
      {
        id: "t3",
        type: "tool",
        text: "web_read",
        params: JSON.stringify({ url: "https://example.org/x" }),
      },
    ]);
    expect(steps).toHaveLength(3);
    expect(steps[0].title).toBe("搜索网络 · “并行 token”");
    expect(steps[0].output).toContain("1. 结果");
    expect(steps[1].title).toBe("写入文件 · research/a.md");
    expect(steps[1].diff).toContain("--- a");
    expect(steps[2].title).toBe("读取网页 · example.org");
    expect(steps[2].running).toBe(true);
    expect(formatDuration(70000)).toBe("1m10s");
  });
});

import { usageSnapshot } from "./Environment";
it("context only uses last measured main request, not summary or total", () => {
  const s = usageSnapshot(
    [
      {
        config: { window: 10000 },
        events: [
          { type: "request", input: 8000, output: 900 },
          { type: "request", input: 2000, output: 500 },
          { type: "request", summary: true, input: 9000, output: 256 },
          { type: "request" },
        ],
      },
    ],
    { window: 20000 },
  );
  expect(s.pct).toBe(25);
  expect(s.points).toHaveLength(2);
});
