import { describe, it, expect } from "vitest";
import { choose, defaults, conflicts, busy } from "./core";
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
