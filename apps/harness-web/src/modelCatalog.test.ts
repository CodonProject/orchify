import { describe, it, expect } from "vitest";
import {
  catalog,
  catalogProviderPatch,
  formatTokens,
  lookupModel,
  modelSummary,
} from "./modelCatalog";

describe("model catalog", () => {
  it("loads the bundled model context data", () => {
    expect(catalog.length).toBeGreaterThan(600);
  });
  it("matches common API model ids, prefixes and aliases", () => {
    const gpt4o = lookupModel("gpt-4o");
    expect(gpt4o?.owner).toBe("OpenAI");
    expect(gpt4o?.window).toBe(128000);
    expect(gpt4o?.outputMax).toBe(16384);
    expect(gpt4o?.input).toContain("image");
    expect(lookupModel("openai/gpt-4o")?.modelId).toBe(gpt4o?.modelId);
    expect(lookupModel("models/gemini-2.5-pro")?.window).toBe(1048576);
    expect(lookupModel("claude-sonnet-4-5")?.modelId).toBe(
      "claude-sonnet-4-5-20250929",
    );
    expect(lookupModel("anthropic/claude-sonnet-4.5")?.name).toBe(
      "Claude Sonnet 4.5",
    );
    expect(lookupModel("deepseek-chat")?.window).toBe(1000000);
    expect(lookupModel("unknown-model-xyz")).toBeNull();
  });
  it("derives provider capabilities from a catalog entry", () => {
    const gpt5 = lookupModel("gpt-5")!;
    expect(gpt5.thinking).toBe(true);
    const p = catalogProviderPatch(gpt5, "chat");
    expect(p.mode).toBe("levels");
    expect(p.levels).toEqual(["minimal", "low", "medium", "high"]);
    expect(p.vision).toBe(true);
    const claude = lookupModel("claude-sonnet-4-5-20250929")!;
    expect(catalogProviderPatch(claude, "anthropic")).toMatchObject({
      mode: "budget",
      vision: true,
    });
    expect(
      catalogProviderPatch(lookupModel("deepseek-chat")!, "chat"),
    ).toMatchObject({ mode: "none", vision: false });
    expect(formatTokens(128000)).toBe("128K");
    expect(modelSummary(gpt5)).toContain("OpenAI");
  });
});
