import { test, expect } from "@playwright/test";

const toolset = [
  "present_file",
  "spawn_agent",
  "manage_work",
  "stop_persistent",
  "read_file",
  "glob",
  "grep",
  "write_file",
  "edit_file",
  "run_command",
  "git_status",
  "git_diff",
  "web_read",
  "web_search",
  "set_plan",
  "delegate",
  "ask_human",
  "remember",
  "browse_page",
];

const config = {
  provider: "mock",
  model: "mock",
  effort: "adaptive",
  thinking: "enabled",
  level: "medium",
  review: "off",
  persistent: "off",
  requests: 12,
  tokens: 16000,
  cap: 4096,
  toolLimit: 12,
  window: 32768,
  minutes: 30,
  thinkingBudget: 1024,
  agentToolsVersion: 1,
  tools: toolset,
  skills: [],
  mcp: [],
  joint: false,
  loading: "adaptive",
  prompt: "adaptive",
  interval: 5,
};

const usage = (input: number, output: number) => ({
  input,
  output,
  cached: 0,
  requests: 1,
  tools: 1,
  cost: 0,
});

const state = {
  sessions: [
    { id: "s1", title: "自主研究任务", config, created: 1, updated: 11 },
  ],
  runs: [
    {
      id: "r1",
      sid: "s1",
      text: "请研究并交付报告",
      config,
      files: [],
      parent: null,
      context: [],
      events: [
        {
          id: "e1",
          at: 1,
          type: "tool",
          text: "manage_work",
          params: JSON.stringify({ goal: "评估可行方案" }),
        },
        {
          id: "e2",
          at: 2,
          type: "result",
          text: "ok",
          name: "manage_work",
        },
        { id: "e3", at: 3, type: "child", text: "审查员", child: "c1" },
        { id: "e4", at: 4, type: "artifact", text: "报告.md", file: "f1" },
      ],
      state: "done",
      created: 10,
      deadline: 0,
      answer: "已完成研究并交付报告。",
      partial: "",
      thinking: "先拆分目标，再核对数据来源。",
      held: 0,
      work: [
        {
          id: "1",
          kind: "goal",
          title: "评估可行方案",
          parent: "",
          state: "start",
          evidence: "",
        },
        {
          id: "2",
          kind: "task",
          title: "收集资料",
          parent: "1",
          state: "complete",
          evidence: "已阅读 3 篇文档",
        },
        {
          id: "3",
          kind: "task",
          title: "对照实验",
          parent: "1",
          state: "start",
          evidence: "",
        },
        {
          id: "4",
          kind: "step",
          title: "运行基准",
          parent: "3",
          state: "pending",
          evidence: "",
        },
      ],
      usage: usage(1200, 800),
      updated: 11,
    },
    {
      id: "c1",
      sid: "s1",
      parent: "r1",
      text: "核对报告中的数字",
      config,
      files: [],
      context: [],
      events: [
        {
          id: "e5",
          at: 5,
          type: "tool",
          text: "read_file",
          params: "{}",
        },
        { id: "e6", at: 6, type: "result", text: "ok", name: "read_file" },
      ],
      state: "done",
      created: 5,
      deadline: 0,
      answer: "核对通过：数值一致。",
      partial: "",
      held: 0,
      usage: usage(300, 120),
      updated: 6,
    },
  ],
  providers: [
    {
      id: "mock",
      name: "测试模型",
      protocol: "chat",
      base: "http://127.0.0.1:8770/v1",
      models: ["mock"],
      model: "mock",
      vision: true,
      tools: true,
      mode: "levels",
      levels: ["minimal", "low", "medium", "high", "xhigh", "ultra"],
      native: false,
    },
  ],
  files: [{ id: "f1", name: "报告.md", size: 2048, mime: "text/markdown" }],
  agents: [],
  skills: [],
  mcp: [],
  workspace: "C:\\workspace",
  workspaces: [
    { id: "default", name: "默认工作区", path: "C:\\workspace", builtin: true },
  ],
  seq: 0,
  toolset,
};

test("work list, artifact, child agent and new agent tools render", async ({
  page,
}) => {
  await page.addInitScript(() => {
    localStorage.setItem("sid", "s1");
  });
  await page.route("**/api/state", (route) =>
    route.fulfill({ json: state, headers: { "cache-control": "no-store" } }),
  );
  await page.goto("/");
  await page.getByTitle("任务进度").click();
  const progress = page.getByRole("dialog");
  await expect(progress).toContainText("任务进度");
  await expect(progress.locator(".techNode.complete")).toContainText("收集资料");
  await expect(progress.locator(".techNode.pending")).toContainText("运行基准");
  await progress
    .locator(".techNode.complete")
    .filter({ hasText: "收集资料" })
    .click();
  await expect(progress.locator(".progressDetail")).toContainText(
    "已阅读 3 篇文档",
  );
  await page.keyboard.press("Escape");
  // The artifact link appears both in the message and inside the collapsed
  // execution record; getByRole matches only the visible message link.
  const artifact = page.getByRole("link", { name: "报告.md" });
  await expect(artifact).toBeVisible();
  await expect(artifact).toHaveAttribute("href", "/api/file/f1");
  await expect(page.locator(".wspill")).toContainText("默认工作区");

  await page.locator(".assistant .trace > summary").first().click();
  const thinking = page.locator(".thinking");
  await expect(thinking).toContainText("深度思考");
  await thinking.locator("summary").click();
  await expect(thinking.locator("pre")).toContainText("先拆分目标");
  await thinking.locator("summary").click();

  const child = page.getByRole("button", { name: /审查员/ });
  await expect(child).toContainText("已完成");
  await child.click();
  await expect(page.locator(".inspector")).toContainText("子智能体");
  await expect(page.locator(".inspector")).toContainText(
    "核对通过：数值一致。",
  );
  await page.getByRole("button", { name: "关闭检查器" }).click();

  await page.getByRole("button", { name: /工具中心/ }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("交付工作区文件");
  await expect(dialog).toContainText("管理目标、任务与步骤");
  await expect(dialog).toContainText("创建临时子智能体");
  await expect(dialog).toContainText("结束持续运行");
  await page.screenshot({ path: "test-results/agent-tools.png" });
  await page.keyboard.press("Escape");
  await page.screenshot({ path: "test-results/agent-ui.png" });
});

test("light theme tool details keep readable contrast", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("sid", "s1");
    localStorage.setItem("theme", "light");
  });
  await page.route("**/api/state", (route) =>
    route.fulfill({ json: state, headers: { "cache-control": "no-store" } }),
  );
  await page.goto("/");
  const trace = page.locator(".assistant .trace").first();
  await trace.locator("summary").first().click();
  const tool = trace.locator(".traceStep").first();
  await tool.locator("summary").click();
  const pre = tool.locator("pre").first();
  await expect(pre).toBeVisible();
  await expect(pre).toContainText('"goal": "评估可行方案"');
  const colors = await pre.evaluate((el) => {
    const style = getComputedStyle(el);
    return [style.color, style.backgroundColor];
  });
  expect(colors[0]).toBe("rgb(34, 35, 43)");
  await page.screenshot({ path: "test-results/light-events.png" });
});

test("environment, context, timeline and task links", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("sid", "s1"));
  const fixture = structuredClone(state);
  fixture.runs[0].events.push(
    ...(Array.from({ length: 20 }, (_, i) => ({
      id: "q" + i,
      type: "request",
      at: Date.now() + i * 1000,
      text: "automatic",
      input: 1000 + i * 100,
      output: 400,
      cached: 300,
      max_tokens: 512,
    })) as any),
  );
  await page.route("**/api/state", (r) => r.fulfill({ json: fixture }));
  await page.route("**/api/environment/default", (r) =>
    r.fulfill({
      json: {
        name: "orchify",
        directory: "D:/Projects",
        git: true,
        branch: "main",
        changed: 2,
        added: 35,
        removed: 2,
        untracked: 1,
        files: [{ code: " M", path: "index.ts" }],
        pr: "需要登录 github.com",
        command: "gh auth login --hostname github.com",
      },
    }),
  );
  await page.goto("/");
  await page.getByLabel("环境与上下文").click();
  const card = page.locator(".envPanel");
  await expect(card).toContainText("3.3k");
  await expect(card.locator(".chart button")).toHaveCount(20);
  await card.screenshot({ path: "test-results/environment.png" });
  await card.getByText(/本地变更/).click();
  await expect(card.getByText(/index.ts/)).toBeVisible();
  await card.getByText("增量图").click();
  await expect(card.getByText(/输入 2900/).last()).toBeVisible();
  await page.setViewportSize({ width: 390, height: 780 });
  const box = await card.boundingBox();
  expect(box!.x).toBeGreaterThanOrEqual(0);
  expect(box!.x + box!.width).toBeLessThanOrEqual(390);
  await card.getByTitle("调整窗口和预算").click();
  await expect(page.getByRole("dialog")).toContainText("上下文窗口");
});
