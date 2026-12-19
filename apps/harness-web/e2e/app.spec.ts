import { test, expect } from "@playwright/test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
test.beforeEach(async ({ page, request }) => {
  const state = await (await request.get("/api/state")).json();
  if (!state.providers.some((p: any) => p.id === "test")) {
    const created = await request.post("/api/providers", {
      headers: { "X-Orchify": "web" },
      data: {
        name: "测试模型",
        protocol: "chat",
        base: "http://127.0.0.1:8770/v1",
        model: "mock",
        models: ["mock"],
        mode: "levels",
        levels: ["minimal", "low", "medium", "high", "xhigh", "ultra"],
        vision: true,
        tools: true,
        key: "",
      },
    });
    expect(created.ok()).toBeTruthy();
  }
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "今天想完成什么？" }),
  ).toBeVisible();
});
test("drag, partial merge, cancel, complete and reset", async ({ page }) => {
  await page.screenshot({ path: "test-results/home.png" });
  await page.getByLabel("模型与思考程度").click();
  const range = page.getByLabel("Harness 强度");
  const thought = page.getByLabel("思考程度", { exact: true });
  await expect(page.locator(".thought .trackrow")).toHaveClass(
    "trackrow thoughtTrack",
  );
  expect(
    await page
      .locator(".thought .trackrow")
      .evaluate((el) => getComputedStyle(el).borderRadius),
  ).toBe("0px");
  await range.press("Home");
  await expect(page.locator(".reason .slider.peak")).toHaveCount(0);
  await thought.press("End");
  await expect(thought).toHaveAttribute("aria-valuetext", "Ultra");
  await expect(page.locator(".reason .slider.peak")).toHaveCount(1);
  await expect(page.locator(".reason .thought .slider.peak")).toHaveCount(1);
  const style = (sel: string) =>
    page.locator(sel).evaluate((el) => ({
      bg: getComputedStyle(el).backgroundImage,
      anim: getComputedStyle(el, "::after").animationName,
    }));
  expect((await style(".reason .thought .slider.peak .fill")).bg).toContain(
    "linear-gradient",
  );
  expect((await style(".reason .thought .slider.peak .fill")).anim).not.toBe(
    "none",
  );
  expect((await style(".reason .harness .slider .fill")).bg).toBe("none");
  expect((await style(".reason .harness .slider .fill")).anim).toBe("none");
  await range.press("Home");
  await expect(thought).toHaveAttribute("aria-valuetext", "Ultra");
  const box = (await range.boundingBox())!,
    y = box.y + box.height / 2,
    x = box.x + box.width - 15;
  const card = page.locator(".reason");
  await range.focus();
  await page.keyboard.press("End");
  await expect(card.locator("strong")).toHaveText("Harness · 自适应");
  await expect(page.locator(".reason .slider.peak")).toHaveCount(2);
  expect((await style(".reason .harness .slider.peak .fill")).bg).toContain(
    "linear-gradient",
  );
  expect((await style(".reason .harness .slider.peak .fill")).anim).not.toBe(
    "none",
  );
  await card.screenshot({
    path: "test-results/ultra.png",
    animations: "allow",
  });
  await page.mouse.move(x, y);
  await page.mouse.down();
  await expect(card).toHaveClass(/holding/);
  await page.waitForTimeout(330);
  await card.screenshot({
    path: "test-results/partial.png",
    animations: "allow",
  });
  await page.mouse.up();
  await expect(card.locator("strong")).toHaveText("Harness · 自适应");
  await page.waitForTimeout(1200);
  await expect(card.locator("strong")).toHaveText("Harness · 自适应");
  await page.mouse.down();
  await page.mouse.move(x - 80, y);
  await expect(card).not.toHaveClass(/holding/);
  await page.mouse.move(x + 95, y - 180);
  await expect(card).toHaveClass(/holding/);
  await expect(card).toHaveClass(/persist/, { timeout: 2500 });
  await page.mouse.up();
  await thought.press("Home");
  await expect(card).toHaveClass(/persist/);
  await expect(thought).toHaveAttribute("aria-valuetext", "轻度");
  await expect(page.locator(".reason .harness .slider.peak")).toHaveCount(1);
  await expect(page.locator(".reason .thought .slider.peak")).toHaveCount(0);
  expect((await style(".reason .harness .slider.peak .fill")).bg).toContain(
    "linear-gradient",
  );
  expect((await style(".reason .harness .slider.peak .fill")).anim).not.toBe(
    "none",
  );
  expect((await style(".reason .thought .slider .fill")).bg).toBe("none");
  const duration = await page
    .locator(".reason.persist .harness .slider.peak .fill")
    .evaluate((el) => getComputedStyle(el, "::after").animationDuration);
  expect(parseFloat(duration)).toBeLessThan(3.8);
  await page.waitForTimeout(350);
  await card.screenshot({
    path: "test-results/persistent.png",
    animations: "allow",
  });
  await expect(page.locator(".model b")).toHaveText("持续运行");
  await page.getByLabel("恢复默认").click();
  await expect(thought).toHaveAttribute("aria-valuetext", "增强");
  await expect(page.locator(".reason .harness .slider.peak")).toHaveCount(1);
  await expect(page.locator(".reason .thought .slider.peak")).toHaveCount(0);
});
test("sessions, markdown, reload, branch and independent configs", async ({
  page,
}) => {
  const input = page.getByLabel("消息", { exact: true });
  const title = "本地测试" + Date.now();
  await input.fill(title);
  await page.getByLabel("发送", { exact: true }).click();
  await expect(page.locator(".assistant")).toContainText("已完成");
  await expect(page.locator(".prose strong").first()).toHaveText("模拟回复");
  await page.locator(".assistant .trace > summary").first().click();
  const thinking = page.locator(".thinking");
  await expect(thinking).toBeVisible();
  await expect(thinking.locator("summary")).toContainText("深度思考");
  await thinking.locator("summary").click();
  await expect(thinking.locator("pre")).toContainText("先理解问题");
  await page.reload();
  await expect(page.locator(".user")).toContainText(title);
  await page.locator(".assistant .trace > summary").first().click();
  await expect(page.locator(".thinking")).toBeVisible();
  await page.getByTitle("创建分支").click();
  await expect(page.locator("header")).toContainText("分支");
  await page.getByRole("button", { name: "新建对话" }).first().click();
  await expect(input).toHaveValue("");
  await page.getByTitle("Harness 设置").click();
  await page.getByRole("button", { name: "高", exact: true }).click();
  await page.keyboard.press("Escape");
  await expect(page.getByTitle("Harness 设置")).toContainText("高");
  await page.getByText(title, { exact: true }).first().click();
  await expect(page.getByTitle("Harness 设置")).toContainText("自适应");
});
test("mobile layout and attachment", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 810 });
  await page.reload();
  await page.locator("input[type=file]").setInputFiles({
    name: "note.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("example"),
  });
  await expect(page.locator(".file")).toContainText("note.txt");
  await page.getByLabel("模型与思考程度").click();
  const b = (await page.locator(".reason").boundingBox())!;
  expect(b.x).toBeGreaterThanOrEqual(0);
  expect(b.x + b.width).toBeLessThanOrEqual(390);
  await page.screenshot({
    path: "test-results/mobile.png",
    animations: "disabled",
  });
  await page.keyboard.press("Escape");
  await page.getByTitle("工具中心").click();
  await expect(page.getByRole("dialog")).toContainText("文件");
});
test("provider settings, persistent confirmation and keyboard", async ({
  page,
}) => {
  await page.getByLabel("模型与思考程度").click();
  await page.getByLabel("开启持续运行").click();
  await expect(page.getByRole("dialog")).toContainText(
    "持续运行会自动执行已启用工具",
  );
  await page.getByRole("button", { name: "启用持续运行" }).click();
  await expect(page.locator(".model b")).toHaveText("持续运行");
  await expect(page.getByTitle("工具审批")).toHaveText("持续运行自动放行");
  await page.locator(".sidebar .bottom").click();
  await page.getByText("添加提供商").click();
  await expect(page.getByRole("dialog")).toContainText("API 密钥");
});

test("workspaces, run details and inspector", async ({ page }) => {
  const dir = path.join(os.tmpdir(), "orchify-e2e-" + Date.now());
  const wsName = "项目" + Date.now();
  page.on("dialog", (d) => d.accept());
  await page
    .locator(".sidebar")
    .getByRole("button", { name: "工作区", exact: true })
    .click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("当前工作区");
  await dialog.getByLabel("名称").fill(wsName);
  await dialog.getByLabel("工作区目录").fill(dir);
  await dialog.getByRole("button", { name: "添加并选择" }).click();
  await expect(dialog).toContainText(wsName);
  await expect(dialog).toContainText(dir);
  expect(fs.existsSync(dir)).toBeTruthy();
  await page.keyboard.press("Escape");
  await expect(page.locator(".wspill")).toContainText(wsName);
  const input = page.getByLabel("消息", { exact: true });
  await input.fill("检查详情 " + Date.now());
  await page.getByLabel("发送", { exact: true }).click();
  await expect(page.locator(".assistant")).toContainText("已完成");
  const trace = page.locator(".assistant .trace").first();
  await trace.locator("summary").first().click();
  await trace.locator(".traceRaw > summary").click();
  await expect(trace.locator(".traceRaw .events summary").first()).toContainText(
    "条消息",
  );
  await page.getByTitle("运行检查器").click();
  const inspector = page.locator(".inspector");
  await expect(inspector).toBeVisible();
  await expect(inspector).toContainText("运行详情");
  await expect(inspector).toContainText(wsName);
  await expect(inspector).toContainText("不限额");
  await expect(inspector).toContainText("完整运行配置");
  await page.getByRole("button", { name: "关闭检查器" }).click();
  await page
    .locator(".sidebar")
    .getByRole("button", { name: "工作区", exact: true })
    .click();
  const wsdialog = page.getByRole("dialog");
  const row = wsdialog.locator(".wsitem").filter({ hasText: wsName });
  await row.getByRole("button", { name: "删除工作区" }).click();
  await expect(wsdialog).not.toContainText(wsName);
  await page.keyboard.press("Escape");
  await expect(page.locator(".wspill")).toContainText("默认工作区");
});

test("approval, picker and unlimited budget", async ({ page }) => {
  await page.getByTitle("工具审批").click();
  await page.locator(".approvals button.safe").click();
  await expect(page.getByTitle("工具审批")).toHaveText("帮我批准");
  await page.locator(".model").click();
  await page.locator(".caption").click();
  await expect(page.locator(".pick")).toBeVisible();
  await page.locator(".pick>div:not(.popTitle) button").first().click();
  await page.getByTitle("Harness 设置").last().click();
  await page.getByRole("button", { name: "预算", exact: true }).click();
  await page.getByText("不限任务预算", { exact: false }).first().click();
  await expect(page.getByText("请求次数", { exact: true })).toHaveCount(0);
  await expect(page.getByText("工具次数", { exact: true })).toHaveCount(0);
  await expect(page.getByText("上下文窗口", { exact: true })).toBeVisible();
});

test("environment shortcuts and approval override", async ({ page }) => {
  for (const name of ["Skills", "MCP", "控制器", "子智能体"]) {
    await page.getByLabel("环境与上下文").click();
    await page
      .locator(".envShortcuts")
      .getByRole("button", { name, exact: true })
      .click();
    await expect(page.getByRole("dialog")).toBeVisible();
    await page.keyboard.press("Escape");
  }
  await page.getByLabel("模型与思考程度").click();
  await page.getByLabel("开启持续运行").click();
  await page.getByRole("button", { name: "启用持续运行" }).click();
  await page.getByTitle("工具审批").click();
  await page.locator(".approvals .ask").click();
  await expect(page.getByTitle("工具审批")).toHaveText("请求批准");
  await expect(page.locator(".model b")).toHaveText("持续运行");
});

test("close controls, keyboard focus, and small screens", async ({ page }) => {
  await page.getByLabel("环境与上下文").click();
  await page.getByLabel("关闭环境卡片").click();
  await expect(page.locator(".envTrigger")).toBeFocused();
  await page.getByTitle("工具审批").click();
  await page.getByLabel("关闭审批菜单").click();
  await expect(page.locator(".policy")).toBeFocused();
  await page.locator(".model").click();
  await page.locator(".caption").click();
  await page.getByLabel("关闭模型菜单").click();
  await expect(page.locator(".model")).toBeFocused();
  for (const width of [320, 390, 768]) {
    await page.setViewportSize({ width, height: 790 });
    await page.reload();
    if (width === 390)
      await page.screenshot({ path: "test-results/home-mobile.png" });
    await page.locator(".model").click();
    const card = page.locator(".reason");
    await expect(card).toBeVisible();
    const rect = (await card.boundingBox())!;
    expect(rect.x).toBeGreaterThanOrEqual(0);
    expect(rect.x + rect.width).toBeLessThanOrEqual(width);
    await page.getByLabel("关闭思考卡片").click();
    await expect(page.locator(".model")).toBeFocused();
  }
});

test("session actions anchor, keyboard, rename and delete safely", async ({
  page,
}) => {
  const title = "菜单测试" + Date.now();
  await page.getByLabel("消息", { exact: true }).fill(title);
  await page.getByLabel("发送", { exact: true }).click();
  await expect(page.locator(".assistant")).toContainText("已完成");
  await page.getByTitle("切换主题").click();
  const trigger = page.locator(".session.picked .sessionMore");
  await trigger.click();
  const menu = page.getByRole("menu");
  await expect(menu).toBeVisible();
  await expect(page.getByRole("menuitem", { name: "重命名" })).toBeFocused();
  await menu.screenshot({
    path: "test-results/menu-closeup.png",
    animations: "disabled",
  });
  await page.screenshot({
    path: "test-results/session-menu.png",
    animations: "disabled",
  });
  await page.keyboard.press("End");
  await expect(page.getByRole("menuitem", { name: "删除" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(trigger).toBeFocused();
  await page.locator("header .title").click();
  await page.keyboard.press("r");
  const name = page.getByLabel("会话名称", { exact: true });
  await name.fill("   ");
  await expect(
    page.getByRole("button", { name: "保存", exact: true }),
  ).toBeDisabled();
  await name.fill(title + " 已改名");
  await name.press("Enter");
  await expect(page.locator("header .title")).toContainText("已改名");
  await page.locator(".session.picked").click({ button: "right" });
  await page.getByRole("menuitem", { name: "置顶" }).click();
  await expect(page.locator(".listGroup").first()).toHaveText("已置顶");
  await trigger.click();
  await page.getByRole("menuitem", { name: "删除" }).click();
  await expect(page.getByRole("dialog")).toContainText("1 条运行记录");
  await expect(
    page.getByRole("button", { name: "取消", exact: true }),
  ).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(trigger).toBeVisible();
  await page.getByRole("button", { name: /搜索会话/ }).click();
  await page.locator(".search").fill(title);
  await page.locator(".dialog .sessionMore").click();
  await expect(menu).toHaveCount(1);
  await page.keyboard.press("Escape");
  await expect(page.locator(".search")).toBeVisible();
  await page.keyboard.press("Escape");
  await page.setViewportSize({ width: 375, height: 620 });
  await page.locator("header .title").click();
  await expect(menu).toBeVisible();
  const b = (await menu.boundingBox())!;
  expect(b.x).toBeGreaterThan(0);
  expect(b.x + b.width).toBeLessThan(375);
  await page.getByRole("menuitem", { name: "删除" }).click();
  await page.getByRole("button", { name: "确认删除" }).click();
  await expect(page.locator(".hero")).toBeVisible();
});
test("settings pages keep the conversation draft", async ({ page }) => {
  await page.getByLabel("消息", { exact: true }).fill("未发送的草稿");
  await page.getByTitle("工具中心").click();
  await page.screenshot({ path: "test-results/tools-page.png" });
  await page.getByLabel("筛选工具").fill("read_file");
  await expect(page.getByRole("switch")).toHaveCount(1);
  await page.getByLabel("筛选工具").fill("nothing");
  await page.getByText("清除筛选").click();
  await expect(page.getByRole("switch")).not.toHaveCount(1);
  await page.locator(".navLinks").getByText("Harness 设置").click();
  await expect(
    page.getByRole("combobox", { name: "自我验证", exact: true }),
  ).toBeVisible();
  await page.setViewportSize({ width: 375, height: 760 });
  await page.screenshot({ path: "test-results/mobile-settings.png" });
  await page.getByRole("button", { name: "返回对话" }).click();
  await expect(page.getByLabel("消息", { exact: true })).toHaveValue(
    "未发送的草稿",
  );
});

test("deep research mode preset", async ({ page }) => {
  await page.getByTitle("深度研究模式").click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("深度研究模式基于 Harness 持续调度");
  await dialog.getByRole("button", { name: "启用深度研究" }).click();
  await expect(page.locator(".model b")).toHaveText("深度研究");
  await expect(page.getByTitle("工具审批")).toHaveText("持续运行自动放行");
  await expect(page.getByTitle("深度研究模式")).toContainText("深度研究 · 开启");
  await page.getByTitle("深度研究模式").click();
  await expect(dialog).toContainText("当前已启用");
  await dialog.getByRole("button", { name: "关闭深度研究" }).click();
  await expect(page.locator(".model b")).not.toHaveText("深度研究");
});

test("model catalog metadata and capability fill", async ({ page }) => {
  await page.locator(".sidebar .bottom").click();
  const dialog = page.getByRole("dialog");
  await dialog
    .locator("section")
    .filter({ hasText: "测试模型" })
    .first()
    .getByLabel("编辑连接")
    .click();
  await dialog.getByLabel("默认模型", { exact: true }).fill("gpt-4o");
  await expect(dialog.locator(".catalog")).toContainText("OpenAI");
  await expect(dialog.locator(".catalog")).toContainText("128,000 tokens");
  await dialog.getByRole("button", { name: "填入能力" }).click();
  await expect(dialog.getByLabel("思考能力")).toHaveValue("none");
  await expect(
    dialog.getByRole("switch", { name: /图片理解/ }),
  ).toHaveAttribute("aria-checked", "true");
  await dialog.locator(".catalogBrowse summary").click();
  await dialog.locator(".catalogBrowse input").fill("deepseek-chat");
  await expect(dialog.locator(".catalogBrowse")).toContainText("DeepSeek");
});
