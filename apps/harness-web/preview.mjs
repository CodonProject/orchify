import { chromium } from "@playwright/test";
const b = await chromium.launch({
  channel: "msedge",
  headless: true,
  args: ["--no-proxy-server"],
});
try {
  const page = await b.newPage({ viewport: { width: 1250, height: 820 } });
  page.on("pageerror", (e) => console.log("ERROR", e.message));
  await page.goto("http://127.0.0.1:8767");
  await page.waitForTimeout(900);
  console.log((await page.locator("body").innerText()).slice(0, 120));
  await page.screenshot({ path: "test-results/home.png" });
  await page.getByLabel("模型与思考程度").click({ timeout: 3000 });
  const box = await page.locator("input[type=range]").boundingBox();
  const end = box.x + box.width - 14;
  const y = box.y + box.height / 2;
  await page.mouse.move(box.x + box.width * 0.4, y);
  await page.mouse.down();
  await page.mouse.move(end, y, { steps: 14 });
  await page.waitForTimeout(520);
  await page.screenshot({ path: "test-results/hold.png" });
  console.log(await page.locator(".reason").getAttribute("class"));
  await page.waitForTimeout(800);
  await page.mouse.up();
  console.log(await page.locator(".reason").getAttribute("class"));
  await page.screenshot({ path: "test-results/on.png" });
} finally {
  await b.close();
}
