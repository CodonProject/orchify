import { chromium } from "@playwright/test";
const browser = await chromium.launch({
  channel: process.platform === "win32" ? "msedge" : undefined,
  headless: true,
});
try {
  const page = await browser.newPage({
    viewport: { width: 1280, height: 900 },
    acceptDownloads: false,
  });
  await page.route("**/*", (r) =>
    r.request().url().startsWith("https:") ? r.continue() : r.abort(),
  );
  await page.goto(process.argv[2], {
    waitUntil: "domcontentloaded",
    timeout: 30000,
  });
  console.log(
    JSON.stringify({
      text: (await page.locator("body").innerText()).slice(0, 16000),
      image: (await page.screenshot()).toString("base64"),
    }),
  );
} finally {
  await browser.close();
}
