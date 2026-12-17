import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  timeout: 20000,
  use: {
    baseURL: process.env.HARNESS_TEST_URL || "http://127.0.0.1:8767",
    channel: "msedge",
    launchOptions: { args: ["--no-proxy-server"] },
    viewport: { width: 1250, height: 820 },
  },
  webServer: {
    command: "python e2e/mock-llm.py",
    url: "http://127.0.0.1:8770/v1/models",
    reuseExistingServer: true,
  },
});
