import { defineConfig, devices } from "@playwright/test";

// Smoke tests run against the built site served by `astro preview` (run `pnpm build` first).
// The Playground live-physics test is tagged @network (it downloads Pyodide and pymunk);
// skip it offline with `pnpm test:e2e --grep-invert @network`.
const PORT = Number(process.env.PREVIEW_PORT ?? 4329);

export default defineConfig({
  testDir: "tests",
  timeout: 60_000,
  fullyParallel: false,
  workers: 1,
  forbidOnly: Boolean(process.env.CI),
  reporter: [["list"]],
  use: {
    baseURL: `http://localhost:${PORT}`,
    trace: "off",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    command: `pnpm exec astro preview --port ${PORT}`,
    url: `http://localhost:${PORT}/`,
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
