import { defineConfig, devices } from "@playwright/test";

// Smoke tests run against the built site served by `astro preview` (run `pnpm build` first).
// The Playground live-physics test is tagged @network (it downloads Pyodide and pymunk);
// skip it offline with `pnpm test:e2e --grep-invert @network`.
// Projects: chromium runs everything; firefox and webkit run the page-load, interaction and
// live-physics tests; webkit-phone runs the phone-width tests. Install the browsers once with
// `pnpm exec playwright install chromium firefox webkit`, or pick one with `--project=chromium`.
// PORT (or PREVIEW_PORT) picks another port, e.g. to run next to a preview already on 4329.
const PORT = Number(process.env.PORT ?? process.env.PREVIEW_PORT ?? 4329);

/** Content-only tests (and the opt-in screenshots), run in Chromium only. */
const CONTENT_ONLY =
  /every glossary link|root-relative|one display name|Next links walk|research log posts read in order|screenshot/;
/** Tests run in WebKit with a phone's viewport and touch. */
const PHONE =
  /at 360 px|on a phone|home player draws|Truth vs Curio switches|Results renders|Guess reveals|How it works plays/;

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
  projects: [
    // Every test, in Chromium.
    { name: "chromium", use: { ...devices["Desktop Chrome"] } },
    // Firefox and WebKit (Safari's engine): page loads, interactions and live physics. Tests that
    // only check content (links, wording, the reading path) give the same answer in any browser,
    // so they run in Chromium only.
    { name: "firefox", use: { ...devices["Desktop Firefox"] }, grepInvert: CONTENT_ONLY },
    { name: "webkit", use: { ...devices["Desktop Safari"] }, grepInvert: CONTENT_ONLY },
    // WebKit as on a phone (touch, mobile viewport): no horizontal scroll, the Menu button, the
    // canvas player and the charts.
    { name: "webkit-phone", use: { ...devices["iPhone 13"] }, grep: PHONE },
  ],
  webServer: {
    command: `pnpm exec astro preview --port ${PORT}`,
    url: `http://localhost:${PORT}/`,
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
