/**
 * Smoke tests for the built site (`pnpm build`, then `pnpm test:e2e`; the config starts
 * `astro preview`).
 *
 * - Every page loads with no console errors and no failed same-origin requests, in the light
 *   and the dark colour scheme, and does not scroll horizontally at 360 px.
 * - The interactive pages do their main job: the home player plays, Truth vs Curio switches
 *   models and draws its chart, Guess reveals, Results shows tables and charts, the log opens.
 * - @network: the Playground loads live physics (Pyodide from the CDN, pymunk via micropip),
 *   simulates the dataset's push for a recorded scene and compares it with the exported replay.
 *   Skip it offline with `--grep-invert @network`.
 * - With SCREENSHOTS=1, full-page screenshots go to tests/screenshots/ (git-ignored).
 */
import { expect, test, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const PAGES = [
  { path: "/", name: "home" },
  { path: "/playground/", name: "playground" },
  { path: "/truth-vs-curio/", name: "truth-vs-curio" },
  { path: "/guess/", name: "guess" },
  { path: "/results/", name: "results" },
  { path: "/log/", name: "log" },
  { path: "/log/01-environment-and-dataset/", name: "log-post" },
] as const;

const SCREENSHOT_DIR = join(dirname(fileURLToPath(import.meta.url)), "screenshots");

/** Collects console errors, page errors and failed same-origin requests. */
function watch(page: Page, baseURL: string): string[] {
  const problems: string[] = [];
  const origin = new URL(baseURL).origin;
  page.on("console", (msg) => {
    if (msg.type() === "error") problems.push(`console: ${msg.text()}`);
  });
  page.on("pageerror", (err) => problems.push(`pageerror: ${err.message}`));
  page.on("requestfailed", (req) => {
    if (new URL(req.url()).origin === origin) {
      problems.push(`requestfailed: ${req.url()} ${req.failure()?.errorText ?? ""}`);
    }
  });
  page.on("response", (res) => {
    if (new URL(res.url()).origin === origin && res.status() >= 400) {
      problems.push(`HTTP ${res.status()}: ${res.url()}`);
    }
  });
  return problems;
}

/** Wait until the page's own data has arrived (players loaded, charts drawn). */
async function settle(page: Page, path: string): Promise<void> {
  await page.waitForLoadState("networkidle");
  if (path === "/" || path === "/playground/" || path === "/truth-vs-curio/" || path === "/guess/") {
    await expect(page.locator("[data-player-counter]").first()).not.toHaveText("-- / --", { timeout: 15_000 });
  }
  if (path === "/truth-vs-curio/") await expect(page.locator("#tvc-chart svg[role=img]")).toBeVisible();
}

async function horizontalOverflow(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
}

for (const scheme of ["light", "dark"] as const) {
  test.describe(`pages (${scheme})`, () => {
    test.use({ colorScheme: scheme });
    for (const p of PAGES) {
      test(`${p.name} loads cleanly`, async ({ page, baseURL }) => {
        const problems = watch(page, baseURL!);
        await page.goto(p.path);
        await settle(page, p.path);
        await expect(page.locator("h1")).toHaveCount(1);
        expect(problems).toEqual([]);
      });
    }
  });
}

test.describe("phone width", () => {
  test.use({ viewport: { width: 360, height: 740 } });
  for (const p of PAGES) {
    test(`${p.name} has no horizontal scroll at 360 px`, async ({ page }) => {
      await page.goto(p.path);
      await settle(page, p.path);
      expect(await horizontalOverflow(page)).toBeLessThanOrEqual(0);
    });
  }
});

test("home player draws the scene and advances frames", async ({ page }) => {
  await page.goto("/");
  const counter = page.locator("#home-player [data-player-counter]");
  await expect(counter).not.toHaveText("-- / --");
  const painted = await page.locator("#home-player canvas").evaluate((c: HTMLCanvasElement) => {
    const ctx = c.getContext("2d");
    if (!ctx) return 0;
    const { data } = ctx.getImageData(0, 0, c.width, c.height);
    const colours = new Set<number>();
    for (let i = 0; i < data.length; i += 4 * 97) colours.add((data[i]! << 16) | (data[i + 1]! << 8) | data[i + 2]!);
    return colours.size;
  });
  expect(painted).toBeGreaterThan(3);
  const frame = async () => Number((await counter.textContent())?.split("/")[0]?.trim());
  const first = await frame();
  await expect.poll(frame, { timeout: 5_000 }).not.toBe(first);
});

test("Truth vs Curio switches models and draws the error chart", async ({ page }) => {
  await page.goto("/truth-vs-curio/");
  const chart = page.locator("#tvc-chart svg[role=img]");
  await expect(chart).toBeVisible();
  expect(await chart.locator("path, polyline").count()).toBeGreaterThanOrEqual(3);
  await page.locator('input[name="tvc-model"][value="mlp"]').check();
  await expect(page).toHaveURL(/model=mlp/);
  await page.locator("#tvc-scene").selectOption({ index: 1 });
  await expect(page).toHaveURL(/scene=/);
  await expect(chart).toBeVisible();
  await expect(page.locator("#tvc-status")).toBeHidden();
});

test("Guess reveals the truth and Curio's estimates", async ({ page }) => {
  await page.goto("/guess/");
  const reveal = page.locator("[data-reveal]");
  await expect(reveal).toBeEnabled({ timeout: 15_000 });
  const sliders = page.locator("[data-sliders] input[type=range]");
  expect(await sliders.count()).toBeGreaterThanOrEqual(2);
  await sliders.first().focus();
  await page.keyboard.press("ArrowRight");
  await reveal.click();
  const results = page.locator("[data-results]");
  await expect(results).toBeVisible();
  expect(await page.locator("[data-cards] > li").count()).toBe(await sliders.count());
  await expect(page.locator("[data-score]")).toContainText(/\d/);
});

test("Results renders tables and charts with numbers", async ({ page }) => {
  await page.goto("/results/");
  expect(await page.locator("main table").count()).toBeGreaterThan(5);
  expect(await page.locator("main svg path").count()).toBeGreaterThan(10);
  const cells = await page.locator("main table td").allTextContents();
  expect(cells.filter((t) => /\d/.test(t)).length).toBeGreaterThan(50);
});

test("the research log lists posts and opens one", async ({ page }) => {
  await page.goto("/log/");
  const links = page.locator('main a[href*="/log/0"]');
  expect(await links.count()).toBeGreaterThanOrEqual(5);
  const title = (await links.first().textContent())?.trim() ?? "";
  await links.first().click();
  await expect(page.locator("h1")).toHaveText(title);
});

test(
  "Playground runs live physics in the browser and matches the exported replay",
  { tag: "@network" },
  async ({ page }) => {
    test.setTimeout(300_000);
    await page.goto("/playground/");
    await expect(page.locator("#pg-recorded")).toBeEnabled();
    const entryId = "train-3";
    await page.locator("#pg-recorded").selectOption(entryId);
    await expect(page.locator("#pg-now")).toContainText("seed 3");

    await page.locator("#pg-start").click();
    const status = page.locator("#pg-status");
    await expect(status).toContainText(/Ready|could not start/, { timeout: 240_000 });
    await expect(status).toContainText("pymunk 7.3.1");
    test.info().annotations.push({ type: "versions", description: (await status.textContent()) ?? "" });

    // The dataset's push for the recorded scene, simulated in this browser.
    await page.locator("#pg-default").click();
    await expect(page.locator("#pg-now")).toContainText("Simulated in this browser", { timeout: 60_000 });
    const counter = page.locator("#pg-player [data-player-counter]");
    // Playback pauses while the player is off screen; the push buttons are further down.
    await page.locator("#pg-player canvas").scrollIntoViewIfNeeded();
    const frame = async () => Number((await counter.textContent())?.split("/")[0]?.trim());
    const f0 = await frame();
    await expect.poll(frame, { timeout: 5_000 }).not.toBe(f0);

    const diff = await page.evaluate(async (id) => {
      type Frames = number[][][];
      const el = document.getElementById("pg-player") as HTMLElement & {
        player: { getReplay(): { frames: Frames; action: unknown; meta: { seed: number } } | null };
      };
      const live = el.player.getReplay();
      const recorded = (await (await fetch(`/replays/${id}.json`)).json()) as { frames: Frames; action: unknown };
      if (!live) return { error: "no replay" };
      let maxAbs = 0;
      for (let t = 0; t < recorded.frames.length; t++) {
        for (let i = 0; i < recorded.frames[t]!.length; i++) {
          for (let k = 0; k < 2; k++) {
            maxAbs = Math.max(maxAbs, Math.abs(live.frames[t]![i]![k]! - recorded.frames[t]![i]![k]!));
          }
        }
      }
      return {
        maxAbs,
        frames: live.frames.length,
        sameAction: JSON.stringify(live.action) === JSON.stringify(recorded.action),
      };
    }, entryId);
    test.info().annotations.push({ type: "trajectory", description: JSON.stringify(diff) });
    console.log(`[playground] ${entryId}: ${JSON.stringify(diff)}`);
    expect(diff).toMatchObject({ frames: 100, sameAction: true });
    // Replays store 3 decimals, so identical physics differs by at most one rounding step.
    expect((diff as { maxAbs: number }).maxAbs).toBeLessThanOrEqual(0.0011);
  },
);

test.describe("screenshots", () => {
  test.skip(!process.env.SCREENSHOTS, "set SCREENSHOTS=1 to write screenshots");
  test.use({ viewport: { width: 1280, height: 900 }, colorScheme: "light" });

  for (const p of PAGES) {
    test(`screenshot ${p.name}`, async ({ page }) => {
      mkdirSync(SCREENSHOT_DIR, { recursive: true });
      await page.goto(p.path);
      await settle(page, p.path);
      await page.waitForTimeout(800);
      await page.screenshot({ path: join(SCREENSHOT_DIR, `${p.name}-1280.png`), fullPage: true });
    });
  }

  test("screenshot guess revealed", async ({ page }) => {
    await page.goto("/guess/");
    await expect(page.locator("[data-reveal]")).toBeEnabled({ timeout: 15_000 });
    await page.locator("[data-reveal]").click();
    await page.waitForTimeout(500);
    await page.screenshot({ path: join(SCREENSHOT_DIR, "guess-revealed-1280.png"), fullPage: true });
  });

  test("screenshot home at 390 px", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/");
    await settle(page, "/");
    await page.waitForTimeout(800);
    await page.screenshot({ path: join(SCREENSHOT_DIR, "home-390.png"), fullPage: true });
  });

  test("screenshot home in dark", async ({ page }) => {
    await page.emulateMedia({ colorScheme: "dark" });
    await page.goto("/");
    await settle(page, "/");
    await page.waitForTimeout(800);
    await page.screenshot({ path: join(SCREENSHOT_DIR, "home-dark-1280.png"), fullPage: true });
  });
});
