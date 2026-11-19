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
 * - Browsers: see the projects in playwright.config.ts (Chromium runs all of this; Firefox,
 *   WebKit and WebKit at phone size run the browser-dependent parts).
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
  // Playback pauses while the player is off screen (it is below the first screen on a phone).
  await page.locator("#home-player canvas").scrollIntoViewIfNeeded();
  const frame = async () => Number((await counter.textContent())?.split("/")[0]?.trim());
  const first = await frame();
  await expect.poll(frame, { timeout: 5_000 }).not.toBe(first);
});

test("Truth vs Curio switches models and draws the error chart", async ({ page }) => {
  await page.goto("/truth-vs-curio/");
  const chart = page.locator("#tvc-chart svg[role=img]");
  await expect(chart).toBeVisible();
  // The chart's SVG is drawn empty first and its lines arrive with the scene's data.
  await expect.poll(() => chart.locator("path, polyline").count()).toBeGreaterThanOrEqual(3);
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

// --- Watch Curio experiment and Gallery (recorded runs; data from export_site_experiments.py
// and export_site_data.py) ---

const RECORDED_PAGES = [
  { path: "/experiment/", name: "experiment" },
  { path: "/gallery/", name: "gallery" },
] as const;

async function settleRecorded(page: Page, path: string): Promise<void> {
  await page.waitForLoadState("networkidle");
  if (path === "/experiment/") {
    await expect(page.locator("#xp-player-a [data-player-counter]")).not.toHaveText("-- / --", { timeout: 15_000 });
    await expect(page.locator("#xp-error svg[role=img]")).toBeVisible();
  }
  if (path === "/gallery/") {
    await expect(page.locator("#gal-grid [data-player-counter]").first()).not.toHaveText("-- / --", { timeout: 15_000 });
  }
}

for (const scheme of ["light", "dark"] as const) {
  test.describe(`recorded pages (${scheme})`, () => {
    test.use({ colorScheme: scheme });
    for (const p of RECORDED_PAGES) {
      test(`${p.name} loads cleanly`, async ({ page, baseURL }) => {
        const problems = watch(page, baseURL!);
        await page.goto(p.path);
        await settleRecorded(page, p.path);
        await expect(page.locator("h1")).toHaveCount(1);
        expect(problems).toEqual([]);
      });
    }
  });
}

test.describe("recorded pages at phone width", () => {
  test.use({ viewport: { width: 360, height: 740 } });
  for (const p of RECORDED_PAGES) {
    test(`${p.name} has no horizontal scroll at 360 px`, async ({ page }) => {
      await page.goto(p.path);
      await settleRecorded(page, p.path);
      expect(await horizontalOverflow(page)).toBeLessThanOrEqual(0);
    });
  }
});

test("Watch Curio experiment steps rounds and switches strategies", async ({ page }) => {
  await page.goto("/experiment/");
  await settleRecorded(page, "/experiment/");
  const label = page.locator("#xp-round-label");
  await expect(label).toContainText("Round 0");
  await expect(page.locator(".xp__col[data-side=a] [data-push]")).toContainText("before any push");
  await page.locator("#xp-next").click();
  await expect(label).toContainText("Round 1");
  await expect(page).toHaveURL(/round=1/);
  await expect(page.locator(".xp__col[data-side=a] [data-push]")).toContainText("pushed the");
  // One mass row per object, with the estimate and the true mass as text.
  const rows = page.locator(".xp__col[data-side=b] .xp-mass__row");
  expect(await rows.count()).toBeGreaterThanOrEqual(3);
  await expect(rows.first()).toContainText(/estimate \d/);
  await expect(rows.first()).toContainText(/true \d/);
  await page.locator("#xp-a").selectOption("random");
  await expect(page).toHaveURL(/left=random/);
  await expect(page.locator(".xp__col[data-side=a] [data-title]")).toHaveText("Random");
  await page.locator("#xp-scene").selectOption({ index: 1 });
  await expect(label).toContainText("Round 0");
  expect(await page.locator("#xp-error polyline").count()).toBe(2);
  await expect(page.locator("#xp-status")).toBeHidden();
  // Summary table rendered at build time, with numbers.
  const cells = await page.locator(".xp__table td").allTextContents();
  expect(cells.filter((t) => /\d/.test(t)).length).toBeGreaterThanOrEqual(10);
});

test("Gallery filters by preset and loads players lazily", async ({ page }) => {
  await page.goto("/gallery/");
  const cards = page.locator("#gal-grid > li");
  const total = await cards.count();
  expect(total).toBeGreaterThanOrEqual(20);
  await page.locator('input[name="gal-preset"][value="ood_mass"]').check({ force: true });
  await expect(page).toHaveURL(/preset=ood_mass/);
  const visible = page.locator("#gal-grid > li:not([hidden])");
  expect(await visible.count()).toBeGreaterThan(0);
  expect(await visible.count()).toBeLessThan(total);
  expect(await page.locator('#gal-grid > li:not([hidden])[data-preset]:not([data-preset="ood_mass"])').count()).toBe(0);
  await expect(visible.first().locator("[data-player-counter]")).not.toHaveText("-- / --", { timeout: 15_000 });
  await page.locator('input[name="gal-preset"][value="all"]').check({ force: true });
  expect(await page.locator("#gal-grid > li:not([hidden])").count()).toBe(total);
});

test.describe("screenshots of recorded pages", () => {
  test.skip(!process.env.SCREENSHOTS, "set SCREENSHOTS=1 to write screenshots");
  for (const scheme of ["light", "dark"] as const) {
    for (const width of [1280, 390] as const) {
      for (const p of RECORDED_PAGES) {
        test(`screenshot ${p.name} ${width} ${scheme}`, async ({ page }) => {
          mkdirSync(SCREENSHOT_DIR, { recursive: true });
          await page.emulateMedia({ colorScheme: scheme });
          await page.setViewportSize({ width, height: 900 });
          await page.goto(p.name === "experiment" ? `${p.path}?round=3` : p.path);
          await settleRecorded(page, p.path);
          await page.waitForTimeout(800);
          await page.screenshot({ path: join(SCREENSHOT_DIR, `${p.name}-${width}-${scheme}.png`), fullPage: true });
        });
      }
    }
  }
});

// --- Live pages in the physics Web Worker (What if, Playground drag) ---------------------------

/** Screen point of object `i` at frame 0 of a player's replay. */
async function objectOnCanvas(page: Page, playerId: string, i: number): Promise<{ x: number; y: number }> {
  return page.evaluate(
    ([id, k]) => {
      const el = document.getElementById(id) as HTMLElement & {
        player: { getReplay(): { frames: number[][][] } | null; canvas: HTMLCanvasElement };
      };
      const r = el.player.getReplay();
      const c = el.player.canvas.getBoundingClientRect();
      const scale = Math.min(c.width / 800, c.height / 600);
      const p = r!.frames[0]![k]!;
      return { x: c.left + p[0]! * scale, y: c.top + c.height - p[1]! * scale };
    },
    [playerId, i] as [string, number],
  );
}

async function dragFrom(page: Page, from: { x: number; y: number }, dx: number, dy: number): Promise<void> {
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  for (let k = 1; k <= 8; k++) await page.mouse.move(from.x + (dx * k) / 8, from.y + (dy * k) / 8);
  await page.mouse.up();
}

/** Records the longest gap between 10 ms timer ticks on the page (main-thread stalls). */
async function watchMainThread(page: Page): Promise<() => Promise<number>> {
  await page.evaluate(() => {
    const w = window as unknown as { __gap: { max: number; last: number } };
    w.__gap = { max: 0, last: performance.now() };
    setInterval(() => {
      const now = performance.now();
      w.__gap.max = Math.max(w.__gap.max, now - w.__gap.last);
      w.__gap.last = now;
    }, 10);
  });
  return () => page.evaluate(() => (window as unknown as { __gap: { max: number } }).__gap.max);
}

test("What if falls back to a recorded scene when the Python runtime cannot load", async ({ page }) => {
  // Blocks the CDN, so this needs no network and runs everywhere.
  await page.route(/cdn\.jsdelivr\.net/, (route) => route.abort());
  await page.goto("/what-if/");
  await expect(page.locator("#wi-status")).toContainText("could not load", { timeout: 30_000 });
  await expect(page.locator("#wi-retry")).toBeVisible();
  await expect(page.locator("#wi-b [data-player-message]")).toContainText("needs live physics");
  await expect(page.locator("#wi-now")).toContainText("recorded scene");
  // No world B: its controls are hidden rather than left disabled, and world A's caption no
  // longer mentions world B's dashed outline.
  await expect(page.locator("#wi-controls")).toBeHidden();
  await expect(page.locator("#wi-buttons")).toBeHidden();
  await expect(page.locator("#wi-offline")).toBeVisible();
  await expect(page.locator("#wi-a figcaption")).not.toContainText("Dashed");
  await expect(page.locator("#wi-b figcaption")).not.toContainText("Dashed");
  const counter = page.locator("#wi-a [data-player-counter]");
  await expect(counter).not.toHaveText("-- / --");
  await page.locator("#wi-a canvas").scrollIntoViewIfNeeded();
  const frame = async () => Number((await counter.textContent())?.split("/")[0]?.trim());
  const f0 = await frame();
  await expect.poll(frame, { timeout: 5_000 }).not.toBe(f0);
});

test("Playground shows a clear message when the Python runtime cannot load", async ({ page }) => {
  await page.route(/cdn\.jsdelivr\.net/, (route) => route.abort());
  await page.goto("/playground/");
  await expect(page.locator("[data-player-counter]").first()).not.toHaveText("-- / --", { timeout: 15_000 });
  await expect(page.locator("#pg-status")).toContainText("could not start", { timeout: 30_000 });
  await expect(page.locator("#pg-start")).toHaveText("Try again");
  await expect(page.locator("#pg-now")).toContainText("Recorded scene");
});

test.describe("in a browser that cannot run live physics", () => {
  // No WebAssembly, like Safari in Lockdown Mode. Nothing is downloaded from the CDN.
  test.beforeEach(async ({ page }) => {
    await page.addInitScript(() => {
      delete (globalThis as { WebAssembly?: unknown }).WebAssembly;
    });
    await page.route(/cdn\.jsdelivr\.net/, (route) => route.abort());
  });

  test("Playground says so, offers no retry and keeps the recorded scenes", async ({ page }) => {
    await page.goto("/playground/");
    await expect(page.locator("#pg-status")).toContainText("cannot run in this browser", { timeout: 30_000 });
    await expect(page.locator("#pg-status")).toContainText("WebAssembly");
    await expect(page.locator("#pg-start")).toBeHidden();
    await expect(page.locator("#pg-now")).toContainText("Recorded scene");
    const counter = page.locator("#pg-player [data-player-counter]");
    await expect(counter).not.toHaveText("-- / --", { timeout: 15_000 });
  });

  test("Playground names module workers when the browser has no module workers", async ({ page }) => {
    // Like Firefox before 114: the Worker constructor ignores { type: "module" } without reading it.
    await page.addInitScript(() => {
      const Native = globalThis.Worker;
      globalThis.Worker = class extends Native {
        constructor(url: string | URL) {
          super(url);
        }
      };
      (globalThis as { WebAssembly?: unknown }).WebAssembly = {}; // present, so the worker check is reached
    });
    await page.goto("/playground/");
    await expect(page.locator("#pg-status")).toContainText("cannot run module Web Workers", { timeout: 30_000 });
    await expect(page.locator("#pg-start")).toBeHidden();
  });

  test("What if says so, offers no retry and plays a recorded scene in world A", async ({ page }) => {
    await page.goto("/what-if/");
    await expect(page.locator("#wi-status")).toContainText("cannot run in this browser", { timeout: 30_000 });
    await expect(page.locator("#wi-retry")).toBeHidden();
    await expect(page.locator("#wi-b [data-player-message]")).toContainText("needs live physics");
    await expect(page.locator("#wi-now")).toContainText("recorded scene");
    const counter = page.locator("#wi-a [data-player-counter]");
    await expect(counter).not.toHaveText("-- / --");
    await page.locator("#wi-a canvas").scrollIntoViewIfNeeded();
    const frame = async () => Number((await counter.textContent())?.split("/")[0]?.trim());
    const f0 = await frame();
    await expect.poll(frame, { timeout: 5_000 }).not.toBe(f0);
  });
});

for (const scheme of ["light", "dark"] as const) {
  test(`What if (${scheme}) loads cleanly without live physics and fits 360 px`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await page.route(/cdn\.jsdelivr\.net/, (route) => route.abort());
    const problems: string[] = [];
    page.on("pageerror", (err) => problems.push(`pageerror: ${err.message}`));
    await page.setViewportSize({ width: 360, height: 740 });
    await page.goto("/what-if/");
    await expect(page.locator("h1")).toHaveCount(1);
    await expect(page.locator("#wi-status")).toContainText("could not load", { timeout: 30_000 });
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(0);
    expect(problems).toEqual([]);
  });
}

test(
  "What if runs one drag push in two worlds that differ in one property",
  { tag: "@network" },
  async ({ page }) => {
    test.setTimeout(300_000);
    await page.goto("/what-if/");
    const gap = await watchMainThread(page);
    await expect(page.locator("#wi-status")).toContainText(/Ready|could not load/, { timeout: 240_000 });
    await expect(page.locator("#wi-status")).toContainText("pymunk 7.3.1");
    await expect(page.locator("#wi-compare")).toContainText("in world B", { timeout: 30_000 });

    await page.locator("#wi-a canvas").scrollIntoViewIfNeeded();
    await dragFrom(page, await objectOnCanvas(page, "wi-a", 0), 110, -30);
    await expect(page.locator("#wi-diff")).toBeVisible({ timeout: 30_000 });
    await expect(page.locator("#wi-now")).toContainText("your push");

    const worlds = await page.evaluate(() => {
      type R = { frames: number[][][]; action: unknown; hidden?: Record<string, number>[] };
      type P = { getReplay(): R | null };
      const ra = (document.getElementById("wi-a") as unknown as { player: P }).player.getReplay()!;
      const rb = (document.getElementById("wi-b") as unknown as { player: P }).player.getReplay()!;
      const last = ra.frames.length - 1;
      const start = ra.frames[0]![0]!;
      const end = ra.frames[last]![0]!;
      const differing = ra.hidden!.flatMap((h, i) =>
        ["mass", "friction", "elasticity"].filter((k) => h[k] !== rb.hidden![i]![k]).map((k) => `${i}.${k}`),
      );
      return {
        pushed: ra.action !== null,
        sameAction: JSON.stringify(ra.action) === JSON.stringify(rb.action),
        moved: Math.hypot(end[0]! - start[0]!, end[1]! - start[1]!),
        differing,
      };
    });
    expect(worlds.pushed).toBe(true);
    expect(worlds.sameAction).toBe(true);
    expect(worlds.differing).toEqual(["0.mass"]);
    expect(worlds.moved).toBeGreaterThan(5);

    // Both worlds play in step.
    await page.waitForTimeout(500);
    const frames = await page.evaluate(() =>
      ["wi-a", "wi-b"].map(
        (id) => (document.getElementById(id) as unknown as { player: { getFrame(): number } }).player.getFrame(),
      ),
    );
    expect(frames[0]).toBe(frames[1]);
    expect(frames[0]).toBeGreaterThan(0);
    // The worker keeps the page responsive: no main-thread stall anywhere near a load or a run.
    expect(await gap()).toBeLessThan(500);
  },
);

test(
  "Playground drag push runs live in the worker and keeps the page responsive",
  { tag: "@network" },
  async ({ page }) => {
    test.setTimeout(300_000);
    await page.goto("/playground/");
    await expect(page.locator("[data-player-counter]").first()).not.toHaveText("-- / --", { timeout: 15_000 });
    const gap = await watchMainThread(page);
    await expect(page.locator("#pg-status")).toContainText(/Ready|could not start/, { timeout: 240_000 });
    await expect(page.locator("#pg-status")).toContainText("pymunk 7.3.1");

    await page.locator("#pg-player canvas").scrollIntoViewIfNeeded();
    await page.evaluate(() => {
      const p = (document.getElementById("pg-player") as unknown as { player: { pause(): void; setFrame(t: number): void } })
        .player;
      p.pause();
      p.setFrame(0);
    });
    await dragFrom(page, await objectOnCanvas(page, "pg-player", 0), 120, -40);
    await expect(page.locator("#pg-now")).toContainText("your push", { timeout: 30_000 });
    const moved = await page.evaluate(() => {
      const r = (document.getElementById("pg-player") as unknown as { player: { getReplay(): { frames: number[][][] } } })
        .player.getReplay();
      const a = r.frames[0]![0]!;
      const b = r.frames[r.frames.length - 1]![0]!;
      return Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!);
    });
    expect(moved).toBeGreaterThan(5);

    // Hidden properties stay hidden until asked for.
    await expect(page.locator("#pg-hidden")).toBeHidden();
    await page.locator("#pg-show-hidden").check();
    await expect(page.locator("#pg-hidden-body tr").first()).toBeVisible();

    await page.locator("#pg-random").click();
    await expect(page.locator("#pg-now")).toContainText("no push", { timeout: 30_000 });
    // The recorded-scene dropdown no longer claims the old recorded scene is on screen.
    await expect(page.locator("#pg-recorded")).toHaveValue("");
    await expect(page.locator("#pg-recorded option:checked")).toHaveText("Not a recorded scene");
    expect(await gap()).toBeLessThan(500);
  },
);

// --- Reading path: How it works, Glossary, "Step n" lines and "Next" links -------------------------

const LEARN_PAGES = [
  { path: "/how-it-works/", name: "how-it-works" },
  { path: "/glossary/", name: "glossary" },
] as const;

/** The reading path, in the order of TOUR in src/lib/site.ts. */
const TOUR_PATHS = [
  "/",
  "/how-it-works/",
  "/what-if/",
  "/playground/",
  "/gallery/",
  "/truth-vs-curio/",
  "/guess/",
  "/experiment/",
  "/results/",
  "/log/",
  "/glossary/",
] as const;

for (const scheme of ["light", "dark"] as const) {
  test.describe(`reading-path pages (${scheme})`, () => {
    test.use({ colorScheme: scheme });
    for (const p of LEARN_PAGES) {
      test(`${p.name} loads cleanly`, async ({ page, baseURL }) => {
        const problems = watch(page, baseURL!);
        await page.goto(p.path);
        await page.waitForLoadState("networkidle");
        await expect(page.locator("h1")).toHaveCount(1);
        await expect(page.locator("[data-why-here]")).toHaveCount(1);
        expect(problems).toEqual([]);
      });
    }
  });
}

test.describe("reading-path pages at phone width", () => {
  test.use({ viewport: { width: 360, height: 740 } });
  for (const p of LEARN_PAGES) {
    test(`${p.name} has no horizontal scroll at 360 px`, async ({ page }) => {
      await page.goto(p.path);
      await page.waitForLoadState("networkidle");
      expect(await horizontalOverflow(page)).toBeLessThanOrEqual(0);
    });
  }
});

test("How it works is first in the navigation and linked from the home page's first screen", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/");
  await expect(page.locator(".site-nav a").first()).toHaveText("How it works");
  const cta = page.locator('main a[href$="/how-it-works/"]').first();
  await expect(cta).toBeInViewport();
  await cta.click();
  await expect(page).toHaveURL(/\/how-it-works\/$/);
  await expect(page.locator("h1")).toHaveText("How Curio works");
});

test("How it works plays a recorded scene, draws its diagrams and its results chart", async ({ page }) => {
  await page.goto("/how-it-works/");
  await expect(page.locator("#hiw-player [data-player-counter]")).not.toHaveText("-- / --", { timeout: 15_000 });
  for (const id of ["world-model", "world", "seen-hidden", "predict", "infer", "experiment", "choose", "found", "limits"]) {
    await expect(page.locator(`h2#${id}`)).toHaveCount(1);
  }
  expect(await page.locator(".roll__step").count()).toBe(4);
  expect(await page.locator(".loop__step").count()).toBe(4);
  const chart = page.locator("#hiw-mass svg[role=img], .hiw-chart svg[role=img]").first();
  await expect(chart).toBeVisible();
  // Numbers in the findings come from results.json (formatted as percentages).
  await expect(page.locator(".hiw-findings")).toContainText(/\d+(\.\d)?%/);
});

test("the Next links walk the whole reading path in order", async ({ page }) => {
  const visited: string[] = [];
  await page.goto("/");
  for (let k = 0; k < TOUR_PATHS.length; k++) {
    const path = new URL(page.url()).pathname;
    visited.push(path);
    if (path !== "/") await expect(page.locator("[data-why-here]")).toContainText(`Step ${k} of ${TOUR_PATHS.length - 1}`);
    const next = page.locator("[data-tour-next]");
    await expect(next).toHaveCount(1);
    if (k === TOUR_PATHS.length - 1) {
      // The last stop points back to the start of the explainer.
      await expect(next).toHaveAttribute("href", /\/how-it-works\/$/);
      break;
    }
    await Promise.all([page.waitForURL((u) => u.pathname !== path), next.click()]);
  }
  expect(visited).toEqual([...TOUR_PATHS]);
});

test("research log posts read in order and the last one leads on to the glossary", async ({ page }) => {
  await page.goto("/log/");
  await expect(page.locator(".post__num").first()).toContainText("Post 1 of");
  await page.locator('main .post__title a[href*="/log/0"]').first().click();
  await expect(page).toHaveURL(/\/log\/01-/);
  let posts = 1;
  while ((await page.locator("[data-log-next]").count()) > 0) {
    const before = page.url();
    await Promise.all([page.waitForURL((u) => u.href !== before), page.locator("[data-log-next]").click()]);
    posts += 1;
    expect(posts).toBeLessThan(50);
  }
  expect(posts).toBeGreaterThanOrEqual(7);
  await expect(page.locator("[data-tour-next]")).toHaveAttribute("href", /\/glossary\/$/);
});

test("every glossary link on the site points to an entry that exists", async ({ page }) => {
  const targets = new Set<string>();
  for (const path of [...TOUR_PATHS, "/log/05-why-disagreement-ignored-unpushed-objects/"]) {
    await page.goto(path);
    const hrefs = await page.locator('main a[href*="/glossary/#"]').evaluateAll((as) =>
      as.map((a) => new URL((a as HTMLAnchorElement).href).hash.slice(1)),
    );
    hrefs.forEach((h) => targets.add(h));
  }
  expect(targets.size).toBeGreaterThan(30);
  await page.goto("/glossary/");
  const missing: string[] = [];
  for (const id of targets) {
    if ((await page.locator(`[id="${id}"]`).count()) !== 1) missing.push(id);
  }
  expect(missing).toEqual([]);
});

test.describe("screenshots of reading-path pages", () => {
  test.skip(!process.env.SCREENSHOTS, "set SCREENSHOTS=1 to write screenshots");
  for (const scheme of ["light", "dark"] as const) {
    for (const width of [1280, 390] as const) {
      for (const p of [...LEARN_PAGES, { path: "/", name: "home" }] as const) {
        test(`screenshot ${p.name} ${width} ${scheme}`, async ({ page }) => {
          mkdirSync(SCREENSHOT_DIR, { recursive: true });
          await page.emulateMedia({ colorScheme: scheme });
          await page.setViewportSize({ width, height: 900 });
          await page.goto(p.path);
          await page.waitForLoadState("networkidle");
          await page.waitForTimeout(800);
          await page.screenshot({ path: join(SCREENSHOT_DIR, `${p.name}-${width}-${scheme}.png`), fullPage: true });
        });
      }
    }
  }
});

test("on a phone the navigation sits behind a Menu button that works by keyboard", async ({ page, browserName }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  const toggle = page.locator(".site-nav__toggle");
  const list = page.locator(".site-nav__list");
  // The desktop row is not displayed; the Menu button is, and the links start hidden.
  await expect(page.locator(".site-nav__row")).toBeHidden();
  await expect(toggle).toBeVisible();
  await expect(toggle).toHaveText(/Menu/);
  await expect(list).toBeHidden();
  const box = await toggle.boundingBox();
  expect(box && box.height >= 40).toBeTruthy();
  expect(await horizontalOverflow(page)).toBeLessThanOrEqual(0);

  // Keyboard: focus the button, open it with Enter, and the links are reachable.
  await toggle.focus();
  await page.keyboard.press("Enter");
  await expect(list).toBeVisible();
  await expect(page.locator(".site-nav__menu")).toHaveAttribute("open", "");
  await expect(list.locator("a").first()).toHaveText("How it works");
  // WebKit's default (Safari without "Press Tab to highlight each item") skips every link on Tab,
  // on every site, and Playwright's WebKit build has no key that overrides it. There, check the
  // link takes focus instead; Escape from inside the menu is tested the same way below.
  if (browserName === "webkit") await list.locator("a").first().focus();
  else await page.keyboard.press("Tab");
  await expect(list.locator("a").first()).toBeFocused();
  // Escape closes it and returns focus to the button.
  await page.keyboard.press("Escape");
  await expect(list).toBeHidden();
  await expect(toggle).toBeFocused();

  // A link in the menu navigates.
  await toggle.click();
  await Promise.all([page.waitForURL(/\/how-it-works\/$/), list.locator("a").first().click()]);
  await expect(page.locator('.site-nav__list a[aria-current="page"]')).toHaveText("How it works");
});

test("on a wide screen the navigation is one visible row with no Menu button", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/");
  await expect(page.locator(".site-nav__toggle")).toBeHidden();
  await expect(page.locator(".site-nav__row a").first()).toBeVisible();
});

test("research log links are root-relative, so they work with or without a trailing slash", async ({ page }) => {
  for (const slug of ["04-first-active-loop-negative-result", "05-why-disagreement-ignored-unpushed-objects"]) {
    await page.goto(`/log/${slug}`);
    const relative = await page.locator("main article a[href^='..'], main a[href^='../']").count();
    expect(relative).toBe(0);
    await expect(page.locator('main a[href="/log/06-rerun-with-independent-members/"]').first()).toHaveCount(1);
  }
});

test("each strategy has one display name across pages", async ({ page }) => {
  for (const path of ["/how-it-works/", "/experiment/", "/results/"]) {
    await page.goto(path);
    await expect(page.locator("main")).toContainText("Simple rule (heuristic)");
  }
});
