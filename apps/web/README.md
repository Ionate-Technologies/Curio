# curio.ionatetechnologies.com: website

> **Status:** built as a static Astro site and tested in Chromium. Implemented pages: Home,
> Playground (recorded scenes plus live Pymunk in Pyodide), Truth vs Curio (pre-computed model
> rollouts and an error-over-time chart), Guess the hidden mass, Results and the Research log.
> **Not built:** the Watch Curio experiment page (Milestone 5 visualisation), the Download page
> (Milestone 6), ONNX Runtime Web inference in the browser, the `apps/api` fallback (not needed:
> see "Pyodide go/no-go") and hosting/DNS. Model predictions on the site are pre-computed on a
> desktop machine by `scripts/export_site_data.py`; no model runs in the browser. The rest of
> this README is the original plan, kept for the parts that are not built yet.

## Development

Run from `apps/web` (Node 24, pnpm):

```bash
pnpm install
pnpm dev                 # local dev server
pnpm check               # astro check (TypeScript strict, includes the tests)
pnpm build               # static site in dist/
pnpm preview             # serve dist/

# Smoke tests (Playwright, Chromium). Build first; the config starts `astro preview` itself.
pnpm exec playwright install chromium        # once
pnpm test:e2e                                # all tests, including the live-physics one
pnpm test:e2e --grep-invert @network         # offline: skips the Pyodide download test
SCREENSHOTS=1 pnpm test:e2e --grep screenshot   # full-page screenshots to tests/screenshots/
```

Regenerate the data the site reads (from the repo root; every number on the site comes from
these files):

```bash
uv run python scripts/export_site_data.py                  # replays, predictions, guess items, results.json
uv run python scripts/export_site_data.py --only results   # just src/data/results.json
uv run python scripts/export_site_data.py --only results --active-learned results/active_learned/run3_ind   # the current results.json
uv run python scripts/export_site_experiments.py   # public/experiments/: recorded active-loop runs (~7 min, 4 CPU workers)
uv run python scripts/export_web_env.py    # public/py/: curio modules + manifest for live physics
uv run python scripts/gen_palette.py       # src/lib/palette.ts from curio/env/viewer.py
```

Re-run `export_web_env.py` after any change under `curio/env`, `curio/data` or `curio/utils`,
or to the Pyodide or pymunk pin; the browser loader checks file hashes and refuses stale files.
`public/py/curio_web.py` is hand-written and must exist before that script runs.

- Player API: top of `src/lib/player.ts`. Renderer: `src/lib/render.ts`. Loaders: `src/lib/replay.ts`.
  Live physics: top of `src/lib/physics.ts`.
- Layout primitives (CSS classes): top of `src/styles/global.css`.
- Numbers: `<Metric key="dotted.key" digits={2} unit="px" />`, or `lookupNumber` / `formatNumber` from
  `src/lib/results.ts` in frontmatter. A missing key fails the build. The shape of
  `src/data/results.json` is documented in `src/data/README.md`.
- Styles of pages whose markup is mostly built by a client script (Guess, Playground) are global
  (`<style is:global>`) with a page prefix, because Astro scoping does not reach script-built
  elements.

## Goals

1. Let anyone *see* Curio's world and what Curio predicts, in the browser, with no install.
2. Never show a number that did not come out of an eval run (see "Numbers rule").
3. Stay cheap and static: no server is required for any page except the optional fallback.

## Architecture

| Concern | Choice | Why |
|---|---|---|
| Site | **Astro**, static output | Content pages (research log, results) are Markdown; interactive pages are islands. Static output deploys anywhere. |
| Hosting | **AWS S3 + CloudFront**, deployed by `.github/workflows/deploy-site.yml` on every push to `main` that touches `apps/web` | Static files only; the bucket is private and served through CloudFront. |
| Domain | `CNAME curio -> <distribution>.cloudfront.net` in the `ionatetechnologies.com` DNS zone | Subdomain only; the main site is untouched. |
| Model inference | **ONNX Runtime Web** (WASM backend, WebGPU when available) | Curio's world model exported to ONNX from PyTorch; runs client-side, so no GPU server. |
| Ground truth physics | **Pymunk in Pyodide**: the *same* engine and version as training (`pymunk==7.3.1`) | Truth must come from the engine the model learned from, not a JS re-implementation. |
| Fallback physics | **FastAPI** service in `apps/api` on a small AWS/GCP VM (the team has VPS budget there) | Used only if the Pyodide check fails (below). Runs `curio.env.simulate` and returns replay JSON. |
| Pre-computed scenes | **Replay JSON** from `scripts/export_replay_json.py` | Instant load, no Python in the browser for passive pages. |
| Rendering | **Canvas 2D at 60 fps**, colours from `curio/env/viewer.py` | 60 fps equals the recorded frame rate (dt = 1/120 s, every 2nd step recorded), so playback is real time. |

### Pyodide go/no-go

`scripts/check_pyodide.md` is the check. Summary as of 2026-11-19: pymunk is *not* a built-in
Pyodide package, but PyPI ships `pymunk-7.3.1` wasm wheels for Pyodide's current ABI
(`pyemscripten_2026_0`, Pyodide 314.x), so the exact pin installs with `micropip`. Under Node,
Pyodide 314.0.8 reproduced a desktop drop test bit-for-bit and full Curio trajectories to within
~1e-12 px. **Real-browser check (2026-11-19, go):** in headless Chromium 159 (Playwright), the
Playground loaded Pyodide 314.0.8 from jsDelivr, installed pymunk 7.3.1 with micropip and
simulated the dataset's push for scene `train`/seed 3; the result matched the exported replay
exactly at the replay's 3 decimals (`tests/smoke.spec.ts`, tagged `@network`). A one-off
full-precision comparison of the raw observations (`simulate(...).obs`, float64) for `train`
seeds 3 and 23 and `ood_objects` seed 0 against a desktop (Windows, CPython 3.11) run found them
bit-identical. Other browsers (Firefox, Safari, mobile) have not been checked. `apps/api` is
therefore not built; it remains the fallback if a browser fails the check.

Startup cost matters: Pyodide + numpy + pymunk is several MB. Load it lazily, only on pages that
need live physics (Playground, Watch Curio experiment), and show the replay JSON immediately
while it loads.

## Replay JSON (data contract)

Produced by `uv run python scripts/export_replay_json.py --seed S --preset P --out file.json`
(core: `curio.data.replay.build_replay`). Version 1:

```jsonc
// example values; one object/static shown per list
{
  "version": 1,
  "meta": {
    "seed": 3, "preset": "train",
    "dt": 0.008333, "record_every": 2, "fps": 60.0, "n_frames": 100,
    "world": [800, 600], "gravity": [0, -900],
    "engine": "pymunk", "engine_version": "7.3.1"
  },
  "statics": [{"kind": 0, "x1": 0, "y1": 0, "x2": 800, "y2": 0}],   // 0 floor 1 wall 2 ramp 3 ceiling
  "objects": [{"id": 0, "shape": "box", "size": 35.0}],              // size = radius or half-side
  "action": {"object_id": 2, "angle": 4.02, "magnitude": 512.3},     // or null: no impulse
  "frames": [[[x, y, angle], ...per object], ...per frame],
  "velocities": [[[vx, vy, omega], ...], ...],                       // optional (--include-velocities)
  "contacts": [[frame, object_id], ...],                             // a collision began before that frame
  "hidden": [{"mass": 1.37, "friction": 0.23, "elasticity": 0.66}]  // optional (--no-include-hidden drops it)
}
```

- World units, **y up**, origin bottom-left; the Canvas renderer flips y (`screenY = H - y`).
- Angles in radians, counter-clockwise; they are *not* wrapped (a spinning object's angle grows).
- Only real objects are listed; `objects[i]`, `frames[t][i]`, `hidden[i]` all mean slot `i`, which
  is also the palette index.
- `hidden` are **ground-truth labels** for scoring the "guess the hidden mass" game. They are never
  model inputs. Pages that must not leak them (e.g. Truth vs Curio before the reveal) should load
  replays exported with `--no-include-hidden`, because anything shipped to the browser is visible.
- Size: about 15-20 KB per replay with 3 decimals (no velocities); gzip/brotli roughly halves it.
- Bump `version` on any breaking change; the loader must reject unknown versions.

Model predictions for overlays use the same `frames` layout ([K] ensemble members of
`[T][n][x, y, angle]`) in a sibling file; the format is fixed when M3 lands.

## Rendering

The Canvas renderer mirrors `curio/env/viewer.py` (`draw_frame`) so desktop screenshots and the
site look the same:

- Palette (object slot 0..5): `#e66101` orange, `#3b82f6` blue, `#16a34a` green, `#db2777` pink,
  `#eab308` yellow, `#7c3aed` violet. Background `#f8f7f4`; floor/walls/ceiling `#44403c`;
  ramps `#78716c`; outlines `#1c1917`; impulse arrow `#dc2626`. **Copy these from
  `viewer.py` (`OBJECT_COLOURS` etc.); never pick new ones.** Ideally generate a
  `src/lib/palette.ts` from the Python constants in the export step.
- Statics are lines `2 * 3 px` thick (Pymunk segment radius 3) with round caps.
- Circles show a radius line for rotation; boxes are rotated squares.
- True path so far: same colour, alpha 90/255. Predicted ghosts: outline + path, alpha 110/255,
  one per ensemble member (5 members later = visible uncertainty).
- Impulse arrow only at frame 0.
- `requestAnimationFrame` with a fixed 60 Hz frame clock (advance by elapsed time, not per rAF
  callback, so 120 Hz screens do not play at double speed).

## Pages and milestones

A page ships only when its milestone's eval output exists. Until then it is hidden, not faked.

| Page | Unlocked by | Content |
|---|---|---|
| **Research log** | week 1 | Dated Markdown posts (`src/content/log/`): what we tried, what failed, plots from eval output. |
| **Playground** | M1 (environment) | Pick a seed/preset, drag to aim an impulse, watch true physics (Pyodide, or API fallback). Replays pre-loaded for instant start. |
| **Truth vs Curio** | M3 (first world model) | Same scene, true trajectory vs model rollout ghosts, scrub frames, error vs time plot. |
| **Guess the hidden mass** | M4 (hidden-property inference) | Visitor watches an experiment and guesses mass/friction/elasticity; then sees the truth and Curio's estimate. Uses `hidden`. |
| **Watch Curio experiment** | M5 (active experimentation) | Curio chooses impulses to reduce its uncertainty; shows ensemble ghosts tightening experiment by experiment. |
| **Results** | M5 | Tables and plots: in-distribution and each OOD split vs baselines. |
| **Download** | M6 (release) | Model weights (ONNX + PyTorch), dataset links, code, citation. |

## Numbers rule

**Every number on the site is generated from eval output, never typed by hand.** Eval scripts
write JSON (metrics, per-split tables, plot data) to a results folder; a build step copies them
into `src/data/` and pages import them. A number in Markdown prose must come from a component
that reads that JSON (e.g. `<Metric key="ood_mass.rollout_mse_t50" />`). CI fails the build if a
referenced key is missing. Each results file records the git commit, config and seed list that
produced it, shown in a footnote on the page.

## Proposed layout

```text
apps/web/
  README.md                 this plan
  astro.config.mjs
  package.json
  public/
    replays/                exported replay JSON (generated, not hand-edited)
    models/                 ONNX files (generated, M3+)
    pyodide/                optional self-hosted Pyodide (else jsDelivr CDN, pinned version)
  src/
    data/                   eval output JSON copied in at build time (generated)
    content/log/            research log posts (Markdown)
    lib/
      palette.ts            colours, generated from curio/env/viewer.py
      replay.ts             replay JSON types + loader (validates version)
      render.ts             Canvas 2D renderer (mirror of viewer.draw_frame)
      physics.ts            Pyodide/pymunk loader, with apps/api fallback
      model.ts              ONNX Runtime Web session + rollout
    components/             ReplayPlayer, Metric, GhostToggle, ...
    pages/
      index.astro
      playground.astro      M1
      truth-vs-curio.astro  M3
      guess.astro           M4
      experiment.astro      M5
      results.astro         M5
      log/[...slug].astro   week 1
      download.astro        M6
apps/api/                   only if the Pyodide check fails: FastAPI, POST /simulate -> replay JSON
```
