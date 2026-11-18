# Does Pymunk in Pyodide match our training engine?

The website wants to compute **ground truth in the browser** with the *same* engine that made
the training data (Pymunk, pinned `pymunk==7.3.1` in `packages/curio/pyproject.toml`). If the
browser engine differs (other version, other float behaviour), "Truth vs Curio" would compare the
model against a slightly different world. This page is the go/no-go check. If it fails, the site
uses the FastAPI fallback (`apps/api`, see `apps/web/README.md`).

## What was verified (2026-11-19) and how

| Fact | Result | Source |
|---|---|---|
| Is pymunk a built-in Pyodide package? | **No.** Not in the package list or in `pyodide-lock.json` of Pyodide 314.0.8 | <https://pyodide.org/en/stable/usage/packages-in-pyodide.html>, <https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide-lock.json> |
| Current stable Pyodide | 314.0.8 (13 Nov 2026): Python 3.14.2, Emscripten 5.0.3, ABI `2026_0` | <https://pyodide.org/en/stable/project/changelog.html>, `info` block of the lock file above |
| ABI tag for Python 3.14 | `pyemscripten_2026_0` (3.13 = `pyemscripten_2025_0`) | <https://pyodide.org/en/stable/development/abi.html> |
| Does PyPI ship a wasm wheel of **our pin**? | **Yes:** `pymunk-7.3.1-cp314-cp314-pyemscripten_2026_0_wasm32.whl` (and a cp313 / `2025_0` one), uploaded 2026-10-11. So `micropip.install("pymunk==7.3.1")` gets the *exact* pinned version, no mismatch. | <https://pypi.org/project/pymunk/7.3.1/#files> (via `https://pypi.org/pypi/pymunk/json`) |
| pymunk's wasm dependency | `cffi>1.14.0` on Emscripten; Pyodide 314.0.8 ships `cffi 2.0.0` built in | PyPI `requires_dist`; lock file |
| Minimal drop test (below), Pyodide 314.0.8 **under Node 24** vs Windows desktop (CPython 3.11, pymunk 7.3.1) | **Bit-identical** (same sha256) | run by the author, see "Results" |
| Full `curio.env` (generate_scene + default action + simulate), 5 presets x 20 seeds, same two setups | Scenes and actions bit-identical (100/100). Trajectories: 77/100 bit-identical, 23/100 differ in the last bits; max abs difference over all frames: 9.7e-13 px (position), 8.1e-13 px/s (velocity), 1.2e-14 rad (angle) | run by the author, see "Results" |

**Not verified (the reader must check):** an actual *browser* run (the HTML page below was not
opened in Chrome/Firefox/Safari by the author; Node runs the same wasm binary, so a match is
expected but not proven), mobile Safari, and comparison against the **Linux** machine that
generates the real datasets (the desktop reference above was Windows).

Interpretation of the 1e-12 differences: Chipmunk computes in IEEE doubles, but `sin`/`cos`/`atan2`
come from different math libraries (MSVC CRT on Windows, glibc on Linux, musl in Emscripten),
which can differ in the last bit. Those 1-ulp differences are 10 orders of magnitude below a
pixel at frame 99, so they are invisible and irrelevant for the site. They do mean **the browser
cannot reproduce a dataset byte-for-byte**, so the site must never claim bit-identical replays
from browser simulation, and all published numbers come from desktop eval output (see the web
README).

## 1. Reference run on the desktop

Save this as `drop_test.py` anywhere (it only needs pymunk, and mirrors `curio.env.simulate`:
`dt = 1/120`, 20 solver iterations, static radius 3, static friction/elasticity 1.0):

```python
import hashlib
import struct
import sys

import pymunk

space = pymunk.Space()
space.gravity = (0.0, -900.0)
space.iterations = 20
for a, b in [((0, 0), (800, 0)), ((0, 0), (0, 600)), ((800, 0), (800, 600)), ((100, 300), (400, 200))]:
    seg = pymunk.Segment(space.static_body, a, b, 3.0)
    seg.friction, seg.elasticity = 1.0, 1.0
    space.add(seg)

bodies = []
for kind, mass, size, pos, angle, fr, el in [
    ("circle", 1.3, 20.0, (150.0, 400.0), 0.0, 0.3, 0.5),
    ("box", 0.8, 25.0, (300.0, 500.0), 0.4, 0.5, 0.2),
    ("circle", 1.9, 30.0, (600.0, 300.0), 0.0, 0.2, 0.7),
]:
    if kind == "circle":
        body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0.0, size))
        shape = pymunk.Circle(body, size)
    else:
        body = pymunk.Body(mass, pymunk.moment_for_box(mass, (2 * size, 2 * size)))
        shape = pymunk.Poly.create_box(body, (2 * size, 2 * size))
    body.position, body.angle = pos, angle
    shape.friction, shape.elasticity = fr, el
    space.add(body, shape)
    bodies.append(body)
bodies[2].apply_impulse_at_world_point((-700.0, 300.0), bodies[2].position)

h = hashlib.sha256()
for step in range(240):  # 2 s at dt = 1/120, same as curio.env.simulate
    space.step(1.0 / 120.0)
    for b in bodies:
        h.update(struct.pack("<6d", b.position.x, b.position.y, b.velocity.x, b.velocity.y,
                             b.angle, b.angular_velocity))

print("python", sys.version.split()[0], "| pymunk", pymunk.version, "| chipmunk",
      pymunk.chipmunk_version)
for i, b in enumerate(bodies):
    print(i, repr(b.position.x), repr(b.position.y), repr(b.angle))
print("sha256", h.hexdigest())
```

Run it from the repo root (so `uv` uses the pinned engine):

```bash
uv run python path/to/drop_test.py
```

Output on Windows 11, CPython 3.11.15, pymunk 7.3.1:

```text
python 3.11.15 | pymunk 7.3.1 | chipmunk 2.0.1-ade7ed72849e60289eefb7a41e79ae6322fefaf3
0 382.01012975692834 230.2375490980013 -10.690437568801253
1 426.4054247747524 217.29460086729972 -0.5117376951808101
2 500.64066823934877 46.88644767367033 5.251549312339858
sha256 1b555bbde0d538f1fa8e7166a8e56658a2775d1845ad1643ba1901cde06f8bd6
```

Also run it on the Linux dataset machine and record that hash next to this one.

## 2. Browser run

Put `index.html` (below) in the **same folder** as `drop_test.py` and serve the folder over HTTP
(`fetch` does not work from `file://`):

```bash
cd path/to/folder
python -m http.server 8000
# open http://localhost:8000/ and wait ~10-20 s for the first load
```

```html
<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <title>Pymunk in Pyodide check</title>
    <script src="https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.js"></script>
  </head>
  <body>
    <pre id="out">loading Pyodide...</pre>
    <script>
      const out = document.getElementById("out");
      const log = (s) => (out.textContent += "\n" + s);
      (async () => {
        try {
          const pyodide = await loadPyodide();
          log("Pyodide " + pyodide.version);
          await pyodide.loadPackage("micropip");
          const micropip = pyodide.pyimport("micropip");
          await micropip.install("pymunk==7.3.1"); // exact pin, same as training
          pyodide.setStdout({ batched: log });
          const code = await (await fetch("drop_test.py")).text();
          await pyodide.runPythonAsync(code);
        } catch (e) {
          log("FAILED: " + e);
        }
      })();
    </script>
  </body>
</html>
```

### Same check without a browser (what the author actually ran)

Node runs the identical wasm build, which makes the check scriptable in CI:

```bash
mkdir pyodide-check && cd pyodide-check
npm init -y && npm install pyodide@314.0.8
```

`run.mjs`:

```js
import { readFileSync } from "node:fs";
import { loadPyodide } from "pyodide";

const pyodide = await loadPyodide();
await pyodide.loadPackage("micropip");
await pyodide.pyimport("micropip").install("pymunk==7.3.1");
pyodide.setStdout({ batched: (s) => console.log(s) });
await pyodide.runPythonAsync(readFileSync(process.argv[2], "utf8"));
```

```bash
node run.mjs path/to/drop_test.py
```

Result on 2026-11-19 (Node 24.14.0, Windows): `python 3.14.2 | pymunk 7.3.1 | chipmunk 2.0.1-ade7ed7...`,
the same three position lines and **the same sha256** as the desktop run.

## 3. Optional: full Curio environment in Pyodide

The drop test is short. The stronger test runs `curio.env` itself: copy every `.py` under
`packages/curio/curio/` into the Pyodide file system at `/home/pyodide/curio/` (with Node:
`pyodide.FS.mkdirTree` + `pyodide.FS.writeFile`; load `numpy` and `pyyaml` with `loadPackage`
first), then run the same script on both sides and compare per-seed hashes of `traj.obs` for a
few seeds per preset:

```python
import hashlib
from curio.env import RANGES, generate_scene, sample_action, simulate
from curio.utils.seeding import action_rng

for preset in sorted(RANGES):
    for seed in range(20):
        scene = generate_scene(seed, RANGES[preset])
        traj = simulate(scene, sample_action(action_rng(seed), scene.n_objects))
        print(preset, seed, hashlib.sha256(repr(scene).encode()).hexdigest()[:12],
              hashlib.sha256(traj.obs.tobytes()).hexdigest()[:12])
```

Author's result (Windows desktop vs Pyodide 314.0.8 in Node): all 100 scene hashes equal; 77/100
obs hashes equal; the other 23 differ by at most ~1e-12 (see the table at the top).

## Pass / fail checklist

- [ ] Browser page prints `Pyodide 314.0.8` (or the version you pinned) and no `FAILED:` line.
- [ ] It prints `pymunk 7.3.1` and the same `chipmunk 2.0.1-ade7ed7...` build string as desktop.
      **Any other pymunk version = fail**, whatever the numbers say.
- [ ] The three position lines match the desktop to at least 9 significant digits
      (bit-identical sha256 is the expected result and was observed under Node).
- [ ] Works in current Chrome, Firefox and Safari (desktop), and one mobile browser.
- [ ] Cold load (Pyodide + numpy + cffi + pymunk) finishes in an acceptable time on a normal
      connection (target: < 15 s; measure it), and a warm load from cache is fast.
- [ ] (Optional, recommended) Section 3: all scene hashes equal and every trajectory within
      1e-6 px of desktop at frame 99.

## Decision

- **All boxes ticked:** ground truth in the browser via Pyodide + `pymunk==7.3.1` from PyPI. Pin the
  Pyodide version in the site (`pyodide@<exact>` in the CDN URL) and re-run this check whenever
  either the Pyodide or the pymunk pin changes; a new Pyodide needs a pymunk wheel for its ABI.
- **Any box fails** (wrong/unavailable pymunk version, positions differ beyond the tolerance, too
  slow, a target browser breaks): use the **FastAPI fallback**, `apps/api` on a small AWS/GCP VM,
  which runs `curio.env.simulate` with the exact desktop environment and returns replay JSON in
  the `scripts/export_replay_json.py` schema. Pre-exported static replays keep the non-interactive
  pages working even if the API is down.
