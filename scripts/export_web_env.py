"""Copy Curio's pure-Python environment code into the website, for live physics in the browser.

    uv run python scripts/export_web_env.py

The live pages (apps/web/src/pages/playground.astro and what-if.astro) run the *same* scene
generator and simulator as training, with Pymunk running in Pyodide inside a Web Worker.
This script copies exactly the modules that `curio.data.replay` needs (and nothing that pulls
in pygame or torch) into `apps/web/public/py/curio/`, and writes
`apps/web/public/py/manifest.json`, which the browser loader (apps/web/src/lib/physics.ts and
physics.worker.ts) reads to know which files to fetch and which versions to pin.

The module set is found by following `import` statements from the entry modules below, so a new
dependency of the environment is picked up automatically. The script stops if any copied module
imports something other than the standard library, numpy, pymunk or another copied module at
module level; imports inside functions are allowed only if listed in `LAZY_IMPORTS` (they are
never executed by the browser code).

`apps/web/public/py/curio_web.py` (the small browser-side entry point: request parsing and the
What-if property override) is hand-written and is not touched by this script, but it is listed
in the manifest with its hash like the copied files, so re-run this script after editing it.

Re-run this script whenever a file under packages/curio/curio/{env,data,utils} changes, and
whenever the Pyodide or pymunk pin changes (see scripts/check_pyodide.md). The output is
byte-identical across runs for unchanged sources.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "packages" / "curio"
SRC = PKG_ROOT / "curio"
DEFAULT_OUT = ROOT / "apps" / "web" / "public" / "py"

ENTRY_MODULES: tuple[str, ...] = (
    "curio.env",
    "curio.data.replay",
    "curio.utils.seeding",
)
"""Modules the browser shim imports; their import closure is what gets copied."""

THIRD_PARTY: frozenset[str] = frozenset({"numpy", "pymunk"})
"""Non-stdlib packages the browser provides (numpy built into Pyodide, pymunk via micropip)."""

LAZY_IMPORTS: frozenset[tuple[str, str]] = frozenset({("curio.utils.seeding", "torch")})
"""(module, imported package) pairs allowed only inside a function body. `seed_everything`
imports torch lazily for training code; the browser never calls it."""

PYODIDE_VERSION = "314.0.8"
"""Pyodide release verified in scripts/check_pyodide.md (ABI pyemscripten_2026_0)."""
PYODIDE_INDEX_URL = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"

SHIM = "curio_web.py"
MANIFEST_VERSION = 1


def module_path(name: str) -> Path | None:
    """Source file of a curio module (package __init__ or plain module), or None."""
    parts = name.split(".")
    base = SRC.parent.joinpath(*parts)
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    return None


def parents(name: str) -> list[str]:
    parts = name.split(".")
    return [".".join(parts[:k]) for k in range(1, len(parts))]


def imports_of(path: Path) -> list[tuple[str, bool]]:
    """(imported module, at module level?) for every import in a file.

    `from a.b import c` yields both `a.b` and, when it exists as a curio module, `a.b.c`.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    top = {id(n) for n in tree.body}
    found: list[tuple[str, bool]] = []
    for node in ast.walk(tree):
        at_top = id(node) in top
        if isinstance(node, ast.Import):
            found.extend((alias.name, at_top) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise SystemExit(f"{path}: relative imports are not supported by this exporter")
            mod = node.module or ""
            if mod == "__future__":
                continue
            found.append((mod, at_top))
            if mod.split(".")[0] == "curio":
                for alias in node.names:
                    sub = f"{mod}.{alias.name}"
                    if module_path(sub) is not None:
                        found.append((sub, at_top))
    return found


def closure(entries: tuple[str, ...]) -> list[str]:
    """All curio modules (with their parent packages) needed to import `entries`."""
    stdlib = set(sys.stdlib_module_names)
    seen: set[str] = set()
    queue = [m for e in entries for m in (*parents(e), e)]
    errors: list[str] = []
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        path = module_path(name)
        if path is None:
            raise SystemExit(f"cannot find source of {name} under {SRC}")
        seen.add(name)
        for mod, at_top in imports_of(path):
            root = mod.split(".")[0]
            if root == "curio":
                if not at_top:
                    errors.append(f"{name}: function-level import of {mod} is not followed")
                    continue
                queue.extend(m for m in (*parents(mod), mod) if m not in seen)
            elif root in stdlib or root in THIRD_PARTY:
                continue
            elif not at_top and (name, root) in LAZY_IMPORTS:
                continue
            else:
                where = "module level" if at_top else "inside a function"
                errors.append(f"{name}: imports {mod} ({where}), which the browser cannot load")
    if errors:
        raise SystemExit("refusing to export:\n  " + "\n  ".join(errors))
    return sorted(seen)


def pymunk_pin() -> str:
    text = (PKG_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'"pymunk==([0-9][0-9A-Za-z.]*)"', text)
    if not m:
        raise SystemExit("pymunk is not pinned with == in packages/curio/pyproject.toml")
    return m.group(1)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def environment_constants() -> dict[str, object]:
    """Constants the page needs before Python is loaded (presets, impulse range, world)."""
    sys.path.insert(0, str(PKG_ROOT))
    from curio.env.actions import IMPULSE_RANGE
    from curio.env.generator import RANGES
    from curio.env.scene import FRAME_DT, MAX_OBJ, WORLD_H, WORLD_W, T

    return {
        "impulse_range": list(IMPULSE_RANGE),
        "world": [WORLD_W, WORLD_H],
        "n_frames": T,
        "frame_dt": FRAME_DT,
        "max_objects": MAX_OBJ,
        "presets": {name: asdict(r) for name, r in RANGES.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out: Path = args.out

    modules = closure(ENTRY_MODULES)
    shim = out / SHIM
    if not shim.is_file():
        raise SystemExit(f"{shim} is missing; it is hand-written and must exist before export")

    target = out / "curio"
    if target.exists():
        shutil.rmtree(target)

    files: list[dict[str, object]] = []
    for name in modules:
        src = module_path(name)
        assert src is not None
        rel = src.relative_to(SRC.parent).as_posix()
        data = src.read_bytes()
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        files.append({"path": rel, "bytes": len(data), "sha256": sha256(data)})
    shim_bytes = shim.read_bytes()
    files.append({"path": SHIM, "bytes": len(shim_bytes), "sha256": sha256(shim_bytes)})

    manifest = {
        "version": MANIFEST_VERSION,
        "generator": "scripts/export_web_env.py",
        "pyodide": {"version": PYODIDE_VERSION, "index_url": PYODIDE_INDEX_URL},
        "packages": {"pyodide": ["numpy", "micropip"], "micropip": [f"pymunk=={pymunk_pin()}"]},
        "pymunk_version": pymunk_pin(),
        "entry": SHIM,
        "modules": modules,
        "files": files,
        "env": environment_constants(),
    }
    # newline="\n": LF on every OS, so the manifest is byte-identical on Windows and Linux.
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    total = sum(int(f["bytes"]) for f in files)  # type: ignore[call-overload]
    print(f"wrote {len(files)} files ({total / 1024:.1f} KB) and manifest.json to {out}")
    for f in files:
        print(f"  {f['path']}")


if __name__ == "__main__":
    main()
