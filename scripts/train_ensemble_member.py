"""Train one INDEPENDENT ensemble member: the whole lineage from scratch under one seed.

    uv run python scripts/train_ensemble_member.py --seed 11 --out runs/ens_ind/s11

The first ensemble (runs/ens/m1..m4) continued every member from the same `runs/ctx/best.pt`,
so the members shared almost all of their weights and their disagreement badly understated the
model's real uncertainty (90% intervals covered 27-41% of outcomes). Ensemble disagreement only
measures epistemic uncertainty if the members are independent draws of the training procedure.
So each member here repeats all three stages with its own seed and no shared checkpoint:

    1. graph dynamics from random init        (configs/graph.yaml)
    2. context encoder, warm-started from 1   (configs/context.yaml)
    3. impulse-response head, continued from 2 (configs/context_impulse.yaml)

Every member gets the same step budget per stage; the wall-clock caps are lifted so that a busy
machine cannot give members different amounts of training. The member to use is
`<out>/ctx_imp/last.pt`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
NO_TIME_CAP = "100000"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--graph-steps", type=int, default=8000)
    p.add_argument("--ctx-steps", type=int, default=2500)
    p.add_argument("--imp-steps", type=int, default=2000)
    a = p.parse_args()

    common = ["--seed", str(a.seed), "--max-minutes", NO_TIME_CAP]
    threads = ["--set", f"train.num_threads={a.threads}"]
    graph, ctx, imp = a.out / "graph", a.out / "ctx", a.out / "ctx_imp"

    def stage(script: str, config: str, out: Path, steps: int, extra: list[str]) -> None:
        if (out / "last.pt").exists() and (out / "DONE").exists():
            print(f"skip {out}: already done", flush=True)
            return
        run(
            [sys.executable, str(SCRIPTS / script), "--config", config, "--out", str(out)]
            + common
            + ["--max-steps", str(steps)]
            + threads
            + extra
        )
        (out / "DONE").write_text("ok\n", encoding="utf-8")

    stage("train.py", "configs/graph.yaml", graph, a.graph_steps, [])
    stage(
        "train_context.py",
        "configs/context.yaml",
        ctx,
        a.ctx_steps,
        ["--set", f"context.warm_start={(graph / 'best.pt').as_posix()}"],
    )
    stage(
        "train_context.py",
        "configs/context_impulse.yaml",
        imp,
        a.imp_steps,
        ["--set", f"context.warm_start={(ctx / 'best.pt').as_posix()}"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
