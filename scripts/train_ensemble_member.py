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
    4. learned log-mass variance head on the frozen result of 3 (configs/context_var.yaml)

Every member gets the same step budget per stage; the wall-clock caps are lifted so that a busy
machine cannot give members different amounts of training. Each stage writes `DONE` when it
finishes and is skipped on a re-run, so stage 4 can be added to members trained before it
existed. The member to use is `<out>/ctx_var/last.pt` (`<out>/ctx_imp/last.pt` with
`--var-steps 0`, which skips stage 4). Stage 4 freezes everything but the new head, so the old
strategies give identical numbers on either checkpoint; only the `*_learned` strategies need it.

`--mass-evidence` trains stages 3-4 with `LatentDynamics(mass_evidence=True)`, the readout that
extrapolates past the train mass range (see `curio.models.latent_dynamics`). Stages 1-2 never
read it, so runs/ens_skip/sXX/{graph,ctx} are copies of runs/ens_ind/sXX and only 3-4 rerun:

    uv run python scripts/train_ensemble_member.py --seed 11 --out runs/ens_skip/s11 \
        --mass-evidence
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
    p.add_argument(
        "--var-steps", type=int, default=3000, help="stage 4 (log-mass variance head); 0 skips"
    )
    p.add_argument(
        "--mass-evidence",
        action="store_true",
        help="stages 3-4 with LatentDynamics(mass_evidence=True) (runs/ens_skip); stages 1-2 "
        "do not read it, so their checkpoints may be copied from a member without it",
    )
    p.add_argument(
        "--evidence-gain-init",
        type=float,
        default=1.0,
        help="initial gain of the mass-evidence path on log r_bar (with --mass-evidence). 1 is "
        "the unit slope of the evidence's definition; from 0 the head on z took most of the "
        "in-range job and the gain ended at 0.27 (pilot on seed 11, runs/ens_skip_pilot/g0)",
    )
    a = p.parse_args()

    common = ["--seed", str(a.seed), "--max-minutes", NO_TIME_CAP]
    threads = ["--set", f"train.num_threads={a.threads}"]
    evidence: list[str] = []
    if a.mass_evidence:
        evidence = [
            "--set",
            "model.mass_evidence=true",
            "--set",
            f"model.evidence_gain_init={a.evidence_gain_init}",
        ]
    graph, ctx, imp, var = a.out / "graph", a.out / "ctx", a.out / "ctx_imp", a.out / "ctx_var"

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
        ["--set", f"context.warm_start={(ctx / 'best.pt').as_posix()}"] + evidence,
    )
    if a.var_steps > 0:
        stage(
            "train_context.py",
            "configs/context_var.yaml",
            var,
            a.var_steps,
            ["--set", f"context.warm_start={(imp / 'last.pt').as_posix()}"] + evidence,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
