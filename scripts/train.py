"""Train a Curio dynamics model from a YAML config and write checkpoints.

    uv run python scripts/train.py --config configs/mlp.yaml --out runs/mlp --seed 0
    uv run python scripts/train.py --config configs/mlp.yaml --out runs/pilot --max-steps 2000

Writes `<out>/best.pt` (lowest validation rollout error), `<out>/last.pt`,
`<out>/metrics.jsonl` and `<out>/config.yaml` (the config after CLI overrides). Score a
checkpoint with `scripts/eval.py --checkpoint <out>/best.pt`. Config schema: see
`configs/mlp.yaml` and `curio.train.trainer.TrainConfig`.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from curio.data.reader import load_split
from curio.train.trainer import TrainConfig, TrajectoryTensors, build_model, train
from curio.utils.config import load_config
from curio.utils.seeding import seed_everything


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="run directory (e.g. runs/mlp)")
    p.add_argument("--seed", type=int, default=None, help="overrides train.seed")
    p.add_argument("--max-steps", type=int, default=None, help="overrides train.max_steps")
    p.add_argument("--max-minutes", type=float, default=None, help="overrides train.max_minutes")
    p.add_argument("--data", type=Path, default=None, help="overrides data.dir")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override any config value, e.g. --set train.rollout_k=8 (value parsed as YAML)",
    )
    p.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    return p.parse_args(argv)


def apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Config with CLI overrides applied (the result is what gets stored in checkpoints)."""
    cfg = copy.deepcopy(cfg)
    for item in args.set:
        key, sep, raw = item.partition("=")
        section, dot, name = key.partition(".")
        if not sep or not dot:
            sys.exit(f"--set expects SECTION.KEY=VALUE, got {item!r}")
        cfg.setdefault(section, {})[name] = yaml.safe_load(raw)
    train_cfg = cfg.setdefault("train", {})
    if args.seed is not None:
        train_cfg["seed"] = args.seed
    if args.max_steps is not None:
        train_cfg["max_steps"] = args.max_steps
    if args.max_minutes is not None:
        train_cfg["max_minutes"] = args.max_minutes
    if args.data is not None:
        cfg.setdefault("data", {})["dir"] = str(args.data)
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.wandb and importlib.util.find_spec("wandb") is None:
        sys.exit("--wandb needs the optional extra: uv sync --package curio --extra wandb")
    cfg = apply_overrides(load_config(args.config), args)
    tcfg = TrainConfig.from_dict(cfg.get("train", {}))
    data_cfg = cfg.get("data", {})
    data_dir = Path(data_cfg.get("dir", "data"))
    name = str(cfg.get("name", args.out.name))

    start = time.perf_counter()
    train_raw = load_split(data_dir, data_cfg.get("train_split", "train"))
    train_data = TrajectoryTensors.from_split(train_raw, data_cfg.get("max_train_n"))
    del train_raw
    val_n = min(tcfg.val_n, data_cfg.get("max_val_n") or tcfg.val_n)
    val_data = TrajectoryTensors.from_split(
        load_split(data_dir, data_cfg.get("val_split", "val")), val_n
    )
    for d in (train_data, val_data):
        d.provenance["data_dir"] = str(data_dir)
    print(
        f"loaded train n={len(train_data)} val n={len(val_data)} from {data_dir} "
        f"in {time.perf_counter() - start:.1f}s"
    )

    seed_everything(tcfg.seed)  # before construction: initial weights depend on it
    model = build_model(cfg["model"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {type(model).__name__} {model.hparams()} params={n_params:,}")  # type: ignore[operator]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    run = None
    if args.wandb:
        import wandb  # lazy: optional extra

        run = wandb.init(project="curio", job_type="train", name=name, config=cfg)

    def log(rec: dict[str, Any]) -> None:
        if rec["kind"] == "train":
            print(
                f"step {rec['step']:>6} loss {rec['loss']:.4f} k {rec['k']} lr {rec['lr']:.2e} "
                f"gnorm {rec['grad_norm']:.2f} {rec['samples_per_s']:.0f} samples/s "
                f"{rec['elapsed_s']:.0f}s"
            )
        else:
            print(
                f"  val step {rec['step']}: pos_mae {rec['pos_mae']:.3f} vel_mae "
                f"{rec['vel_mae']:.2f} roll@10 {rec['roll@10']:.2f} "
                f"roll@{tcfg.val_horizon} {rec[f'roll@{tcfg.val_horizon}']:.2f} "
                f"roll_mean {rec['roll_mean']:.2f}"
            )
        if run is not None:
            run.log({f"{rec['kind']}/{k}": v for k, v in rec.items() if k != "kind"})

    result = train(
        model, train_data, val_data, tcfg, args.out, name=name, full_config=cfg, log_fn=log
    )
    best = result["best"]
    print(
        f"done: {result['steps']} steps in {result['train_seconds']:.0f}s; best val roll_mean "
        f"{best['roll_mean']:.2f} at step {best['step']} -> {args.out / 'best.pt'}"
    )
    if run is not None:
        run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
