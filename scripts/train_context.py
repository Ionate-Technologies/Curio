"""Train the Milestone 4 context encoder + z-conditioned graph model (or its no-z ablation).

    uv run python scripts/train_context.py --config configs/context.yaml --out runs/ctx --seed 0
    uv run python scripts/train_context.py --config configs/context.yaml --out runs/ctx_abl \
        --seed 0 --set context.ablate_context=true

Stage 4 (learned log-mass variance head on a frozen member, `configs/context_var.yaml`):

    uv run python scripts/train_context.py --config configs/context_var.yaml \
        --out runs/ens_ind/s11/ctx_var --seed 11 \
        --set context.warm_start=runs/ens_ind/s11/ctx_imp/last.pt

Writes `<out>/best.pt` (lowest held-out val rollout error; stage 4: lowest `lm_nll`),
`<out>/last.pt`, `<out>/metrics.jsonl` and `<out>/config.yaml`. Score with
`scripts/eval_context.py`.
Flags as `scripts/train.py` (`--seed`, `--max-steps`, `--max-minutes`, `--data`, `--set`).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from curio.data.multi import load_multi_split
from curio.models.latent_dynamics import LatentDynamics, warm_start_dynamics
from curio.train.context_trainer import ContextConfig, MultiTensors, train_context
from curio.train.features import fit_feature_stats
from curio.train.trainer import TrainConfig
from curio.utils.config import load_config
from curio.utils.seeding import seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import apply_overrides, parse_args  # noqa: E402  (same CLI as scripts/train.py)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = apply_overrides(load_config(args.config), args)
    tcfg = TrainConfig.from_dict(cfg.get("train", {}))
    ccfg = ContextConfig.from_dict(cfg.get("context", {}))
    data_cfg = cfg.get("data", {})
    data_dir = Path(data_cfg.get("dir", "data"))
    name = str(cfg.get("name", args.out.name))
    if ccfg.ablate_context and "name" not in {s.partition("=")[0] for s in args.set}:
        name = f"{name}_noz"
    torch.set_num_threads(max(1, tcfg.num_threads))

    start = time.perf_counter()
    train_data = MultiTensors.from_multi(
        load_multi_split(data_dir, data_cfg.get("train_split", "multi_train"))
    )
    val_data = MultiTensors.from_multi(
        load_multi_split(data_dir, data_cfg.get("val_split", "multi_val")), ccfg.val_scenes
    )
    for d in (train_data, val_data):
        d.provenance["data_dir"] = str(data_dir)
    print(
        f"loaded train scenes={len(train_data)} val scenes={len(val_data)} "
        f"in {time.perf_counter() - start:.1f}s"
    )

    seed_everything(tcfg.seed)
    model = LatentDynamics(**cfg["model"])
    if ccfg.warm_start:
        ckpt = torch.load(ccfg.warm_start, map_location="cpu", weights_only=True)
        if str(ckpt.get("model_class", "")).endswith("LatentDynamics"):
            # Continue a Milestone 4 run: encoder + dynamics loaded whole; only a new impulse
            # head (zero init: mass 1 for every object), a new log-mass variance head (zero
            # last layer) or a new mass-evidence path (`evidence_head`) may be missing.
            res = model.load_state_dict(ckpt["state_dict"], strict=False)
            new_heads = ("inv_mass_head.", "logmass_var_net.", "evidence_head.")
            bad = [k for k in res.missing_keys if not k.startswith(new_heads)]
            if bad or res.unexpected_keys:
                sys.exit(f"warm start mismatch: missing {bad}, unexpected {res.unexpected_keys}")
            print(f"warm start from {ccfg.warm_start} (LatentDynamics; new: {res.missing_keys})")
        else:
            copied = warm_start_dynamics(model, ckpt["state_dict"])
            print(f"warm start from {ccfg.warm_start}: {len(copied)} tensors (z columns zeroed)")
    else:
        flat = train_data.obs[: tcfg.stats_rows].flatten(0, 1)
        n_exp = train_data.obs.shape[1]
        stats = fit_feature_stats(
            flat.numpy(),
            train_data.mask[: tcfg.stats_rows].repeat_interleave(n_exp, 0).numpy(),
            train_data.statics[: tcfg.stats_rows].repeat_interleave(n_exp, 0).numpy(),
            train_data.static_mask[: tcfg.stats_rows].repeat_interleave(n_exp, 0).numpy(),
            train_data.action[: tcfg.stats_rows].flatten(0, 1).numpy(),
            model.features,
            max_rows=tcfg.stats_rows,
            seed=tcfg.seed,
        )
        model.normalizer.set_stats(stats)
    t_cache = time.perf_counter()
    for d in (train_data, val_data):
        d.cache_frame_features(model.encoder)
    print(f"cached encoder frame features in {time.perf_counter() - t_cache:.1f}s")
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_dyn = sum(p.numel() for p in model.dynamics.parameters())
    print(f"model {model.hparams()} encoder params={n_enc:,} dynamics params={n_dyn:,}")
    print(f"ablate_context={ccfg.ablate_context}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    def log(rec: dict[str, Any]) -> None:
        if rec["kind"] == "train":
            print(
                f"step {rec['step']:>6} loss {rec['loss']:.4f} imp {rec['imp_loss']:.4f} "
                f"lr {rec['lr']:.2e} "
                f"gnorm {rec['grad_norm']:.2f} {rec['samples_per_s']:.0f} windows/s "
                f"{rec['elapsed_s']:.0f}s",
                flush=True,
            )
            lm = [k for k in rec if k.startswith("tr_lm_")]
            if lm:
                print("    train " + " ".join(f"{k[3:]} {rec[k]:.4f}" for k in lm), flush=True)
        else:
            extra = "".join(
                f" {k} {rec[k]:.3f}" for k in ("prior_roll_mean", "launch_rel") if k in rec
            )
            lm = "".join(f" {k} {rec[k]:.4f}" for k in rec if k.startswith("lm_"))
            roll = (
                f"roll@10 {rec['roll@10']:.2f} roll@50 {rec['roll@50']:.2f} "
                f"roll_mean {rec['roll_mean']:.2f}"
                if "roll_mean" in rec
                else "log-mass head only"
            )
            print(f"  val step {rec['step']}: {roll}{extra}{lm}", flush=True)

    result = train_context(
        model, train_data, val_data, tcfg, ccfg, args.out, name=name, full_config=cfg, log_fn=log
    )
    best = result["best"]
    key = "lm_nll" if ccfg.var_only else "roll_mean"
    print(
        f"done: {result['steps']} steps in {result['train_seconds']:.0f}s; best val {key} "
        f"{best.get(key, float('nan')):.4f} at step {best['step']} -> {args.out / 'best.pt'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
