"""Headline curves of an active-loop run: error vs experiment budget, one line per strategy.

    uv run python scripts/plot_active.py --run results/active/run1 \
        --out results/active/run1/headline.png

Reads `summary.json` written by `scripts/run_active.py`. Top row: the two headline curves
(property-recovery error = mean relative mass error and mean absolute friction/elasticity
error averaged into one normalised score; held-out rollout position error at frame 50). Bottom
row: per-property panels (mass relative error, friction AE, elasticity AE, held-out @10).
Shaded bands are 95% intervals over (scene, seed) units. Headless (Agg backend).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS: dict[str, str] = {
    "random": "#7f7f7f",
    "heuristic": "#1f77b4",
    "expected_info": "#d62728",
    "disagreement": "#2ca02c",
    "info_gain": "#9467bd",
}
PANELS: tuple[tuple[str, str], ...] = (
    ("mass_rel", "mass: mean relative error"),
    ("friction_ae", "friction: mean abs. error"),
    ("elasticity_ae", "elasticity: mean abs. error"),
    ("heldout@10", "held-out position error @10 (px)"),
)


def _curve(summary: dict[str, Any], strategy: str, metric: str) -> tuple[np.ndarray, ...]:
    cells = summary[strategy][metric]
    rounds = np.array(sorted(int(r) for r in cells))
    mean = np.array([cells[str(r)]["mean"] for r in rounds])
    ci = np.array([cells[str(r)]["ci"] for r in rounds])
    return rounds, mean, ci


def _property_score(summary: dict[str, Any], strategy: str) -> tuple[np.ndarray, ...]:
    """Normalised property error: mean of (mass rel. error, friction AE / prior AE, elasticity
    AE / prior AE), each divided by its round-0 (prior) value so 1 = no better than the prior.
    The CI is the mean of the three per-metric CIs scaled the same way (a conservative proxy)."""
    parts = []
    for m in ("mass_rel", "friction_ae", "elasticity_ae"):
        r, mean, ci = _curve(summary, strategy, m)
        parts.append((mean / mean[0], ci / mean[0]))
    mean = np.mean([p[0] for p in parts], axis=0)
    ci = np.mean([p[1] for p in parts], axis=0)
    return r, mean, ci


def _draw(ax: Any, r: np.ndarray, mean: np.ndarray, ci: np.ndarray, name: str) -> None:
    c = COLORS.get(name)
    ax.plot(r, mean, marker="o", ms=3, lw=1.8, color=c, label=name)
    ax.fill_between(r, mean - ci, mean + ci, color=c, alpha=0.15, lw=0)


def plot(run: Path, out: Path) -> Path:
    data = json.loads((run / "summary.json").read_text())
    summary, meta = data["summary"], data["meta"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    top = fig.add_gridspec(2, 2)
    for ax in axes[0]:
        ax.remove()
    ax_p, ax_h = fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])
    for name in summary:
        _draw(ax_p, *_property_score(summary, name), name)
        _draw(ax_h, *_curve(summary, name, "heldout@50"), name)
        for ax, (metric, _) in zip(axes[1], PANELS, strict=True):
            _draw(ax, *_curve(summary, name, metric), name)
    ax_p.set_title("Property recovery (normalised: 1 = prior)")
    ax_h.set_title("Held-out rollout position error @50 (px)")
    for ax, (_, title) in zip(axes[1], PANELS, strict=True):
        ax.set_title(title, fontsize=10)
    for ax in (ax_p, ax_h, *axes[1]):
        ax.set_xlabel("experiments (budget)")
        ax.grid(alpha=0.3)
        ax.set_xticks(range(0, int(meta["args"]["budget"]) + 1))
    ax_p.legend()
    a = meta["args"]
    fig.suptitle(
        f"Active experimentation, fitted engine (max_sims {a['max_sims']}), preset {a['preset']},"
        f" {meta['n_units']} scene x seed units, 95% intervals"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    print(plot(args.run, args.out or args.run / "headline.png"))


if __name__ == "__main__":
    main()
