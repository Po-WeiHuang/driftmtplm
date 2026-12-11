"""Stack the snapshot panels of several toy_drift.py runs into one figure, one row per run.

    python experiments/toyex/compare_runs.py \
        experiments/toyex/outputs/drift_independent experiments/toyex/outputs/smoothl1_independent \
        --out experiments/toyex/outputs/compare_independent

All runs must share the same snapshot steps and teacher; the axis limits of the first run are used.
If every run is a toy_paired.py --hidden-future binary run, a last column adds the h_2 residual
histogram (teacher vs final student).
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from toy_drift import LOSS_LABELS, draw_panel  # noqa: E402  (also applies the rcParams)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+", help="toy_drift.py output directories")
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    args = p.parse_args()

    data = [torch.load(r / "snapshots.pt", weights_only=False) for r in args.runs]
    steps = sorted(data[0]["snapshots"])
    lims = data[0]["lims"]
    hist = all(d.get("residuals") is not None for d in data)
    ncol = len(steps) + int(hist)
    fig, axes = plt.subplots(len(data), ncol, figsize=(5.2 * ncol, 4.3 * len(data)), squeeze=False)
    for i, d in enumerate(data):
        for j, s in enumerate(steps):
            ax = axes[i, j]
            draw_panel(ax, d["snapshots"][s], d["teacher_mean"], d["teacher_std"], lims,
                       show_legend=(i == 0 and j == 0))
            if j > 0:
                ax.set_ylabel("")
            if i < len(data) - 1:
                ax.set_xlabel("")
        if hist:
            from toy_paired import draw_residual_hist

            draw_residual_hist(axes[i, -1], d["residuals"], d.get("label", LOSS_LABELS[d["loss"]]))
            axes[i, -1].set_title(f"step {steps[-1]}: " + r"$h_2$ residual")
            if i < len(data) - 1:
                axes[i, -1].set_xlabel("")
        axes[i, 0].annotate(d.get("label", LOSS_LABELS[d["loss"]]), xy=(-0.32, 0.5), xycoords="axes fraction",
                            rotation=90, ha="center", va="center", fontsize=22, fontweight="bold")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}.png/.pdf")


if __name__ == "__main__":
    main()
