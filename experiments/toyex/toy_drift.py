"""2D toy example: align a Gaussian student to a Gaussian teacher with the drifting loss (or SmoothL1).

The "hidden space" is R^2. The teacher is a fixed N(mu_T, diag(sigma_T^2)); the student is a
reparameterized generator x = mu_S + exp(log_sigma_S) * eps, eps ~ N(0, I), whose two
parameters (mu_S, log_sigma_S) are the only trainable weights. Each step draws R fresh teacher
and student samples and minimises one of the repo's latent losses, fed in as one horizon,
shape (R, 1, 2):

--loss drift     `driftmtp.drifting.token_drifting_loss`: the full field (feature scale S_j,
                 multi-temperature kernel, RMS field normalisation). The RMS divisor of each
                 temperature is FROZEN to --field-scale for the whole run, as the LLM runs do
                 after LR warmup (`DriftFieldScaleState`, drift_freeze_field_scale) -- here a
                 fixed number from step 0 instead of a warmup estimate. Default field: the
                 proposal's Eq. 8 (independently normalised pools, `use_column_norm=False`),
                 positive diagonal masked.
--loss smoothl1  `driftmtp.training.compute_smoothl1_loss`: paired SmoothL1(x_r - sg(y_r)) with
                 a fixed beta (--smoothl1-beta) instead of the warmup quantile estimate.

--pairing decides what "paired" means. `independent` (default) draws student and teacher noise
separately, so x_r and y_r share nothing -- the analogue of a teacher state that is not a
deterministic function of what the student sees. `shared` uses the same eps for both, so
y_r = mu_T + sigma_T * eps_r is the exact target of x_r and pointwise regression can solve it.

Outputs (in --out-dir, default outputs/<loss>_<pairing>):
    config.json          run configuration
    loss.csv             one row per training step (written and flushed every step)
    frames/step_*.png    teacher vs student scatter, every --plot-every steps
    snapshots.{png,pdf}  a row of panels at --snapshot-steps, for the paper
    snapshots.pt         the samples / parameters behind those panels (for compare_runs.py)
    drift.gif            the frames as an animation (if --gif)

Runs on CPU in about two minutes with the defaults:
    python experiments/toyex/toy_drift.py --loss drift
    python experiments/toyex/toy_drift.py --loss smoothl1
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Ellipse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from driftmtp.drifting import token_drifting_loss  # noqa: E402
from driftmtp.training import compute_smoothl1_loss  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 16,
        "axes.titlesize": 18,
        "axes.labelsize": 18,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "figure.titlesize": 20,
    }
)
TEACHER_COLOR = "#1f77b4"
STUDENT_COLOR = "#d62728"
LOSS_LABELS = {"drift": "Drifting", "smoothl1": "SmoothL1"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loss", choices=["drift", "smoothl1"], default="drift")
    p.add_argument("--pairing", choices=["independent", "shared"], default="independent",
                   help="independent: separate teacher/student noise; shared: y_r and x_r use the same eps")
    p.add_argument("--teacher-mean", type=float, nargs=2, default=[2.0, 1.0])
    p.add_argument("--teacher-std", type=float, nargs=2, default=[0.5, 1.0])
    p.add_argument("--student-mean", type=float, nargs=2, default=[-2.0, -1.5])
    p.add_argument("--student-std", type=float, nargs=2, default=[1.5, 0.4])
    p.add_argument("--num-samples", type=int, default=256, help="R: samples per population per step")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=0.02)
    # drift
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--temperatures", type=float, nargs="+", default=[0.02, 0.05, 0.2])
    p.add_argument("--field-scale", type=float, nargs="+", default=[1.0],
                   help="frozen RMS divisor lambda_tau, one value for all temperatures or one per "
                        "temperature (in S_j-normalised units; the live value at init is ~1)")
    p.add_argument("--use-column-norm", action="store_true",
                   help="Algorithm-2 field (joint row/column softmax) instead of the Eq. 8 field")
    # smoothl1
    p.add_argument("--smoothl1-beta", type=float, default=1.0, help="fixed SmoothL1 beta")
    # plotting / output
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot-every", type=int, default=1, help="0 disables per-step frames")
    p.add_argument("--snapshot-steps", type=int, nargs="+", default=None,
                   help="steps shown in snapshots.png (default: 0, 1/8, 1/4, 3/8, end of training)")
    p.add_argument("--gif", action="store_true", help="also assemble frames into drift.gif")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    if len(args.field_scale) == 1:
        args.field_scale = args.field_scale * len(args.temperatures)
    if len(args.field_scale) != len(args.temperatures):
        p.error(f"--field-scale needs 1 or {len(args.temperatures)} values, got {len(args.field_scale)}")
    if args.out_dir is None:
        args.out_dir = Path(__file__).resolve().parent / "outputs" / f"{args.loss}_{args.pairing}"
    return args


class GaussianStudent(torch.nn.Module):
    """x = mu + exp(log_sigma) * eps: a diagonal-Gaussian generator in R^2."""

    def __init__(self, mean, std):
        super().__init__()
        self.mu = torch.nn.Parameter(torch.tensor(mean, dtype=torch.float32))
        self.log_sigma = torch.nn.Parameter(torch.tensor(std, dtype=torch.float32).log())

    def forward(self, eps):  # eps: (R, 2) -> (R, 2)
        return self.mu + self.log_sigma.exp() * eps

    @property
    def sigma(self):
        return self.log_sigma.exp()


def gaussian_w2(mu_a, sd_a, mu_b, sd_b):
    """Closed-form W2 between two diagonal Gaussians: sqrt(||mu_a - mu_b||^2 + ||sd_a - sd_b||^2)."""
    return math.sqrt(((mu_a - mu_b) ** 2).sum().item() + ((sd_a - sd_b) ** 2).sum().item())


def axis_limits(teacher_mean, teacher_std, student_mean, student_std, pad=3.0):
    """Fixed limits covering both initial 3-sigma boxes, so frames are comparable."""
    lo = torch.minimum(teacher_mean - pad * teacher_std, student_mean - pad * student_std)
    hi = torch.maximum(teacher_mean + pad * teacher_std, student_mean + pad * student_std)
    return (lo[0].item(), hi[0].item()), (lo[1].item(), hi[1].item())


def add_ellipses(ax, mean, std, color):
    for k, ls in ((1, "-"), (2, "--")):
        ax.add_patch(Ellipse(mean.tolist(), 2 * k * std[0].item(), 2 * k * std[1].item(),
                             fill=False, edgecolor=color, lw=2.0, ls=ls, zorder=3))
    ax.plot(*mean.tolist(), marker="X", ms=14, color=color, mec="white", mew=1.5, zorder=5)


def draw_panel(ax, frame, teacher_mean, teacher_std, lims, show_legend=True):
    """One teacher-vs-student panel; `frame` holds detached tensors for a single step.

    If `frame` has "labels" (mixture component of each pair), one ellipse pair is drawn per
    component from the samples of that component, instead of one for the whole cloud. An
    optional "student_labels" groups the student points separately (default: "labels")."""
    y, x = frame["y"], frame["x"]
    ax.scatter(y[:, 0], y[:, 1], s=14, c=TEACHER_COLOR, alpha=0.45, lw=0, label="teacher $y^+$", zorder=1)
    ax.scatter(x[:, 0], x[:, 1], s=14, c=STUDENT_COLOR, alpha=0.6, lw=0, label="student $x$", zorder=2)
    labels = frame.get("labels")
    student_labels = frame.get("student_labels", labels)
    if labels is None:
        add_ellipses(ax, teacher_mean, teacher_std, TEACHER_COLOR)
    else:
        for k in labels.unique():
            add_ellipses(ax, y[labels == k].mean(0), y[labels == k].std(0), TEACHER_COLOR)
    if student_labels is None:
        add_ellipses(ax, frame["mu"], frame["sigma"], STUDENT_COLOR)
    else:
        for k in student_labels.unique():
            m = student_labels == k
            if m.sum() > 1:
                add_ellipses(ax, x[m].mean(0), x[m].std(0), STUDENT_COLOR)
    ax.set_xlim(*lims[0])
    ax.set_ylim(*lims[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$h_1$")
    ax.set_ylabel("$h_2$")
    ax.set_title(f"step {frame['step']}   " + r"$W_2$" + f" = {frame['w2']:.2f}")
    if show_legend:
        ax.legend(loc="upper left", markerscale=2.0, framealpha=0.9)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    out = args.out_dir
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for old in (out / "frames").glob("step_*.png"):
        old.unlink()
    (out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                for k, v in vars(args).items()}, indent=2))

    teacher_mean = torch.tensor(args.teacher_mean)
    teacher_std = torch.tensor(args.teacher_std)
    student = GaussianStudent(args.student_mean, args.student_std)
    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    lims = axis_limits(teacher_mean, teacher_std, torch.tensor(args.student_mean), torch.tensor(args.student_std))
    field_scales = torch.tensor([args.field_scale])  # (k_toks=1, n_tau)
    smoothl1_beta = torch.tensor([args.smoothl1_beta])  # (k_toks=1,)

    snapshot_steps = args.snapshot_steps or sorted(
        {0, args.steps // 8, args.steps // 4, 3 * args.steps // 8, args.steps})
    snapshots = {}

    tau_cols = [f"lambda_tau{t:g}" for t in args.temperatures]
    fields = ["step", "loss", "w2", "mean_err", "std_err", "mu_x", "mu_y", "sigma_x", "sigma_y"]
    if args.loss == "drift":
        fields += ["S_j", "field_rms"] + tau_cols
    csv_file = open(out / "loss.csv", "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    writer.writeheader()

    t0 = time.time()
    # Step `s` logs the loss evaluated on the parameters BEFORE update s+1; the final iteration
    # (s == steps) only logs/plots the trained student and takes no optimizer step.
    for step in range(args.steps + 1):
        eps = torch.randn(args.num_samples, 2)
        eps_teacher = eps if args.pairing == "shared" else torch.randn(args.num_samples, 2)
        y = teacher_mean + teacher_std * eps_teacher  # (R, 2)
        x = student(eps)  # (R, 2), grad-carrying
        if args.loss == "drift":
            loss, results = token_drifting_loss(
                x[:, None, :], y[:, None, :],  # one horizon: (R, k_toks=1, d_h=2)
                temperatures=args.temperatures,
                eta=args.eta,
                use_column_norm=args.use_column_norm,
                exclude_self_positive=True,
                field_scales=field_scales,
            )
        else:
            loss = compute_smoothl1_loss(x[:, None, :], y[:, None, :], smoothl1_beta).loss

        with torch.no_grad():
            mu, sigma = student.mu.detach().clone(), student.sigma.detach().clone()
            w2 = gaussian_w2(mu, sigma, teacher_mean, teacher_std)
            row = {
                "step": step,
                "loss": loss.item(),
                "w2": w2,
                "mean_err": (mu - teacher_mean).norm().item(),
                "std_err": (sigma - teacher_std).norm().item(),
                "mu_x": mu[0].item(), "mu_y": mu[1].item(),
                "sigma_x": sigma[0].item(), "sigma_y": sigma[1].item(),
            }
            if args.loss == "drift":
                res = results[0]
                row.update(S_j=res.S_j.item(), field_rms=res.total_rms)
                # Live (unfrozen) batch RMS of each temperature's raw field; it decays toward 0
                # as the student reaches the teacher, while the divisor stays --field-scale.
                row.update({c: d.lambda_tau for c, d in zip(tau_cols, res.per_temperature)})
            writer.writerow(row)
            csv_file.flush()

            want_frame = args.plot_every > 0 and (step % args.plot_every == 0 or step == args.steps)
            if want_frame or step in snapshot_steps:
                frame = dict(step=step, w2=w2, mu=mu, sigma=sigma, y=y.clone(), x=x.detach().clone())
                if step in snapshot_steps:
                    snapshots[step] = frame
                if want_frame:
                    fig, ax = plt.subplots(figsize=(7, 6.5))
                    draw_panel(ax, frame, teacher_mean, teacher_std, lims)
                    ax.text(0.98, 0.03, f"{LOSS_LABELS[args.loss]} loss = {row['loss']:.3g}",
                            transform=ax.transAxes, ha="right", va="bottom", fontsize=16,
                            bbox=dict(boxstyle="round", fc="white", alpha=0.85))
                    fig.tight_layout()
                    fig.savefig(out / "frames" / f"step_{step:05d}.png", dpi=110)
                    plt.close(fig)

        if step == args.steps:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 50 == 0:
            print(f"step {step:5d}  loss {row['loss']:.4f}  W2 {w2:.4f}  "
                  f"mu {mu.tolist()}  sigma {sigma.tolist()}  ({time.time() - t0:.1f}s)", flush=True)

    csv_file.close()
    print(f"final  loss {row['loss']:.4f}  W2 {row['w2']:.4f}  mu ({row['mu_x']:.3f}, {row['mu_y']:.3f})  "
          f"sigma ({row['sigma_x']:.3f}, {row['sigma_y']:.3f})  ({time.time() - t0:.1f}s)")

    torch.save(dict(loss=args.loss, pairing=args.pairing, teacher_mean=teacher_mean, teacher_std=teacher_std,
                    lims=lims, snapshots=snapshots), out / "snapshots.pt")
    # Paper figure: one panel per snapshot step, legend on the first only.
    steps_present = [s for s in snapshot_steps if s in snapshots]
    fig, axes = plt.subplots(1, len(steps_present), figsize=(5.2 * len(steps_present), 5.4), squeeze=False)
    for i, (ax, s) in enumerate(zip(axes[0], steps_present)):
        draw_panel(ax, snapshots[s], teacher_mean, teacher_std, lims, show_legend=(i == 0))
        if i > 0:
            ax.set_ylabel("")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"snapshots.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    if args.gif and args.plot_every > 0:
        from PIL import Image

        frames = [Image.open(p) for p in sorted((out / "frames").glob("step_*.png"))]
        frames[0].save(out / "drift.gif", save_all=True, append_images=frames[1:], duration=60, loop=0)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
