"""2D paired toy: fixed student samples move toward their fixed, paired teacher samples.

Everything is drawn ONCE before training and then kept fixed and tracked:

    s_i ~ p_0                                  base student samples, i = 1..N
    z_i ~ N(0, I)                              teacher-only noise (never seen by the student)
    y_i = a * s_i + c + sigma_n * z_i          paired teacher sample (fixed target data)

--student-dist picks p_0:
    gauss    N(m_0, diag(sigma_0^2)) (--student-mean, --student-std); the teacher defaults put it
             far from the student.
    mixture  w N(mu_1, diag(sd_1^2)) + (1 - w) N(mu_2, diag(sd_2^2)) (--mix-means, --mix-stds,
             --mix-weight). Default: two clusters side by side in h_1. The teacher defaults pull
             both clusters toward a shifted centre (a = (0.4, 0.5), c = (0.8, 1.2)) and add noise
             mostly in h_2 (sigma_n = (0.3, 0.8)), so the teacher overlaps the student (no far-away
             start) and almost all of its h_2 spread is unseen. Noise along h_2 can be matched by
             stretching A_y, because both clusters sit at the same h_2; isotropic noise that blurs
             the clusters into one blob cannot be matched by an affine student at all. m_0 and
             sigma_0 below are then the mixture's overall mean and per-axis std. Plots draw one
             ellipse per component.
--scale / --shift / --teacher-noise default per distribution (see DEFAULT_TEACHER).

--hidden-future binary adds a discrete teacher-only variable, the toy version of the token an
MTP teacher has already committed at earlier horizons (the student's parallel mask forward
does not see it):

    t_i ~ Bernoulli(p)                         independent of s_i (--future-prob)
    y_i = a * s_i + c + d (2 t_i - 1) e_2 + sigma_n * z_i      (--future-gap d)

so given s_i the teacher sits on one of two branches at +-d along h_2. Pointwise regression
learns E[y | s] = a s + c, the middle of the empty gap between the branches (a state the
teacher never produces); a distribution-matching loss has to put each x_i on a branch. Teacher
defaults: FUTURE_TEACHER. Use with --student-param mlp: an affine map cannot send part of the
cloud to each branch. Extra loss.csv columns use the h_2 residual r_i = x_i2 - (a_2 s_i2 + c_2):
gap_frac (|r_i| < d / 2), branch_up (r_i > 0), and nearest-neighbour distances nn_s2t (each
student to its nearest teacher) and nn_t2s (each teacher to its nearest student).

Every step uses the same N pairs (full batch), so the plotted student points are the same
points at every step and can be watched moving. Two student parameterisations:

--student-param affine     x_i = m_0 + A * (s_i - m_0) + b, init A = 1, b = 0 (so x_i = s_i at
                           step 0). One shared set of weights for every sample, like an LLM over
                           contexts, so it cannot memorise the per-pair noise z_i. Centred at m_0
                           so A only sets the spread and b only the shift: uncentred, shrinking A
                           also translates the cloud, and the optimiser collapses (and can
                           mirror) the cloud on its way to the teacher. Adam, --lr.
--student-param mlp        x_i = s_i + g(s_i), g a 2-W-W-2 SiLU MLP with a zero last layer (so
                           x_i = s_i at step 0). Shared weights like affine, but nonlinear. Adam,
                           --mlp-lr.
--student-param particles  each x_i is its own free parameter, init x_i = s_i. Plain SGD with
                           step --particle-lr * N * grad (the loss is a mean over N), so each
                           particle moves in proportion to its own field; Adam's per-parameter
                           normalisation would keep every particle moving ~lr per step even at
                           equilibrium, random-walking the cloud wider.

Losses (the repo's implementations, one horizon of shape (N, 1, 2)):

--loss smoothl1  `compute_smoothl1_loss`, paired x_i vs y_i, fixed beta.
--loss drift     `token_drifting_loss`, RMS field divisor frozen to --field-scale.
                 --drift-self-positive picks how the paired teacher y_i enters x_i's field:
                 masked (exclude_self_positive=True), kept (False), tied (False + the proposal's
                 tie_self_negative correction).

Analytic expectation for the affine student (law of total variance): pointwise regression
learns E[y | s], i.e. A = a, b = a m_0 + c - m_0, so the student variance is a^2 sigma_0^2 -- short of the
teacher's a^2 sigma_0^2 + sigma_n^2 by exactly sigma_n^2. A distribution-matching loss instead
needs |A| = sqrt(a^2 sigma_0^2 + sigma_n^2) / sigma_0. Both are written to config.json.

Outputs (in --out-dir) match toy_drift.py: config.json, loss.csv (one row per step),
frames/step_*.png, snapshots.{png,pdf,pt}. `w2` in loss.csv and the plot titles is the W2
distance between Gaussian fits (sample mean / std) of the student and teacher clouds.

    python experiments/toyex/toy_paired.py --loss smoothl1 --teacher-noise 0.5
    python experiments/toyex/toy_paired.py --loss drift --teacher-noise 0.5
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from toy_drift import STUDENT_COLOR, TEACHER_COLOR, axis_limits, draw_panel, gaussian_w2  # also sets sys.path and rcParams

from driftmtp.drifting import token_drifting_loss
from driftmtp.training import compute_smoothl1_loss

SELF_POSITIVE = {  # --drift-self-positive -> (exclude_self_positive, tie_self_negative)
    "masked": (True, False),
    "kept": (False, False),
    "tied": (False, True),
}
DEFAULT_TEACHER = {  # --student-dist -> (a, c, sigma_n)
    "gauss": ([0.3, 2.0], [2.6, 4.0], [0.5]),
    "mixture": ([0.4, 0.5], [0.8, 1.2], [0.3, 0.8]),
}
FUTURE_TEACHER = ([0.8, 0.2], [1.5, 1.0], [0.05])  # (a, c, sigma_n) for --hidden-future binary


def two_floats(values, name, p):
    if len(values) == 1:
        return values * 2
    if len(values) != 2:
        p.error(f"{name} needs 1 or 2 values, got {len(values)}")
    return values


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loss", choices=["drift", "smoothl1"], default="drift")
    p.add_argument("--student-param", choices=["affine", "mlp", "particles"], default="affine")
    p.add_argument("--drift-self-positive", choices=list(SELF_POSITIVE), default="masked")
    p.add_argument("--num-samples", type=int, default=512, help="N fixed pairs, all used every step")
    p.add_argument("--student-dist", choices=list(DEFAULT_TEACHER), default="gauss")
    p.add_argument("--student-mean", type=float, nargs=2, default=[-2.0, -1.5], help="m_0 (gauss)")
    p.add_argument("--student-std", type=float, nargs=2, default=[1.5, 0.4], help="sigma_0 (gauss)")
    p.add_argument("--mix-means", type=float, nargs=4, default=[-1.5, 0.0, 1.5, 0.0],
                   help="mu_1x mu_1y mu_2x mu_2y (mixture)")
    p.add_argument("--mix-stds", type=float, nargs=4, default=[0.45, 0.35, 0.45, 0.35],
                   help="sd_1x sd_1y sd_2x sd_2y (mixture)")
    p.add_argument("--mix-weight", type=float, default=0.5, help="w, weight of component 1 (mixture)")
    p.add_argument("--hidden-future", choices=["none", "binary"], default="none",
                   help="binary: teacher-only branch +-d along h_2")
    p.add_argument("--future-gap", type=float, default=0.4, help="d, branch offset (binary)")
    p.add_argument("--future-prob", type=float, default=0.5, help="p = P(t_i = 1) (binary)")
    p.add_argument("--scale", type=float, nargs="+", default=None, help="a (1 or 2 values)")
    p.add_argument("--shift", type=float, nargs="+", default=None, help="c (1 or 2 values)")
    p.add_argument("--teacher-noise", type=float, nargs="+", default=None, help="sigma_n (1 or 2 values)")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=0.02, help="Adam lr (affine student)")
    p.add_argument("--mlp-lr", type=float, default=3e-3, help="Adam lr (mlp student)")
    p.add_argument("--mlp-width", type=int, default=64)
    p.add_argument("--particle-lr", type=float, default=0.2, help="SGD step scale (particle student)")
    # drift
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--temperatures", type=float, nargs="+", default=[0.02, 0.05, 0.2])
    p.add_argument("--field-scale", type=float, nargs="+", default=[1.0],
                   help="frozen RMS divisor lambda_tau, one value or one per temperature")
    p.add_argument("--use-column-norm", action="store_true")
    # smoothl1
    p.add_argument("--smoothl1-beta", type=float, default=1.0)
    # plotting / output
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot-every", type=int, default=1, help="0 disables per-step frames")
    p.add_argument("--snapshot-steps", type=int, nargs="+", default=None,
                   help="steps shown in snapshots.png (default: 0, 1/8, 1/4, 3/8, end of training)")
    p.add_argument("--gif", action="store_true")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    if args.hidden_future == "binary" and args.student_dist != "gauss":
        p.error("--hidden-future binary needs --student-dist gauss")
    binary = args.hidden_future == "binary"
    default_a, default_c, default_n = FUTURE_TEACHER if binary else DEFAULT_TEACHER[args.student_dist]
    args.scale = default_a if args.scale is None else args.scale
    args.shift = default_c if args.shift is None else args.shift
    args.teacher_noise = default_n if args.teacher_noise is None else args.teacher_noise
    args.scale = two_floats(args.scale, "--scale", p)
    args.shift = two_floats(args.shift, "--shift", p)
    args.teacher_noise = two_floats(args.teacher_noise, "--teacher-noise", p)
    if len(args.field_scale) == 1:
        args.field_scale = args.field_scale * len(args.temperatures)
    if len(args.field_scale) != len(args.temperatures):
        p.error(f"--field-scale needs 1 or {len(args.temperatures)} values, got {len(args.field_scale)}")
    if args.loss == "drift" and args.drift_self_positive == "tied" and args.use_column_norm:
        p.error("--drift-self-positive tied needs the Eq. 8 field (no --use-column-norm)")
    if args.out_dir is None:
        name = "paired_" + ("mixture_" if args.student_dist == "mixture" else "")
        name += "future_" if binary else ""
        name += f"{args.student_param}_{args.loss}"
        if args.loss == "drift":
            name += f"_{args.drift_self_positive}"
        name += f"_noise{max(args.teacher_noise):g}"
        args.out_dir = Path(__file__).resolve().parent / "outputs" / name
    return args


def run_label(args):
    if args.loss == "smoothl1":
        return "SmoothL1"
    return "Drifting" if args.drift_self_positive == "masked" else f"Drifting ({args.drift_self_positive})"


class AffineStudent(torch.nn.Module):
    """x_i = m_0 + A * (s_i - m_0) + b, shared across samples."""

    def __init__(self, s, m0):
        super().__init__()
        self.register_buffer("s", s)
        self.register_buffer("m0", m0)
        self.A = torch.nn.Parameter(torch.ones(2))
        self.b = torch.nn.Parameter(torch.zeros(2))

    def forward(self):  # (N, 2)
        return self.m0 + self.A * (self.s - self.m0) + self.b


class MLPStudent(torch.nn.Module):
    """x_i = s_i + g(s_i), shared nonlinear map; zero last layer so x_i = s_i at init."""

    def __init__(self, s, width):
        super().__init__()
        self.register_buffer("s", s)
        self.g = torch.nn.Sequential(
            torch.nn.Linear(2, width), torch.nn.SiLU(),
            torch.nn.Linear(width, width), torch.nn.SiLU(),
            torch.nn.Linear(width, 2),
        )
        torch.nn.init.zeros_(self.g[-1].weight)
        torch.nn.init.zeros_(self.g[-1].bias)

    def forward(self):  # (N, 2)
        return self.s + self.g(self.s)


class ParticleStudent(torch.nn.Module):
    """x_i is a free parameter per sample."""

    def __init__(self, s, m0):
        super().__init__()
        self.x = torch.nn.Parameter(s.clone())

    def forward(self):  # (N, 2)
        return self.x


def draw_residual_hist(ax, residuals, label):
    """Histogram of the h_2 residual from E[y_2 | s] (teacher vs final student), binary mode."""
    d = residuals["gap"]
    lo = 1.6 * max(d, residuals["teacher"].abs().max().item())
    bins = torch.linspace(-lo, lo, 61).tolist()
    ax.hist(residuals["teacher"].tolist(), bins=bins, color=TEACHER_COLOR, alpha=0.5, label="teacher")
    ax.hist(residuals["student"].tolist(), bins=bins, color=STUDENT_COLOR, alpha=0.6, label=f"student ({label})")
    ax.axvspan(-d / 2, d / 2, color="0.85", zorder=0, label="gap")
    ax.set_xlabel(r"$h_2 - \mathbb{E}[y_2 \mid s]$")
    ax.set_ylabel("count")
    ax.legend(framealpha=0.9)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    out = args.out_dir
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for old in (out / "frames").glob("step_*.png"):
        old.unlink()

    # Fixed pairs, drawn once.
    a, c, sd_n = torch.tensor(args.scale), torch.tensor(args.shift), torch.tensor(args.teacher_noise)
    if args.student_dist == "gauss":
        m0, sd0 = torch.tensor(args.student_mean), torch.tensor(args.student_std)
        s = m0 + sd0 * torch.randn(args.num_samples, 2)  # (N, 2)
        labels = None
    else:
        mus, sds = torch.tensor(args.mix_means).view(2, 2), torch.tensor(args.mix_stds).view(2, 2)
        w = torch.tensor([args.mix_weight, 1.0 - args.mix_weight])
        labels = (torch.rand(args.num_samples) >= args.mix_weight).long()  # (N,), 0 w.p. w
        s = mus[labels] + sds[labels] * torch.randn(args.num_samples, 2)  # (N, 2)
        # Overall mixture mean and per-axis std (law of total variance).
        m0 = (w[:, None] * mus).sum(0)
        sd0 = ((w[:, None] * (sds ** 2 + mus ** 2)).sum(0) - m0 ** 2).sqrt()
    z = torch.randn(args.num_samples, 2)  # (N, 2)
    y = a * s + c + sd_n * z  # (N, 2), fixed teacher
    binary = args.hidden_future == "binary"
    d, p_up = args.future_gap, args.future_prob
    t = None
    if binary:
        t = (torch.rand(args.num_samples) < p_up).long()  # (N,), teacher-only branch
        y[:, 1] += d * (2 * t - 1)
        labels = t
    torch.save(dict(s=s, z=z, y=y, labels=labels, t=t), out / "pairs.pt")
    y_mean, y_std = y.mean(0), y.std(0)
    r_center = a[1] * s[:, 1] + c[1]  # (N,), E[y_2 | s]: middle of the gap in binary mode

    # Population-level predictions (per dimension) for the affine student.
    teacher_var = a ** 2 * sd0 ** 2 + sd_n ** 2
    if binary:
        teacher_var[1] += 4 * p_up * (1 - p_up) * d ** 2  # Var of d (2t - 1)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["prediction"] = {
        "teacher_std": teacher_var.sqrt().tolist(),
        "regression_A": a.tolist(),
        "regression_b": (a * m0 + c - m0).tolist(),
        "regression_var_ratio": (a ** 2 * sd0 ** 2 / teacher_var).tolist(),
        "distribution_match_abs_A": (teacher_var.sqrt() / sd0).tolist(),
    }
    if binary:
        # E||x - y||^2 of E[y|s], and of a student on a branch chosen independently of t.
        config["prediction"]["regression_pair_mse"] = (4 * p_up * (1 - p_up) * d ** 2
                                                       + (sd_n ** 2).sum().item())
        config["prediction"]["on_branch_pair_mse_min"] = (8 * p_up * (1 - p_up) * d ** 2
                                                          + (sd_n ** 2).sum().item())
    (out / "config.json").write_text(json.dumps(config, indent=2))

    if args.student_param == "affine":
        student = AffineStudent(s, m0)
        opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    elif args.student_param == "mlp":
        student = MLPStudent(s, args.mlp_width)
        opt = torch.optim.Adam(student.parameters(), lr=args.mlp_lr)
    else:
        student = ParticleStudent(s, m0)
        opt = torch.optim.SGD(student.parameters(), lr=args.particle_lr * args.num_samples)
    lims = axis_limits(y_mean, y_std, s.mean(0), s.std(0))
    field_scales = torch.tensor([args.field_scale])  # (k_toks=1, n_tau)
    smoothl1_beta = torch.tensor([args.smoothl1_beta])  # (k_toks=1,)
    exclude_self_positive, tie_self_negative = SELF_POSITIVE[args.drift_self_positive]

    snapshot_steps = args.snapshot_steps or sorted(
        {0, args.steps // 8, args.steps // 4, 3 * args.steps // 8, args.steps})
    snapshots = {}

    tau_cols = [f"lambda_tau{t:g}" for t in args.temperatures]
    fields = ["step", "loss", "w2", "pair_mse", "mean_err", "var_ratio_x", "var_ratio_y",
              "mu_x", "mu_y", "sigma_x", "sigma_y"]
    if args.student_param == "affine":
        fields += ["A_x", "A_y", "b_x", "b_y"]
    if binary:
        fields += ["gap_frac", "branch_up", "nn_s2t", "nn_t2s"]
    if args.loss == "drift":
        fields += ["S_j", "field_rms"] + tau_cols
    csv_file = open(out / "loss.csv", "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    writer.writeheader()

    t0 = time.time()
    # Step `s` logs the loss on the parameters BEFORE update s+1; the final iteration
    # (s == steps) only logs/plots the trained student and takes no optimizer step.
    for step in range(args.steps + 1):
        x = student()  # (N, 2), grad-carrying, same N samples every step
        if args.loss == "drift":
            loss, results = token_drifting_loss(
                x[:, None, :], y[:, None, :],  # one horizon: (N, k_toks=1, d_h=2)
                temperatures=args.temperatures,
                eta=args.eta,
                use_column_norm=args.use_column_norm,
                exclude_self_positive=exclude_self_positive,
                tie_self_negative=tie_self_negative,
                field_scales=field_scales,
            )
        else:
            loss = compute_smoothl1_loss(x[:, None, :], y[:, None, :], smoothl1_beta).loss

        with torch.no_grad():
            xd = x.detach().clone()
            mu, sigma = xd.mean(0), xd.std(0)
            w2 = gaussian_w2(mu, sigma, y_mean, y_std)
            var_ratio = sigma ** 2 / y_std ** 2
            row = {
                "step": step,
                "loss": loss.item(),
                "w2": w2,
                "pair_mse": (xd - y).pow(2).sum(-1).mean().item(),
                "mean_err": (mu - y_mean).norm().item(),
                "var_ratio_x": var_ratio[0].item(), "var_ratio_y": var_ratio[1].item(),
                "mu_x": mu[0].item(), "mu_y": mu[1].item(),
                "sigma_x": sigma[0].item(), "sigma_y": sigma[1].item(),
            }
            if args.student_param == "affine":
                row.update(A_x=student.A[0].item(), A_y=student.A[1].item(),
                           b_x=student.b[0].item(), b_y=student.b[1].item())
            student_labels = labels
            if binary:
                r = xd[:, 1] - r_center  # (N,), student h_2 residual from the gap middle
                dist = torch.cdist(xd, y)  # (N, N), [student i, teacher l]
                row.update(gap_frac=(r.abs() < d / 2).float().mean().item(),
                           branch_up=(r > 0).float().mean().item(),
                           nn_s2t=dist.min(1).values.mean().item(),
                           nn_t2s=dist.min(0).values.mean().item())
                student_labels = (r > 0).long()
            if args.loss == "drift":
                res = results[0]
                row.update(S_j=res.S_j.item(), field_rms=res.total_rms)
                row.update({col: d.lambda_tau for col, d in zip(tau_cols, res.per_temperature)})
            writer.writerow(row)
            csv_file.flush()

            want_frame = args.plot_every > 0 and (step % args.plot_every == 0 or step == args.steps)
            if want_frame or step in snapshot_steps:
                frame = dict(step=step, w2=w2, mu=mu, sigma=sigma, y=y, x=xd, labels=labels,
                             student_labels=student_labels)
                if step in snapshot_steps:
                    snapshots[step] = frame
                if want_frame:
                    fig, ax = plt.subplots(figsize=(7, 6.5))
                    draw_panel(ax, frame, y_mean, y_std, lims)
                    ax.text(0.98, 0.03, f"{run_label(args)} loss = {row['loss']:.3g}",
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

        if step % 100 == 0:
            print(f"step {step:5d}  loss {row['loss']:.4f}  W2 {w2:.4f}  pair_mse {row['pair_mse']:.4f}  "
                  f"var_ratio ({row['var_ratio_x']:.3f}, {row['var_ratio_y']:.3f})  "
                  + (f"gap_frac {row['gap_frac']:.3f}  nn_s2t {row['nn_s2t']:.3f}  " if binary else "")
                  + f"({time.time() - t0:.1f}s)", flush=True)

    csv_file.close()
    msg = (f"final  loss {row['loss']:.4f}  W2 {row['w2']:.4f}  pair_mse {row['pair_mse']:.4f}  "
           f"var_ratio ({row['var_ratio_x']:.3f}, {row['var_ratio_y']:.3f})")
    if args.student_param == "affine":
        msg += f"  A ({row['A_x']:.3f}, {row['A_y']:.3f})  b ({row['b_x']:.3f}, {row['b_y']:.3f})"
    if binary:
        msg += (f"  gap_frac {row['gap_frac']:.3f}  branch_up {row['branch_up']:.3f}  "
                f"nn_s2t {row['nn_s2t']:.3f}  nn_t2s {row['nn_t2s']:.3f}")
    print(msg + f"  ({time.time() - t0:.1f}s)")

    residuals = None
    if binary:  # h_2 residuals from the gap middle, final student vs teacher
        residuals = dict(teacher=y[:, 1] - r_center, student=xd[:, 1] - r_center, gap=d)
    torch.save(dict(loss=args.loss, label=run_label(args), teacher_mean=y_mean, teacher_std=y_std,
                    lims=lims, snapshots=snapshots, residuals=residuals), out / "snapshots.pt")
    steps_present = [st for st in snapshot_steps if st in snapshots]
    fig, axes = plt.subplots(1, len(steps_present), figsize=(5.2 * len(steps_present), 4.3), squeeze=False)
    for i, (ax, st) in enumerate(zip(axes[0], steps_present)):
        draw_panel(ax, snapshots[st], y_mean, y_std, lims, show_legend=(i == 0))
        if i > 0:
            ax.set_ylabel("")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"snapshots.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    if binary:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        draw_residual_hist(ax, residuals, run_label(args))
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"residual_hist.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    if args.gif and args.plot_every > 0:
        from PIL import Image

        frames = [Image.open(p) for p in sorted((out / "frames").glob("step_*.png"))]
        frames[0].save(out / "drift.gif", save_all=True, append_images=frames[1:], duration=60, loop=0)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
