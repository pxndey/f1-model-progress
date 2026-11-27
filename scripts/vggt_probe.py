#!/usr/bin/env python3
"""Run VGGT on a handful of frames from one release clip and score the path.

    $P scripts/vggt_probe.py --clip 9cf5c655... --frames /tmp/frames --step 0.6

The clip's own telemetry (train_telemetry.csv) is the ground truth: x_m/y_m
are metres in the first frame's frame, +x forward, +y left.  VGGT returns
camera poses up to scale, so the predicted path is fitted to the ground
truth with a 2D similarity (rotation, scale, translation) — the same freedom
the students are given.

Writes out/vggt_probe_<clip>.csv and plots/vggt_probe_<clip>.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parent.parent
FRAMES = Path("/private/var/folders/hy/shws03954j717ff86n515rcc0000gn/T/opencode/frames")
WEIGHTS = Path.home() / "models" / "vggt" / "model.pt"
TELEMETRY = Path("/Volumes/disk/f1/student_release/train_telemetry.csv")


def similarity_fit(src: np.ndarray, dst: np.ndarray, with_scale=True):
    """Least-squares 2D similarity dst ~= s * R @ src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    cov = D.T @ S / len(src)
    U, sig, Vt = np.linalg.svd(cov)
    fix = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        fix[-1, -1] = -1
    R = U @ fix @ Vt
    var_s = (S ** 2).sum() / len(src)
    scale = float(np.trace(np.diag(sig) @ fix) / var_s) if with_scale else 1.0
    t = mu_d - scale * R @ mu_s
    out = (R @ src.T).T * scale + t
    return scale, R, t, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--frames", type=Path, default=FRAMES)
    ap.add_argument("--step", type=float, default=0.6,
                    help="seconds between frames")
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--out", type=Path, default=PROJECT / "out")
    ap.add_argument("--plots", type=Path, default=PROJECT / "plots")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()

    tag = f"_{args.tag}" if args.tag else ""
    paths = sorted(args.frames.glob("f*.png"))
    if not paths:
        raise SystemExit(f"no frames in {args.frames}")
    times = np.arange(len(paths)) * args.step
    print(f"{len(paths)} frames, 0 to {times[-1]:.1f} s")

    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device {device}")
    model = VGGT()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model.eval().to(device)

    images = load_and_preprocess_images([str(p) for p in paths])
    print(f"input {tuple(images.shape)}")
    with torch.no_grad():
        pred = model(images.to(device))

    pose_enc = pred["pose_enc"]
    extri, intri = pose_encoding_to_extri_intri(
        pose_enc, images.shape[-2:])
    extri = extri[0].float().cpu().numpy()      # (S, 3, 4), world -> cam
    R = extri[:, :3, :3]
    t = extri[:, :3, 3]
    C = -np.einsum("sij,sj->si", R, t)          # camera centres in world
    intri = intri[0].float().cpu().numpy()
    np.savez(args.out / f"vggt_raw_{args.clip}{tag}.npz",
             extri=extri, intri=intri, times=times)
    fx = intri[:, 0, 0].mean()
    print(f"VGGT focal {fx:.1f} px at width {images.shape[-1]} "
          f"(true 980 at 1920 -> {980 * images.shape[-1] / 1920:.1f})")

    # camera 0's frame: x right, y down, z forward
    P = np.einsum("ij,sj->si", R[0], C - C[0])
    pred2 = np.c_[P[:, 2], -P[:, 0]]            # forward, left

    tele = pd.read_csv(TELEMETRY, usecols=["clip_id", "t_s", "x_m", "y_m"])
    tele = tele[tele.clip_id == args.clip].sort_values("t_s")
    if tele.empty:
        raise SystemExit(f"no telemetry for {args.clip}")
    gt = np.c_[np.interp(times, tele.t_s, tele.x_m),
               np.interp(times, tele.t_s, tele.y_m)]

    scale, R2, t2, aligned = similarity_fit(pred2, gt)
    err = np.linalg.norm(aligned - gt, axis=1)
    gt_len = np.linalg.norm(np.diff(gt, axis=0), axis=1).sum()
    pr_len = np.linalg.norm(np.diff(pred2, axis=0), axis=1).sum() * scale

    print(f"\nGT path      {gt_len:7.1f} m over {times[-1]:.1f} s")
    print(f"VGGT path    {pr_len:7.1f} m after scale ({scale:.4f}x)")
    print(f"error after similarity fit: mean {err.mean():.1f} m, "
          f"max {err.max():.1f} m, end {err[-1]:.1f} m")
    print("\n frame   t_s      GT x,y          VGGT x,y       err")
    for i in range(len(times)):
        print(f" {i:5d} {times[i]:5.1f}  ({gt[i,0]:7.1f},{gt[i,1]:7.1f})"
              f"  ({aligned[i,0]:7.1f},{aligned[i,1]:7.1f})  {err[i]:6.1f}")

    args.out.mkdir(exist_ok=True)
    rows = pd.DataFrame(dict(frame=range(len(times)), t_s=times,
                             gt_x=gt[:, 0], gt_y=gt[:, 1],
                             vggt_x=aligned[:, 0], vggt_y=aligned[:, 1],
                             err_m=err))
    rows.to_csv(args.out / f"vggt_probe_{args.clip}{tag}.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    args.plots.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(gt[:, 0], gt[:, 1], "-o", color="black", ms=4, lw=1.5,
            label=f"telemetry ({gt_len:.0f} m)")
    ax.plot(aligned[:, 0], aligned[:, 1], "-o", color="#d64545", ms=4,
            lw=1.5, label=f"VGGT ({pr_len:.0f} m, {scale:.2f}x)")
    ax.plot(0, 0, "s", color="#1a9e55", ms=8, label="first frame")
    ax.set_aspect("equal")
    ax.grid(alpha=.3)
    ax.set_xlabel("forward, m")
    ax.set_ylabel("left, m")
    ax.set_title(f"{args.clip}  ·  {len(times)} frames over {times[-1]:.1f} s\n"
                 f"mean error {err.mean():.1f} m, max {err.max():.1f} m")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.plots / f"vggt_probe_{args.clip}{tag}.png", dpi=130)
    print(f"\nwrote {args.out / f'vggt_probe_{args.clip}{tag}.csv'}")
    print(f"wrote {args.plots / f'vggt_probe_{args.clip}{tag}.png'}")


if __name__ == "__main__":
    main()
