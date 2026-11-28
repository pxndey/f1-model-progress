#!/usr/bin/env python3
"""VGGT zero-shot on every validation clip, scored against the answer key.

For each clip: take 10 frames 0.2 s apart (the spacing that worked in
scripts/vggt_probe.py), crop out the car (top 1040x480 of the 1920x1080
frame), run VGGT, and fit the predicted camera path to the clip's own
telemetry with a 2D similarity (rotation, scale, translation).  That is the
freedom the students get.

Writes one row per clip to out/vggt_val.csv and resumes: clips already in
the file are skipped, so it can be stopped and restarted at any time.

    $P scripts/vggt_batch.py --limit 20          # smoke test
    $P scripts/vggt_batch.py                     # all 10,440, about 13 h
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
CLIPS = Path("/Volumes/disk/f1/student_release/validation")
LABELS = Path("/Volumes/disk/f1/student_admin/validation_labels.csv")
TELEMETRY = Path("/Volumes/disk/f1/student_admin/validation_telemetry.csv")
WEIGHTS = Path.home() / "models" / "vggt" / "model.pt"

NFRAMES = 10
STEP_S = 0.2
FPS = 50
CROP_X, CROP_Y, CROP_W, CROP_H = 440, 0, 1040, 480
FIELDS = ["clip_id", "track", "err_mean", "err_max", "err_end",
          "gt_len", "pred_len", "scale", "n_frames", "ms", "status"]


def load_gt() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    d = pd.read_csv(TELEMETRY, usecols=["clip_id", "t_s", "x_m", "y_m"])
    out = {}
    for cid, g in d.groupby("clip_id", sort=False):
        g = g.sort_values("t_s")
        out[cid] = (g.t_s.to_numpy(float), g.x_m.to_numpy(float),
                    g.y_m.to_numpy(float))
    return out


def read_frames(path: Path) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    want = [i for i in range(0, NFRAMES * int(FPS * STEP_S), int(FPS * STEP_S))]
    last = want[-1]
    frames = {}
    i = 0
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            frames[i] = frame[CROP_Y:CROP_Y + CROP_H,
                              CROP_X:CROP_X + CROP_W]
        i += 1
    cap.release()
    if len(frames) < NFRAMES:
        return None
    return np.stack([frames[k] for k in want])


def prep(frames: np.ndarray) -> torch.Tensor:
    out = []
    for f in frames:
        img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        w, h = img.size
        nh = round(h * (518 / w) / 14) * 14
        img = img.resize((518, nh), Image.Resampling.BICUBIC)
        out.append(torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float()
                   / 255.0)
    return torch.stack(out)


def similarity_fit(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    cov = D.T @ S / len(src)
    U, sig, Vt = np.linalg.svd(cov)
    fix = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        fix[-1, -1] = -1
    R = U @ fix @ Vt
    var_s = (S ** 2).sum() / len(src)
    scale = float(np.trace(np.diag(sig) @ fix) / var_s)
    t = mu_d - scale * R @ mu_s
    return scale, (R @ src.T).T * scale + t


def score(extri: np.ndarray, gt: tuple[np.ndarray, np.ndarray, np.ndarray]):
    R, t = extri[:, :3, :3], extri[:, :3, 3]
    C = -np.einsum("sij,sj->si", R, t)
    P = np.einsum("ij,sj->si", R[0], C - C[0])
    pred = np.c_[P[:, 2], -P[:, 0]]
    times = np.arange(len(pred)) * STEP_S
    ts, gx, gy = gt
    g = np.c_[np.interp(times, ts, gx), np.interp(times, ts, gy)]
    ok = np.isfinite(g).all(0)
    if not ok.all():
        return None
    scale, aligned = similarity_fit(pred, g)
    err = np.linalg.norm(aligned - g, axis=1)
    gt_len = float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum())
    pr_len = float(np.linalg.norm(np.diff(pred, axis=0), axis=1).sum() * scale)
    return dict(err_mean=float(err.mean()), err_max=float(err.max()),
                err_end=float(err[-1]), gt_len=gt_len, pred_len=pr_len,
                scale=scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", type=Path, default=PROJECT / "out" / "vggt_val.csv")
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="camera-head weights to load instead of the pretrained")
    args = ap.parse_args()

    labels = pd.read_csv(LABELS)
    if args.offset:
        labels = labels.iloc[args.offset:]
    if args.limit:
        labels = labels.head(args.limit)
    todo = labels[["clip_id", "track"]].copy()

    done = set()
    if args.out.exists():
        with open(args.out, encoding="utf-8") as f:
            done = {r["clip_id"] for r in csv.DictReader(f)}
        todo = todo[~todo.clip_id.isin(done)]
    print(f"{len(todo):,} clips to do, {len(done):,} already done", flush=True)

    gt = load_gt()

    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location="cpu")
        if isinstance(ck, dict) and "head" in ck:
            ck = ck["head"]
        model.camera_head.load_state_dict(ck)
        print(f"head: {args.checkpoint}", flush=True)
    model.eval().to("mps")

    new = not args.out.exists()
    f = open(args.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()

    t0 = time.time()
    for n, row in enumerate(todo.itertuples(), 1):
        t = time.time()
        rec = dict(clip_id=row.clip_id, track=row.track, n_frames=NFRAMES,
                   status="ok")
        try:
            frames = read_frames(CLIPS / f"{row.clip_id}.mp4")
            if frames is None:
                rec["status"] = "read_fail"
            elif row.clip_id not in gt:
                rec["status"] = "no_gt"
            else:
                x = prep(frames).to("mps")
                with torch.no_grad():
                    out = model(x)
                extri, _ = pose_encoding_to_extri_intri(
                    out["pose_enc"], x.shape[-2:])
                s = score(extri[0].float().cpu().numpy(), gt[row.clip_id])
                if s is None:
                    rec["status"] = "bad_gt"
                else:
                    rec.update(s)
        except Exception as e:                     # keep the run going
            rec["status"] = f"error: {type(e).__name__}: {e}"[:120]
        rec["ms"] = int((time.time() - t) * 1000)
        w.writerow(rec)
        f.flush()
        if n % 20 == 0 or n == len(todo):
            el = time.time() - t0
            per = el / n
            left = per * (len(todo) - n)
            print(f"{n:,}/{len(todo):,}  {per:.2f}s/clip  "
                  f"eta {left / 3600:.1f}h", flush=True)

    f.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
