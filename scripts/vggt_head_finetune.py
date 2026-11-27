#!/usr/bin/env python3
"""Fine-tune VGGT's camera head on F1 clips, with everything else frozen.

The aggregator never sees a gradient (it runs under no_grad), so this is the
"last few layers" version: only model.camera_head is trained.  The clips are
prepared once into out/vggt_ft/frames/<clip>.npy (10 frames, 0.2 s apart,
car cropped out), and the GT pose for each frame comes from the clip's own
telemetry: camera 0 is the origin, +x forward, +y left.

    $P scripts/vggt_head_finetune.py --mode prepare --clips 320
    $P scripts/vggt_head_finetune.py --mode train --steps 400
    $P scripts/vggt_head_finetune.py --mode eval --checkpoint out/vggt_ft/head.pt

The loss is scale-free: predicted and GT camera centres are both rebased to
frame 0 and the translation term is normalised by the GT path scale, so the
unknown world scale does not matter.  Rotation is a geodesic angle, focal is
compared in radians of field of view.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
RELEASE = Path("/Volumes/disk/f1/student_release")
TRAIN_CSV = RELEASE / "train.csv"
TRAIN_TELEMETRY = RELEASE / "train_telemetry.csv"
WEIGHTS = Path.home() / "models" / "vggt" / "model.pt"
CACHE = PROJECT / "out" / "vggt_ft"

NFRAMES = 10
STEP_S = 0.2
FPS = 50
CROP_X, CROP_Y, CROP_W, CROP_H = 440, 0, 1040, 480
IN_W, IN_H = 518, 238
R0C = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)


def rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def read_frames(path: Path) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    want = list(range(0, NFRAMES * int(FPS * STEP_S), int(FPS * STEP_S)))
    frames, i = {}, 0
    while i <= want[-1]:
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            frames[i] = frame[CROP_Y:CROP_Y + CROP_H, CROP_X:CROP_X + CROP_W]
        i += 1
    cap.release()
    if len(frames) < NFRAMES:
        return None
    return np.stack([frames[k] for k in want])


def prep(frames: np.ndarray, depth=None) -> torch.Tensor:
    out = []
    for i, f in enumerate(frames):
        img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        img = img.resize((IN_W, IN_H), Image.Resampling.BICUBIC)
        t = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
        if depth is not None:
            d = Image.fromarray(depth[i]).resize(
                (IN_W, IN_H), Image.Resampling.BICUBIC)
            t = torch.cat([t, torch.from_numpy(np.asarray(d))[None]
                           .float() / 255.0])
        out.append(t)
    return torch.stack(out)


def add_depth_channel(model):
    """4th input channel: copy the RGB kernels, average them for the new one."""
    import torch.nn as nn
    conv = model.aggregator.patch_embed.patch_embed.proj
    new = nn.Conv2d(4, conv.out_channels, conv.kernel_size, conv.stride,
                    conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = conv.weight
        new.weight[:, 3] = conv.weight.mean(dim=1)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    model.aggregator.patch_embed.patch_embed.proj = new
    # the aggregator normalises with 3-channel ImageNet stats; give the 4th
    # channel mean 0 / std 1
    agg = model.aggregator
    mean, std = agg._resnet_mean, agg._resnet_std
    if mean.shape[2] == 3:
        agg._resnet_mean = torch.cat(
            [mean, torch.zeros_like(mean[:, :, :1])], 2)
        agg._resnet_std = torch.cat(
            [std, torch.ones_like(std[:, :, :1])], 2)
    return new


def prepare(clips: int, seed: int = 0):
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "frames").mkdir(exist_ok=True)
    tr = pd.read_csv(TRAIN_CSV)
    tr["track"] = tr["track"].str.normalize("NFC")
    per = max(4, clips // tr["track"].nunique())
    pick = pd.concat([g.sample(min(len(g), per), random_state=seed)
                      for _, g in tr.groupby("track")])
    pick = pick.sample(frac=1, random_state=seed).head(clips).reset_index(drop=True)

    tele = pd.read_csv(TRAIN_TELEMETRY,
                       usecols=["clip_id", "t_s", "x_m", "y_m",
                                "heading_deg"])
    tele = tele[tele.clip_id.isin(set(pick.clip_id))]
    by = {c: g.sort_values("t_s") for c, g in tele.groupby("clip_id",
                                                          sort=False)}

    index, split = [], {}
    for n, r in enumerate(pick.itertuples()):
        frames = read_frames(RELEASE / "train" / f"{r.clip_id}.mp4")
        if frames is None or r.clip_id not in by:
            continue
        g = by[r.clip_id]
        ts = np.arange(NFRAMES) * STEP_S
        x = np.interp(ts, g.t_s, g.x_m)
        y = np.interp(ts, g.t_s, g.y_m)
        h = np.deg2rad(np.interp(ts, g.t_s, g.heading_deg))
        np.save(CACHE / "frames" / f"{r.clip_id}.npy", frames)
        index.append(dict(clip_id=r.clip_id, track=r.track,
                          x=x.tolist(), y=y.tolist(), heading=h.tolist(),
                          focal=float(r.focal_px)))
        split[r.clip_id] = "val" if n % 10 == 0 else "train"
    json.dump({"index": index, "split": split},
              open(CACHE / "index.json", "w"))
    print(f"prepared {len(index)} clips "
          f"({sum(v == 'val' for v in split.values())} held out)")


def gt_extrinsics(item) -> np.ndarray:
    """(S,3,4) world->camera, camera 0 at the origin and identity."""
    x = np.asarray(item["x"]); y = np.asarray(item["y"])
    h = np.asarray(item["heading"])
    n = len(x)
    T = np.zeros((n, 3, 4))
    for i in range(n):
        R = R0C @ rz(-h[i])
        C = np.array([x[i], y[i], 0.0])
        T[i, :3, :3] = R
        T[i, :3, 3] = -R @ C
    T0 = np.eye(4)
    T0[:3] = T[0]
    inv = np.linalg.inv(T0)
    out = np.zeros((n, 3, 4))
    for i in range(n):
        M = np.eye(4)
        M[:3] = T[i]
        out[i] = (M @ inv)[:3]
    return out


def gt_pose_enc(item) -> torch.Tensor:
    from vggt.utils.pose_enc import extri_intri_to_pose_encoding
    ext = torch.tensor(gt_extrinsics(item), dtype=torch.float32)[None]
    f = item["focal"] * IN_W / 1920.0
    K = torch.tensor([[f, 0, IN_W / 2], [0, f, IN_H / 2],
                      [0, 0, 1]], dtype=torch.float32)[None, None].repeat(1, NFRAMES, 1, 1)
    return extri_intri_to_pose_encoding(ext, K, (IN_H, IN_W))[0]


def rebase(extri: torch.Tensor) -> torch.Tensor:
    """Make frame 0 identity, so predicted and GT share a gauge."""
    M = torch.eye(4, dtype=extri.dtype, device=extri.device)
    M[:3] = extri[0]
    Mi = torch.linalg.inv(M)
    out = torch.empty_like(extri)
    for i in range(len(extri)):
        A = torch.eye(4, dtype=extri.dtype, device=extri.device)
        A[:3] = extri[i]
        out[i] = (A @ Mi)[:3]
    return out


def loss_fn(pred_extri, gt_extri):
    P = rebase(pred_extri)
    G = rebase(gt_extri)
    # translation, scale-free
    tp = P[:, :3, 3]
    tg = G[:, :3, 3]
    s = tg.norm(dim=1).mean() / tp.norm(dim=1).mean().clamp_min(1e-8)
    l_t = (s * tp - tg).abs().mean() / tg.abs().mean().clamp_min(1e-8)
    # rotation, geodesic angle
    Rp, Rg = P[:, :3, :3], G[:, :3, :3]
    tr = (Rp * Rg).sum(dim=(1, 2))
    l_r = torch.acos(((tr - 1) / 2).clamp(-1, 1)).mean()
    return l_t, l_r


def load_model():
    from vggt.models.vggt import VGGT
    m = VGGT()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    m.load_state_dict(state)
    return m


def train(steps: int, lr: float, out: Path, depth: bool = False):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    data = json.load(open(CACHE / "index.json"))
    items = {i["clip_id"]: i for i in data["index"]}
    train_ids = [i["clip_id"] for i in data["index"]
                 if data["split"][i["clip_id"]] == "train"]
    print(f"{len(train_ids)} train clips, {steps} steps")

    model = load_model()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.camera_head.parameters():
        p.requires_grad_(True)
    proj = add_depth_channel(model) if depth else None
    if proj is not None:
        for p in proj.parameters():
            p.requires_grad_(True)
    model = model.to("mps")
    n_par = sum(p.numel() for p in model.camera_head.parameters())
    print(f"camera head: {n_par/1e6:.1f}M params")
    params = list(model.camera_head.parameters())
    if proj is not None:
        params += list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=lr)

    rng = np.random.default_rng(0)
    t0 = time.time()
    for step in range(1, steps + 1):
        cid = train_ids[rng.integers(len(train_ids))]
        item = items[cid]
        d = np.load(CACHE / "depth" / f"{cid}.npy") if depth else None
        x = prep(np.load(CACHE / "frames" / f"{cid}.npy"), d).to("mps")[None]
        gt = gt_pose_enc(item).to("mps")[None]
        gt_e = torch.tensor(gt_extrinsics(item), dtype=torch.float32,
                            device="mps")[None]

        with torch.no_grad():
            tokens, _ = model.aggregator(x)
        pose_list = model.camera_head(tokens)
        pred = pose_list[-1]
        ext, _ = pose_encoding_to_extri_intri(pred, x.shape[-2:])
        l_t, l_r = loss_fn(ext[0], gt_e[0])
        l_f = (pred[0, :, 7:] - gt[0, :, 7:]).abs().mean()
        loss = l_t + l_r + 0.5 * l_f
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == 1:
            el = time.time() - t0
            print(f"{step}/{steps}  loss {loss.item():.4f} "
                  f"(t {l_t.item():.3f}, r {l_r.item():.3f}, "
                  f"f {l_f.item():.3f})  {el/step:.1f}s/step", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"head": model.camera_head.state_dict(),
                "proj": proj.state_dict() if proj is not None else None}, out)
    print(f"wrote {out}")


def evaluate(checkpoint: Path | None, limit: int = 0, depth: bool = False):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    data = json.load(open(CACHE / "index.json"))
    items = {i["clip_id"]: i for i in data["index"]}
    ids = [i["clip_id"] for i in data["index"]
           if data["split"][i["clip_id"]] == "val"]
    if limit:
        ids = ids[:limit]
    model = load_model()
    proj = add_depth_channel(model) if depth else None
    if checkpoint:
        ck = torch.load(checkpoint, map_location="cpu")
        if isinstance(ck, dict) and "head" in ck:
            model.camera_head.load_state_dict(ck["head"])
            if depth and ck.get("proj") is not None:
                proj.load_state_dict(ck["proj"])
        else:
            model.camera_head.load_state_dict(ck)
    model.eval().to("mps")

    errs = []
    for cid in ids:
        item = items[cid]
        d = np.load(CACHE / "depth" / f"{cid}.npy") if depth else None
        x = prep(np.load(CACHE / "frames" / f"{cid}.npy"), d).to("mps")[None]
        with torch.no_grad():
            out = model(x)
        ext, _ = pose_encoding_to_extri_intri(out["pose_enc"], x.shape[-2:])
        E = ext[0].float().cpu().numpy()
        R, t = E[:, :3, :3], E[:, :3, 3]
        C = -np.einsum("sij,sj->si", R, t)
        Pp = np.einsum("ij,sj->si", R[0], C - C[0])
        pred2 = np.c_[Pp[:, 2], -Pp[:, 0]]
        gt = np.c_[item["x"], item["y"]]
        mu_s, mu_d = pred2.mean(0), gt.mean(0)
        S, D = pred2 - mu_s, gt - mu_d
        U, sig, Vt = np.linalg.svd(D.T @ S / len(S))
        fix = np.eye(2)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            fix[-1, -1] = -1
        Rf = U @ fix @ Vt
        sc = float(np.trace(np.diag(sig) @ fix) / ((S ** 2).sum() / len(S)))
        aligned = (Rf @ pred2.T).T * sc + (mu_d - sc * Rf @ mu_s)
        e = np.linalg.norm(aligned - gt, axis=1)
        errs.append((cid, item["track"], e.mean(), e.max()))
    df = pd.DataFrame(errs, columns=["clip_id", "track", "err_mean",
                                     "err_max"])
    tag = checkpoint.stem if checkpoint else "pretrained"
    df.to_csv(CACHE / f"eval_{tag}.csv", index=False)
    print(df.groupby("track")[["err_mean", "err_max"]].mean().round(2))
    print(f"\nall {len(df)} clips: mean {df.err_mean.mean():.2f} m, "
          f"median {df.err_mean.median():.2f} m, "
          f"90th pct {df.err_mean.quantile(.9):.2f} m")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prepare", "train", "eval"],
                    required=True)
    ap.add_argument("--clips", type=int, default=320)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--checkpoint", type=Path,
                    default=CACHE / "head.pt")
    ap.add_argument("--out", type=Path, default=CACHE / "head.pt")
    ap.add_argument("--depth", action="store_true",
                    help="feed inverted Depth Anything as a 4th channel")
    args = ap.parse_args()
    if args.mode == "prepare":
        prepare(args.clips)
    elif args.mode == "train":
        train(args.steps, args.lr, args.out, args.depth)
    else:
        ck = args.checkpoint if args.checkpoint.exists() else None
        print("checkpoint:", ck)
        evaluate(ck, depth=args.depth)


if __name__ == "__main__":
    main()
