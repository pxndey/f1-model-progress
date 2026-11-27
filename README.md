> Progress log: recovering an F1 onboard camera's path from video with a
> pretrained 3D model (VGGT), scored against the car's own telemetry.
> Mirror of a private project repo, updated as runs finish.

# MODEL-LOG — pretrained 3D models on the F1 clips

Running log for the model work. This file is the state.
Last updated 2026-11-26 23:05 EST.

## Right now

| job | state | where |
|---|---|---|
| VGGT zero-shot on the validation set | **running**, 44 of 10,420 clips, ETA ~12.5 h | `out/vggt_val.csv` |
| Camera-head fine-tune | **done**, three checkpoints evaluated on 32 held-out clips | `out/vggt_ft/` |

Next when the validation run lands: per-track summary and a figure. The
tuned head is not being used for that run — it is the zero-shot benchmark.

## The question

Can a pretrained 3D model recover the camera path from an F1 onboard clip,
well enough to place the car on the track? Which framing works? Does a small
fine-tune beat zero-shot?

## Hardware and setup

- Apple M4 Pro, 24 GB, MPS. No CUDA.
- `~/venvs/vggt` — torch 2.15, VGGT installed from `~/src/vggt`.
- Weights: `~/models/vggt/model.pt` (4.79 GB, `facebook/VGGT-1B`, CC-BY-NC).
- 10 frames at 518 px: **4.0 s forward**. fp16 autocast saves only 12%.
  Batching clips is worse (B=4 → 14.5 s/clip, memory pressure).
- Everything runs from the release clips; ground truth is the release
  telemetry, scored with a 2D similarity fit (rotation, scale, translation).

## Results so far

**Monaco clip `9cf5c655…`, 10 frames, 0.2 s apart, 119 m** — zero-shot:

| framing | mean error | max |
|---|---:|---:|
| whole frame | 30.5 m | 55.9 m |
| car cropped (top 1040×480) | **3.6 m** | 8.6 m |
| car cropped, 0.6 s spacing (233 m) | 54.5 m | 122.0 m |

**Validation, zero-shot (first 44 clips, Abu Dhabi only):**
mean 14.7 m, median 12.3 m, 90th pct 27.1 m, on paths of ~114 m.

**Held-out 32 train clips (2 per track), mean / median error:**

| head | mean | median | 90th pct |
|---|---:|---:|---:|
| pretrained | 10.77 m | 8.86 m | 18.00 m |
| fine-tuned, translation + focal | **7.85 m** | **6.59 m** | **11.03 m** |
| fine-tuned, translation + focal + rotation | 10.56 m | 8.71 m | 18.43 m |

Translation + focal helps on **29 of 32 clips**, median improvement 25%.
Biggest wins: Belgium 9.0 → 3.2 m, China 18.4 → 9.7 m, Japan 15.2 → 7.4 m.
It loses slightly on Austria (5.7 → 6.8) and Azerbaijan (8.4 → 9.1).

Adding the rotation term made it worse (10.56 m), so the winner ignores
rotation and trains only where the camera is and what lens it has. That is
also the quantity being scored: with a similarity fit, a global rotation is
free; only the shape of the path matters.

## What we found

1. **There is no DROID-SLAM on Hugging Face.** Official code is CUDA-only.
   Available: VGGT (4.8 GB), MASt3R (2.6 GB), DUSt3R (2.1 GB), SLAM3R
   (2–4 GB). VGGT was picked because it returns poses directly.
2. **The car body breaks zero-shot VGGT.** The halo, nose, helmet and
   F1 TV logos are static relative to the camera and fill the bottom half of
   every frame. The model locks onto them and the path collapses. Cropping
   the top 1040×480 fixes it: 30.5 m → 3.6 m on the Monaco clip.
3. **The lens prior is wrong.** VGGT predicts 486 px at 518 width where the
   true focal is 264 px — it assumes ≈56° and the onboard camera is ≈89°.
4. **0.6 s between frames (26 m) is too far.** 0.2 s works, 0.6 s does not.
5. **Head-only fine-tuning helps, but only the translation + focal part.**
   Freezing the aggregator and training `camera_head` (216M params) on 288
   clips cut mean error from 10.77 to 7.85 m. Adding a rotation loss made it
   worse (10.56 m): it trades away the thing being scored. The first run
   accidentally had a dead rotation term (trace-clamp bug), and that
   accident turned out to be the better objective.

## Timeline

- 21:00 HF survey; no DROID-SLAM weights; VGGT chosen.
- 21:20 env `~/venvs/vggt`, weights downloaded (had to switch to the Xet
  transfer; single-stream was 300 KB/s, Xet gave 14 MB/s).
- 21:40 `scripts/vggt_probe.py`; first run 48 m mean. Found the car occluder.
- 22:00 car crop works: 3.6 m. FOV prior measured.
- 22:20 `scripts/vggt_batch.py`, 20-clip smoke test (4.3 s/clip), full
  validation run started, paused at 44 clips for the fine-tune.
- 22:05 `scripts/vggt_head_finetune.py`; 320 clips prepared (32 held out).
- 22:17 first tune (300 steps) → 7.85 m. Rotation loss stuck at π/2.
- 22:35 found the bug: trace clamped to [-1,1] before `(tr-1)/2`, so every
  angle under 90° was thrown away. Fixed, retraining.
- 22:50 retrain done (300 steps). Eval: pretrained 10.77, t+f 7.85, full
  10.56. The rotation term hurts. Winner: translation + focal.
- 23:05 validation run restarted; public log mirror published.

## Gotchas

- **Trace clamp bug.** `tr = (R1*R2).sum()` is in [-1, 3]. Clamp the cosine
  `(tr-1)/2`, never the trace. A clamped trace gives `acos(0) = π/2` and a
  dead rotation branch.
- **Crop, don't mask by hand.** The top 1040×480 of the 1920×1080 frame is
  the part without the car. Crop before resizing to 518 wide.
- **GT gauge.** Build GT with camera 0 at identity: `R0C` maps forward/left/up
  to x-right/y-down/z-forward; the extrinsics are rebased by `T_i @ T_0⁻¹`.
  Round-trips through `extri_intri_to_pose_encoding` to 3e-6.
- **Scale.** VGGT's world scale is arbitrary (≈1/11000 of metres here). All
  scoring and the training loss normalise it away.
- **Frame decode.** `cv2` reading 91 frames and keeping every 10th is ≈0.3 s;
  per-frame seeks are much slower.

## Files

- `scripts/vggt_probe.py` — one clip, one framing; writes a CSV and a plot.
- `scripts/vggt_batch.py` — validation run, resumable, `out/vggt_val.csv`.
- `scripts/vggt_head_finetune.py` — `--mode prepare|train|eval`.
- `out/vggt_ft/` — frames cache (4.5 GB), `index.json`, checkpoints.
- `plots/vggt_probe_compare.png` — the three framings.
- `HANDOFF.md` §9 — the short version for the next agent.

## Open decisions

- Run the tuned head over all 10,440 validation clips too? That is another
  ~12 h run. It wins 27% on the 32 held-out clips, so probably yes, after the
  zero-shot run finishes.
- Try a longer t+f tune (600–900 steps) or more clips? Cheap enough to test
  once the zero-shot run is done.
- Longer tune, or LoRA on the aggregator? The aggregator is the part that
  sees the car and the wide lens; the head can only partly compensate.
- Scoring for the release is still undecided (separate from this work).
