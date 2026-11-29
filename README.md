> Progress log: recovering an F1 onboard camera's path from video with a
> pretrained 3D model (VGGT), scored against the car's own telemetry.
> Mirror of a private project repo, updated as runs finish.

# MODEL-LOG — pretrained 3D models on the F1 clips

Running log for the model work. This file is the state.
Last updated 2026-11-28 20:45 EST.

## Right now

| job | state | where |
|---|---|---|
| VGGT zero-shot on the validation set | **done**, 10,440 / 10,440, median 8.58 m | `out/vggt_val.csv` |
| Tuned head over the same clips | **done**, median 6.39 m, every track better | `out/vggt_val_tuned.csv` |
| 4-channel (inverted depth) fine-tune | done: 9.51 m, worse than RGB-only 7.85 m | `out/vggt_ft/head_depth.pt` |
| Camera-head fine-tune (RGB) | done; 7.85 m vs 10.77 m pretrained — current best | `out/vggt_ft/` |

The tuned run started at 08:39 and finished at 20:35 with no battery cuts.
Nothing is running now.

Runs are wrapped in

```sh
scripts/charge_supervisor.sh   # wait 50% -> run -> cut at 20% -> wait
scripts/battery_watch.py --floor 20 --strikes 1 --interval 60
caffeinate -i                  # NOT -d: keeping the display awake drained 80% -> 32%
```

Logs: `out/vggt_supervisor.log` (waits/starts/stops), `out/vggt_watch.log`
(battery every minute), `out/vggt_val.log` and `out/vggt_val_tuned.log`
(clips/s).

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

**Validation, zero-shot, all 10,440 clips:** mean **9.80 m**, median
**8.58 m**, 90th pct 18.74 m, 99th pct 29.77 m; median clip path 89 m.
Figure: `plots/vggt_val_tracks.png`.

Best tracks (median): Italy 5.3, Azerbaijan 5.9, Las Vegas 5.9, Canada 6.1,
Monaco 6.2, US 6.7. Worst: Bahrain 15.6, Netherlands 13.8, Austria 13.1,
Spain 12.6, Japan 11.7, Hungary 11.6. The first 44 clips (Abu Dhabi) read
14.7 m mean, 12.3 m median, the worst stretch.

The 32 held-out *train* clips scored 10.77 m mean with the same head, so the
two sets are comparable, with validation slightly easier (9.80 m).

**Full validation, all 10,440 clips, pretrained vs tuned head:**

| | mean | median | worst-frame mean |
|---|---:|---:|---:|
| pretrained | 9.80 m | 8.58 m | 19.93 m |
| **tuned (translation + focal)** | **7.48 m** | **6.39 m** | **15.30 m** |

**8,016 of 10,440 clips improved (77%)**, median clip improvement 20%, and
**every one of the 24 tracks improved**. Biggest gains: Bahrain 15.6 → 9.9,
Netherlands 13.8 → 9.0, Austria 13.1 → 7.7, Spain 12.6 → 8.8, Japan
11.7 → 7.9, Hungary 11.6 → 7.5. The weakest track is now Bahrain at 9.9 m.
Figure: `plots/vggt_val_ab.png`.

This is the number that matters: the head was trained on 288 *train* clips
and never saw these, so the gain is real, not memorisation.

**Held-out 32 train clips (2 per track), mean / median error:**

| head | mean | median | 90th pct |
|---|---:|---:|---:|
| pretrained | 10.77 m | 8.86 m | 18.00 m |
| fine-tuned, translation + focal | **7.85 m** | **6.59 m** | **11.03 m** |
| fine-tuned, translation + focal + rotation | 10.56 m | 8.71 m | 18.43 m |
| fine-tuned, translation + focal + depth 4th channel | 9.51 m | 7.24 m | 15.46 m |

Translation + focal helps on **29 of 32 clips**, median improvement 25%.
Biggest wins: Belgium 9.0 → 3.2 m, China 18.4 → 9.7 m, Japan 15.2 → 7.4 m.
It loses slightly on Austria (5.7 → 6.8) and Azerbaijan (8.4 → 9.1).

Adding the rotation term made it worse (10.56 m), so the winner ignores
rotation and trains only where the camera is and what lens it has. That is
also the quantity being scored: with a similarity fit, a global rotation is
free; only the shape of the path matters.

**The depth 4th channel did not pay off** (9.51 m vs 7.85 m for RGB-only).
It beats pretrained, and it is the best result on the US GP (1.65 m vs
5.68 m), but it loses overall. Feeding a new input channel means the patch
embed has to relearn, and 300 steps on 288 clips is not enough to pay that
back — or the cue is simply redundant, since VGGT already predicts geometry.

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
- 23:30 battery fell 80 -> 32 during the first validation run: `caffeinate
  -d` kept the display awake. Switched to `-i` and put every run under
  `battery_watch.py --floor 20`.
- 23:35 Depth Anything on a frame: car is nearest, inverts to a dark car.
- 23:40 depth cached for 320 clips (~5 min), 4-channel patch embed built.
- 00:05 4-channel tune done: 9.51 m. RGB-only 7.85 m stays the best.
- 00:10 battery at 21%, long runs held.
- 00:25 a one-shot waiter started the run at 51%, but the battery fell to
  34% again; the charger is smaller than the load.
- 01:09 replaced it with `scripts/charge_supervisor.sh`, which cycles
  50% → run → 20% cut → 50% again, until all clips are done.
- 01:27–09:01 seven cycles, 5,983 clips, all ok. Laptop shut down at 09:05.
- 2026-11-28 03:28 resumed at 63%; ran 5 h straight with no battery cut and
  finished all 10,440 at 08:32 (rc=0). Charger kept up this time.
- 08:39 started the tuned head over the same clips; no battery cuts, done
  at 20:35 (rc=0). 7.48 m mean / 6.39 m median against 9.80 / 8.58.
- 10:15 the release tarballs finished uploading to the Torch DTN and were
  verified there by member count (15,241 / 10,441 / 28).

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

## 4th channel: inverted depth (2026-11-26 23:55)

Depth Anything V2 Small on a frame: the car (halo, nose, helmet) is the
nearest thing, so it is the brightest region; the road is mid-grey. Inverted,
the car goes dark and the road/walls stay light — a "not the car" cue.
Figure: `plots/depth_anything_inverse.png`, script `scripts/depth_probe.py`.

How it is fed in:

- `scripts/depth_cache.py` runs Depth Anything on all 320 cached clips and
  stores inverted depth as uint8 (10, 480, 1040), normalised per clip so the
  10 frames share a scale. ~0.9 s/clip.
- `scripts/vggt_head_finetune.py --depth` prepends it as a 4th channel after
  resizing to 518x238, and replaces the patch-embed conv 3->1024 with
  4->1024: the pretrained RGB kernels are copied and the 4th is their mean.
- The aggregator's normalisation buffers are extended to 4 channels (0/1),
  and its `C_in != 3` guard was relaxed to `not in (3, 4)` in the local
  editable install (`~/src/vggt/vggt/models/aggregator.py`, one line).
- Trainable: patch embed + camera head. Same 300 steps, same loss (t + f;
  rotation is dropped — it hurt).

The 320 clips' depth cache is 1.6 GB in `out/vggt_ft/depth/`.

## Open decisions

- The tuned head is now the default: it wins on 77% of validation clips and
  every track. The next gain would have to come from the aggregator (LoRA or
  a real fine-tune on the HPC), not the head.
- The depth channel needs more training than 300 steps to be judged fairly;
  keep it as a possible follow-up, not a result.
- Try a longer t+f tune (600–900 steps) or more clips? Cheap enough to test
  once the zero-shot run is done.
- Longer tune, or LoRA on the aggregator? The aggregator is the part that
  sees the car and the wide lens; the head can only partly compensate.
- Scoring for the release is still undecided (separate from this work).
