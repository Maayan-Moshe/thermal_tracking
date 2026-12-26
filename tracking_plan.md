# Home Assignment 3: Detection and Precision Tracking System

**Goal:** Evaluate single-person tracking on prerecorded footage. Produce two synchronized files per movie: a frame-by-frame JSON record and an MP4 with the corresponding boxes drawn on it. Support a new movie without editing code or retraining the model. Do not claim continuous identity across edits or show a confirmed box where the evidence is insufficient.

### Review of the supplied movie

The [assignment](./Home%20Assignment%203%20-%20Detection%20and%20Precision%20Tracking%20System.pdf) links to a [YouTube Short](https://youtube.com/shorts/wXDXFysTJIk). The [local MP4](./How%20to%20hide%20from%20a%20thermal%20drone%20%28Ukraine%29.mp4) was decoded end to end and sampled visually across its duration. These are input observations, not tracking results.

| Verified observation | Consequence for the plan |
|---|---|
| Portrait H.264, 720 x 1280, 30 fps, 1,200 decoded frames spanning 40.00 s. The header reports zero frames. | Count decoded frames, not the header value. Preserve the portrait image without cropping or stretching. These numbers are checks for this file, not defaults for other movies. |
| The first video timestamp is 1/30 s after audio starts. The AAC track lasts about 40.09 s. | Normalize JSON time to the first video frame. Preserve the original audio/video offset in the demo. Do not add video frames to match audio duration. |
| Mostly grayscale thermal imagery, with a false-color section at 31.90-34.33 s (zero-based frames 957-1029 inclusive). | Use the [grayscale review copy](./assignment.grayscale.mp4) for brightness-only playback. Keep the original for comparison. Removing color retains displayed brightness (luma), not raw thermal measurements. |
| Moving aerial viewpoint, abrupt framing changes, blur, and periods where the person is difficult to distinguish. | Review shot boundaries and visibility separately. A cut, out-of-view interval, or uncertain identity is not evidence of an occlusion or successful recovery. |

The person appears brighter than the surroundings in parts of the source. This is a visual observation, not a reliable identity cue or a temperature reading. The false-color section can map different colors to similar brightness levels. Do not assume that brightness ordering is consistent throughout the movie.

The grayscale copy has no annotations. All 1,200 frames were verified to have neutral chroma and the same presentation timestamps as the original. All 1,725 audio packets and their timestamps match. For the planned demo, keep the underlying image grayscale and reserve color for annotations.

Use this clip for offline detection, tracking and evaluation, as the assignment requests. Use synthetic sequences to check geometry and flow accuracy, where exact ground truth exists. At long range, a person may occupy too few pixels to show a recognizable silhouette. Compare appearance, motion and their combination before choosing an architecture. The proposed models and targets are not measured results.

## 1. How the finished software will run

Provide a Python command-line entry point, a sample JSON configuration per the [coding standards](./coding_standards.md), pinned dependencies, and instructions for obtaining the selected model weights. No GUI or internet connection should be required at inference time once the weights are installed.

```powershell
python -m tracking --config .\config.json
python -m tracking --config .\config.json --input ".\videos\another movie.mp4"
```

Proposed `config.json` for the appearance baseline on a controlled test movie (starting values, to be validated). The current review tool does not require model weights:

```json
{
  "input": "videos\\assignment.mp4",
  "output_dir": "results",
  "debug_frames_dir": "results\\debug",
  "model": {
    "weights": "models\\yolox_s.onnx",
    "device": "cpu",
    "input_size": 640,
    "high_score": 0.50,
    "low_score": 0.15
  },
  "target": {
    "mode": "auto_single",
    "seed_frame": null,
    "seed_box_xywh": null
  },
  "tracking": {
    "max_prediction_seconds": 0.4,
    "reacquire_seconds": 3.0
  }
}
```

- Resolve JSON paths relative to the config file and the optional `--input` override relative to the working directory. Derive both output names from the effective input stem: `results\assignment.json` and `results\assignment.annotated.mp4`. Refuse to overwrite existing results unless `--overwrite` is supplied.
- In `auto_single`, initialize from the first frame with exactly one high-confidence person. If multiple people are present at initial acquisition, stop with instructions to set `mode: seeded`, `seed_frame`, and `seed_box_xywh` in original pixels. Use the seed to select the intended person, not the largest or fastest mover. Reset any movie-specific seed before processing another clip.
- Validate paths, model availability, score ordering, seed bounds, and video decoding/encoding. Fail with an actionable message and nonzero exit code rather than publishing a broken output pair. Report a run with no acquired target explicitly.

## 2. Architecture and tracking policy

### Causal comparison

Finalize frame `t` using only the current and earlier frames. Never use later motion to fill earlier gaps or revise a published result. Causality does not guarantee real-time speed; measure latency separately.

| Experiment | Evidence available | Question |
|---|---|---|
| Appearance only | Pretrained YOLOX-S on individual frames | How often does a conventional detector recognize a small, low-detail subject? |
| Motion only | Pretrained RAFT on consecutive frames | How reliably does the estimated motion agree with known scene motion? Flow alone does not establish identity or produce a person box. |
| Combined | Appearance plus usable motion evidence | Does motion improve on the same appearance baseline enough to justify its latency and memory cost? |

### Optical flow and frame-pair quality

Start with pretrained **RAFT**. For frame `t`, evaluate the pair `(t-1, t)` within the same shot. Optical flow describes apparent horizontal and vertical pixel displacement over time, not stereo disparity. Under a distant view of approximately planar, static ground, camera motion may produce a smooth but nonuniform field. Treat this as a hypothesis: depth variation, vegetation, blur, compression and changes in displayed thermal intensity can all affect the estimate. Smoothness alone does not establish accuracy.

| Condition | Action |
|---|---|
| First frame or confirmed cut | Start a new shot with no prior flow or identity state. Do not estimate across the cut or count it as recovery. |
| Reliable pair within a shot | Record the flow estimate and its quality assessment for the current step. |
| Widespread unreliable estimates | Reject the flow measurement, not the frame. Record the reason, retain the timestamp and output record, and use only available appearance evidence in the combined experiment. Do not assume a cut or report a new observation from rejected flow. |

Use development sequences with known motion to define and freeze the pair-quality rule before evaluation. Include both complex but valid motion and smooth but wrong estimates. On stationary intervals, test whether earlier evidence remains useful without treating a lack of independent motion as proof of absence, continued presence or identity.

### Flow-seeded tracking on aerial thermal footage

This is the primary method for `assignment.grayscale.mp4` and similar movies. All seven steps are implemented and need no manual marking. `--track` runs everything; `--compare` runs steps 1-5 alone. It replaces the clock-specific motion box, which assumes a known 88-pixel dial.

**Design change after testing:** thresholding the residual RAFT flow does not find the person reliably. In most of 16 sampled labeled frames, half-resolution residual motion inside the box was no different from the background, at gaps of 1, 4 and 8 frames. Full resolution took over 4 s per pair and still missed him in one of three frames. RAFT does measure the camera motion well. The method therefore uses RAFT to align an older frame, then looks for a small region that is both newly bright and brighter than its surroundings.

**Assumptions, each to be checked on the clip:**

| Assumption | Use | When it fails |
|---|---|---|
| The camera is high and the ground is roughly planar, so camera-induced flow is smooth. | Fit one homography per frame pair and treat it as background motion. | Poor fit or too few inliers: reject the pair. |
| The person is small. The 487 boxes labeled so far are 22-100 px wide and 19-110 px high, averaging about 48 x 52 px. | Gate candidate size and suppress larger regions. | A zoom or lower altitude needs a different configured size range. |
| The person is brighter than the immediate surroundings. | Require positive local contrast, not a fixed global brightness. | Palette changes and hot background objects break this. Motion must support the seed. |
| The person moves differently from the ground in some frames. | Seed the track only from independent motion. | A person who never moves is not acquired automatically. Report `searching`. |

**Per-frame steps, using only past and current frames:**

| Step | Input -> output | Method |
|---|---|---|
| 1. Shot check | Frames `t-1`, `t` -> continue or cut | Align the two frames with sparse feature tracking. If they still differ by more than `cut_difference`, it is a cut and all state is cleared. A fast pan can be aligned, so it is not a cut. Palette changes are treated as cuts. |
| 2. Dense flow (deep learning) | Frame `t` and frame `t - frame_gap` -> flow | Run RAFT on the working image reduced by `flow_reduction`, from the current frame back to the older one, so that measurements align with frame `t`. |
| 3. Camera motion | Flow grid -> homography and inlier fraction | Fit with RANSAC. Reject the pair below `min_inlier_fraction`. Chain two alignments to reach about `2 * frame_gap` frames back. |
| 4. Change and contrast | Aligned older frame, current frame -> two maps | Change is brightness that was absent at that ground position before. Contrast is brightness above the surroundings for regions smaller than the size limit. |
| 5. Candidate | Two maps -> one box, score and distinctness | Take the strongest combined evidence. Center the box on the brightness-weighted middle of that region, because the center matters more than the dimensions. Distinctness is the score divided by the strongest score elsewhere. Captions are not masked. |
| 6. Seed | Movers in recent frames -> new target | Require `seed_hits` sightings in the last `seed_window` frames that follow one path over the ground, with a mean score of at least `seed_score`. Each must stand out (`min_distinctness`) or be very strong (`strong_score`), and must not touch the image border. Earlier frames are not filled in. |
| 7. Track | Last position and current frame -> observed, predicted or lost | Predict from frame-to-frame camera motion and his own velocity. Use the step 5 box directly when it lies within `search_px`. Otherwise score nearby positions by template, contrast and change. Switch to a mover farther away, or recover after a loss, only after `confirm_hits` consistent and distinct sightings. **When he stops, template and contrast carry the track alone.** |

**Concealment policy:**

| Condition | Output |
|---|---|
| Partly concealed, previously tracked in this shot | `observed`, with a box around the visible part only. Require a template match on that part near the predicted position. Do not update the template from it. |
| Partly concealed, never seen clearly in this shot | `searching`. There is no earlier evidence to extend. |
| Entirely concealed | `predicted` for at most `max_prediction_seconds`, then `lost` with no box. Never report a detection. |
| Visible again | Restore the ID only through the recovery rules below. Otherwise stay `lost` or start again from step 6. |

Steps 1-5 read the `aerial` block in [config.json](./config.json). Step 7 reads the `follow` block.

### Appearance baseline and temporal comparison

The following detection and association design is a comparison baseline, not a requirement that every experiment use a person detector.

| Block | Input -> output | Method, assumptions, and trade-offs |
|---|---|---|
| Decode and preprocess | Movie -> source frame, index, timestamp, model input, coordinate transform | Use PyAV for presentation timestamps and orientation; resize with preserved aspect ratio and pad per the model's preprocessing contract. Small people can lose detail. Retain the inverse transform. |
| Person detection (deep learning) | Model input -> person boxes and scores in source pixels | Run pretrained YOLOX-S via ONNX Runtime every frame. Decode the selected export, filter to people, suppress duplicates, undo padding/scaling, and clip boxes. Lower scores help during partial occlusion but admit clutter. |
| Target selection and association | Detections, seed or previous state, elapsed time -> selected observation or miss | Initialize as above. Predict center and size with a Kalman filter. Match by motion consistency and box overlap, first against strong detections, then weaker ones following [ByteTrack](https://arxiv.org/abs/2110.06864). Weak detections may maintain a track but never start or revive one. Fast camera motion can invalidate prediction. |
| Occlusion and recovery | Observation or miss, last reliable appearance -> one target state and box or null | Keep a small set of normalized color or intensity histograms from strong, unambiguous crops. Compare appearance, plausible displacement and scale when recovering. Similar clothing or a changed viewpoint can make recovery ambiguous. |
| Export | Source frame and one finalized record -> JSON and annotated MP4 | Draw with OpenCV from the **same record** written to JSON. Encode with PyAV at source dimensions and timing. Encoding costs time; never drop frames to inflate speed. |

Use a single logical target ID within a continuous shot. Before acquisition, emit `searching`. On a matched detection, emit `observed`. On a miss, emit `predicted` for at most `max_prediction_seconds` since the last observation, then `lost` with no box. Do not update the appearance reference from predictions or weak matches. Never extrapolate across a confirmed edit. If identity continuity cannot be verified, mark it `unverified` rather than silently assigning the previous ID.

Continue detecting while lost. Within `reacquire_seconds` of the last observation, require a unique strong candidate consistent with motion and appearance. After that, discard the stale motion estimate and require an unambiguous appearance match across consecutive frames before restoring the same ID. Stay lost if uncertain. A fully hidden person's true box is not observable; never present an extrapolation as a detection.

## 3. Output contract

One JSON object per movie, with exactly one record per decoded frame in presentation order. Example excerpt (illustrative values only):

```json
{
  "source": "assignment.mp4",
  "width": 1080,
  "height": 1920,
  "fps_nominal": 30,
  "bbox_format": "xywh_pixels",
  "frames": [
    {"frame": 0, "time_ms": 0, "target_id": 1, "state": "observed", "bbox": [420, 610, 68, 170], "score": 0.91},
    {"frame": 1, "time_ms": 33.333, "target_id": 1, "state": "predicted", "bbox": [423, 611, 68, 170], "score": null}
  ]
}
```

- `frame` is zero-based. `time_ms` is relative to the first displayed frame, not inferred from nominal FPS for variable-rate video.
- `bbox` is `[left, top, width, height]` in the displayed source image, origin top left, positive integer dimensions, clipped to frame bounds. `score` is the matched detector score only. Keep flow quality and pair rejection reasons in separate diagnostics, never in `score`.
- Render solid red for `observed`, dashed red for `predicted`, and a state label without a box for `searching` or `lost`. For both no-box states, set `bbox` and `score` to `null`. `target_id` is `null` while searching.
- `center` is the middle pixel of `bbox` and is drawn as a green dot in every predicted frame and in the movie.
- `target_id` increases whenever the tracker starts again after a cut or a long loss. It cannot confirm that this is the same person, so equal identity across numbers is not claimed.
- For `unverified`, set `target_id`, `bbox`, and `score` to `null` and display a text label without a box. Use a contrasting outline and text for all states so the meaning is not dependent on color.
- **Local MP4 acceptance check:** exactly 1,200 JSON records and 1,200 output video frames, indices 0-1199, relative times 0-39,966.667 ms, 720 x 1280 at 30 fps. Inspect frames 956/957 and 1029/1030 on both sides of the palette changes. Verify audio synchronization at the beginning and end.

## 4. Model selection and literature review

Use [RAFT, Teed and Deng](https://arxiv.org/abs/2003.12039) as the first dense flow estimator. Start with [Torchvision's pretrained RAFT-Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html). Document the exact checkpoint, library version, input transforms, hardware and peak memory. Cache weights before offline runs. Published RGB results do not establish performance on rendered thermal footage.

[DINOv2](https://arxiv.org/abs/2304.07193) and [DINOv3](https://arxiv.org/abs/2508.10104) provide visual features, not optical flow directly. Treat them as optional feature comparisons, not prerequisites for the RAFT experiment.

Compare these three appearance detectors in the submission. Document runtime, precision and input size. Report media throughput separately from identity or localization accuracy.

| Approach | Benefit | Limitation and decision |
|---|---|---|
| [Faster R-CNN, Ren et al.](https://arxiv.org/abs/1506.01497) | Region proposals followed by classification and box refinement provide a two-stage accuracy reference. | Additional per-region processing makes it a less attractive first choice under a tight frame budget. |
| [YOLOX, Ge et al.](https://arxiv.org/abs/2107.08430) | Anchor-free, one-stage detector with a decoupled head and compact variants. | Use YOLOX-S as the appearance baseline. Measure misses on small or partly visible subjects rather than assuming the pretrained model transfers. |
| [RT-DETR, Zhao et al.](https://arxiv.org/abs/2304.08069) | End-to-end transformer detector with global context and no separate non-maximum suppression stage. | An alternative if clutter dominates errors; compare latency and memory on the intended machine before switching. |

## 5. Implementation and verification milestones

### Debug export after every stage

After each milestone below, export a lossless PNG sequence for ImageJ instead of a separate debug movie. Keep the final annotated MP4 and JSON as the submission outputs.

- Set the export root with `debug_frames_dir` in the JSON configuration. Use separate folders per movie, stage and experiment, for example `results\debug\controlled\03_flow\`. Apply the same `--overwrite` rule as for the final outputs.
- Save one full-resolution RGB PNG per decoded frame, including frames without boxes. Use zero-padded, zero-based filenames in presentation order (`frame_000000.png` through `frame_001199.png` for the supplied movie).
- Draw the boxes available at that stage directly on the images. Label manual reference boxes and detector-only boxes distinctly. Once tracking is available, use the states and box styles from section 3, including labels without boxes when appropriate.
- For the flow experiment, export a separate ImageJ sequence showing direction and magnitude with a consistent color legend and scale. Align each pair with frame `t`. For missing, cut or rejected pairs, show the source frame with the reason instead of a fabricated zero field. Keep these diagnostics out of the red-box visualization.
- Verify that the sequence has no gaps and matches the decoded frame count. In ImageJ, choose **File > Import > Image Sequence...** and select the first PNG in the stage folder. ImageJ slice 1 corresponds to frame 0.

### Milestones

1. **Review and label.** Mark continuous shots and distinguish visible, partly visible, fully hidden, out of view, and indeterminate intervals. Only score localization where a reviewer can establish a reference box. Report excluded frame counts and reasons, and do not count cuts as recovery events. Keep evaluation labels separate from tracker outputs: a model miss on a clearly visible frame still counts as a failure. Reserve separate sequences for tuning and evaluation; do not tune on the second movie.
2. **Establish the appearance baseline.** Implement configuration, decoding, YOLOX-S detection and both writers. Check coordinate round trips on portrait and landscape clips. Save detector-only results.
3. **Evaluate RAFT flow quality.** Test controlled sequences with known displacement, camera motion, stationary periods, degraded frames and cuts. Report pair quality and inspect the ImageJ diagnostics before interpreting motion as useful evidence.
4. **Detect on the assignment clip.** Implement steps 1-5 of flow-seeded tracking and run YOLOX-S for the person class on the same frames. Export `02_appearance`, `03_flow`, `03_motion` and `04_hybrid` under `assignment.grayscale`. Start with a short labeled interval, inspect it in ImageJ, then run all 1,200 frames. Compare the methods against the manual boxes, broken down by moving, stationary and stop/start intervals.
5. **Track on the assignment clip.** Implement steps 6-7 and the concealment policy. Export `05_tracking` plus the final JSON and annotated MP4. This is the first stage that produces flow-based tracking for this movie. Test short misses, long occlusions, a crossing distractor, no person, seeded initialization, rejected pairs and cuts. Compare runs with and without flow under the same temporal policy. Verify that truncating a movie does not change earlier results.
6. **Verify both artifacts.** Reopen the MP4, parse the JSON, and compare frame counts, timestamps, dimensions and box bounds. Check that drawn edges match JSON coordinates within rendering tolerance on sampled frames, including state transitions. Run a second movie using only configuration or `--input`; confirm distinct output pairs.
7. **Benchmark and report.** Measure each block and the full run, including decoding and writing. Report accuracy, rejection rates, latency and peak memory. Retain the simpler baseline if the combined approach provides no reproducible benefit within the runtime budget.

### Labels and evaluation on the assignment clip

- **Current state:** 487 of 1,200 frames have a box and 713 are unreviewed. Every labeled frame is `visible` in shot 1. Before scoring, mark the cuts, and label partly and fully concealed intervals. Without them, occlusion and recovery results are not evaluated.
- Score only reviewed frames and report that count with every metric. Never count an unreviewed frame as a miss or a false detection.
- The tracker must not read the labels, including shot numbers. Use them for scoring only.
- Thresholds adjusted while looking at this clip make its results in-sample. State this in the report, and use a second aerial thermal movie for a held-out result.
- At about 50 px, a shift of a few pixels changes IoU noticeably. Report center error in pixels alongside IoU.

### Running milestone 1: interactive review

This stage uses manual labels, not automatic detection or inferred shot boundaries. With the project environment active (tested on Python 3.14 with Tk), run from the project root:

```powershell
python -m pip install -r .\requirements.txt
python -m tracking --config .\config.json --review
```

The reviewer indexes the source movie, then opens the first unreviewed frame. It creates the CSV if needed. No prior PNG export is required. The interactive reader requires strictly increasing presentation timestamps for exact seeking. For footage without usable timestamps, use the sequential ImageJ workflow below.

1. Use **Previous**, **Next**, the arrow keys with the image focused, or **Go to frame** (zero-based). **Next unreviewed** skips completed frames. The corresponding ImageJ slice is shown alongside the frame number.
2. Start with shot 1. At a cut, increase **Shot** by one on the first frame of the new shot. The reviewer suggests the most recent shot number for subsequent frames.
3. Drag a rectangle on the image to draw a red reference box. Drawing defaults to `visible`; choose `partly_visible` when appropriate. Drag again to replace it. **Clear box** removes the draft rectangle. If visible but not reliably localizable, enter an exclusion reason instead. For nonvisible states choose the visibility without drawing.
4. **Save & next** (`Ctrl+S`) writes the CSV and advances past the saved frame or range. **Save & previous** saves the same edits and moves to the frame before the saved range, staying at frame 0 if already there. For a box-free interval, enter the last zero-based frame in **Apply through frame** and confirm replacement of the entire range. Do not span a cut. A box is never copied to other frames. To undo an unsaved change use **Discard draft**.
5. Close the window to pause without exporting. On reopening, saved boxes remain editable over clean source frames. Close any spreadsheet editing the CSV before saving. **Finish & export PNGs** closes the reviewer and, after confirmation, regenerates the ImageJ sequence and JSON report from saved labels. Wait for the report path in the terminal.

Run the tests with `python -m unittest discover -s .\tests -v`.

### Alternative: manual review in ImageJ and a spreadsheet

1. The [review configuration](./config.json) selects the grayscale copy. Run `python -m tracking --config .\config.json` to create the initial export if missing. Import `assignment.grayscale\01_review\frame_000000.png` under the configured `debug_frames_dir` as an ImageJ image sequence. With an empty sheet there are no boxes. Use a virtual stack if memory is limited.
2. Open `labels\assignment.grayscale.review.csv` in a spreadsheet. Leave `frame`, `slice`, `split` and `source_sha256` unchanged. Keep one row per frame in order. `slice` is the one-based ImageJ position. Fill down shared values for intervals.
3. Start `shot` at 1 and increment it by one at each cut. Set `visibility` as below. For unfinished rows leave `unreviewed` and all editable fields other than visibility blank. Do not use `indeterminate` to mean not reviewed yet.

| Visibility | What to enter |
|---|---|
| `visible` or `partly_visible` | Enter `x,y,width,height` from a rectangular selection in **pixels**, with zero-based top-left coordinates and positive integer dimensions. If no reliable reference can be drawn, leave the four fields blank and enter a `reason` such as `blur`. Never exclude a frame because a model missed it. |
| `fully_hidden`, `out_of_view` or `indeterminate` | Leave the box and `reason` blank. Visibility itself explains the exclusion. |

4. Save as UTF-8 comma-separated CSV, close the ImageJ stack, then run `python -m tracking --config .\config.json --overwrite`. This refreshes the PNGs and report, never the manual CSV. Only frames with reference coordinates get a red `REF` box. If the report shows `localization_frames: 0`, there are no boxes to display. Reopen the sequence to inspect the edits.
5. Check `results\assignment.grayscale.review.json` for inclusive zero-based intervals, reference and exclusion counts, and `review_complete`. Only boxed frames enter the localization denominator. `reappearance_frames` lists returns after full hiding within one shot, **not** successful tracker recoveries. Finish the review before evaluating.

Use a separate config with `split` set to `tuning` only for a distinct development sequence. Keep evaluation footage and alternate encodings of it out of tuning. `--input` always selects evaluation. Use distinct movie stems or separate output and label directories. The importer checks the movie fingerprint, split and frame alignment before accepting labels.

### Running milestone 4: method comparison on the assignment clip

```powershell
python -m pip install -r .\requirements-benchmark.txt
python -m tracking --config .\config.json --compare
```

Add `--overwrite` to replace earlier results. The run writes `02_appearance`, `03_flow`, `03_motion` and `04_hybrid` under the movie's debug folder, plus `<movie>.methods.json` in `output_dir`. Predictions never use the labels; they are read afterwards for scoring. The flow view shows motion with the camera motion removed.

First full run, on 487 boxed frames in 1,200. Results are in-sample: the design was chosen using frames from this clip. "On target" means that the predicted center lies inside the manual box.

| Method and subset | Labeled | Predicted | On target | IoU >= 0.5 |
|---|---:|---:|---:|---:|
| YOLOX-S, all | 487 | 1 | 1 | 1 |
| Motion, all | 487 | 293 | 222 | 163 |
| Motion, person moving | 344 | 231 | 182 | 143 |
| Motion, person stationary | 84 | 16 | 7 | 3 |

- Hybrid equals motion on every labeled frame, because YOLOX-S adds almost nothing.
- The detected cuts were 647, 745, 957 and 1030. The last two are palette changes.
- Best intervals: 100-118 (19/19), 200-213 (14/14) and 759-826 (64/68). Worst: 545-606 (5/62), 627-646 (0/20) and 736-746 (0/11).
- Median processing time was 1.5 s per frame on CPU, excluding PNG export. This is not real time.
- Milestone 4 targets are not met. Stationary intervals need the template tracking in step 7, and wrong boxes need the multi-frame confirmation in step 6.

### Running milestone 5: automatic tracking

```powershell
python -m tracking --config .\config.json --track
python -m tracking --config .\config.json --track --input ".\another movie.mp4"
```

No labels are needed. The first run measures camera motion, which is slow; later runs reuse it while the movie and the `aerial` settings are unchanged. Add `--overwrite` to replace earlier results. Outputs are the ImageJ stack `05_tracking`, `<movie>.json` and `<movie>.annotated.mp4` with the original size, timing and audio. If a review sheet exists, it is used only for scoring.

**Other movies.** Frames are analyzed at a fixed short side (`working_short_side`) and results are converted back. Frame counts and per-frame distances adapt to the frame rate. The movie must still meet the assumptions above: high camera, small person, white-hot image, and some independent movement.

Results on the 487 labeled frames, in-sample. "On target" means that the predicted center lies inside the manual box.

| Subset | Labeled | Boxes | On target | Center within 10 px | Center within 20 px |
|---|---:|---:|---:|---:|---:|
| All | 487 | 325 | 325 | 256 | 317 |
| Moving | 344 | 253 | 253 | 197 | 245 |
| Stationary | 84 | 32 | 32 | 23 | 32 |

- Median center error is 4.9 px. No box on a labeled frame is off target.
- He is followed at 50-523, 576-604, 754-956, 992-1029, 1039-1057 and 1186-1192.
- Not found: 0-49 (hardly moves), 524-575 and 605-646 (faint under branches), 647-753 and 1058-1185.
- The earlier version, started from manual boxes, was on target in 60 of 84 stationary frames. The difference is mainly the first 50 frames, before any movement starts the tracker.
- **Format check:** a copy at 540 x 960 and 15 fps, mirrored and without labels, gave 167 of 246 on target and one box off target. It is the same footage, so this checks scaling, not performance on unseen movies. A second movie has not been tested.
- **Rejected alternative:** recovering near the last position without requiring distinct motion gave 369 of 487 on this clip, but followed the wrong object for 33 labeled frames on the changed copy.
- Processing takes about 1.8 s per frame on this CPU, so it is not real time.
- The milestone 4 numbers above predate the centered boxes. Motion alone is now on target in 291 of 487 frames.

### Running the controlled clock comparison: appearance, motion and hybrid

`--benchmark` runs the pretrained models on **generated clocks only**. It creates its own lossless movies and does not read the configured review movie or CSV. This tests geometry, inference, flow quality and synchronized export. It does not establish performance on people or thermal imagery.

With the project environment active, install the optional [benchmark requirements](./requirements-benchmark.txt). For a fresh environment, download the official [YOLOX-S ONNX release](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx) and [RAFT-Large C_T_SKHT_V2 weights](https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth) into `benchmark.models_dir` (default `.venv\models`). Keep their original filenames. Both files are checked against pinned SHA-256 digests before inference. The run itself is offline.

```powershell
python -m pip install -r .\requirements-benchmark.txt
python -m tracking --config .\config.json --benchmark
```

Add `--overwrite` to regenerate the comparison. Under `debug_frames_dir\synthetic_clock`, open either `landscape` or `portrait`. Import the first PNG in each of the following folders as a separate ImageJ stack. Compare matching slices; slice 1 is frame 0.

| Folder | Meaning |
|---|---|
| `02_appearance` | YOLOX-S prediction in red, labeled with its confidence. No reference box is used for detection. |
| `03_motion` | Red dial estimate derived from accepted RAFT flow. A reason replaces the box when no estimate is available. |
| `04_hybrid` | Red box averaging the two estimates' edges when both exist. The label names the source when only one estimate is available. |
| `03_reference` | Exact red `GT clock` rectangle from the scene generator. These are reference boxes, not RAFT predictions. |
| `03_flow` | Previous-to-current RAFT flow. Hue denotes direction (R/D/L/U); brightness saturates at `flow_scale_px`. First frames, cuts and rejected pairs show the source with an explanation. |

Start with ImageJ slice 7 (frame 6) to see all three estimates. The motion method assumes the fixture's known 88-pixel circular dial covers the image center and the top edge is wall. It estimates the center from two perpendicular flow profiles and accounts for the displacement into the current frame. It requires relative motion of at least `benchmark.min_clock_motion_px`. This is a fixture-specific estimate, not a box returned directly by RAFT. Neither it nor the hybrid method reads the reference coordinates.

Each orientation includes `clock.mp4`, the detector-only `clock.annotated.mp4` and `clock.json`, and `comparison.json` with `motion_xywh`, `hybrid_xywh`, `hybrid_source`, reference coordinates, detector IoU, pair quality, endpoint errors and timings. `run.json` records the CPU, versions, settings and checkpoint names. There are 24 frames at 12 fps per orientation, including rest, pan, independent movement, a cut at frame 12 and exposure degradation at frame 18.

- **Appearance:** resize to fit 640 x 640, pad on the bottom and right with 114, and pass BGR float32 pixels to ONNX Runtime. Keep the highest scoring clock above the configured threshold. This single-object benchmark does not assign a tracking ID.
- **Flow:** use Torchvision's weight transforms on native-resolution RGB frames. Count off-screen matches and intensity differences above `intensity_tolerance` at the estimated destination. Reject a pair if this fraction exceeds `max_bad_fraction`. This brightness check is a heuristic, not a calibrated confidence score. Use the known displacement only for scoring, excluding occluded and off-screen correspondences.
- **First measured run with the supplied settings:** 48/48 clock detections. Landscape/portrait mean IoU: 0.965/0.968. Each sequence had 20 accepted pairs and two rejections (frames 18 and 19); first frames and cuts were not scored. Pixel-weighted mean endpoint error was 0.046/0.046 px across all scored pairs and 0.036/0.036 px on accepted pairs. Peak Python working set was 564.9 MiB. Mean RAFT inference took 328/314 ms per pair on CPU, above the 83.3 ms frame budget. These are fixture checks, not held-out accuracy or real-time results.

### Proposed acceptance targets

These are engineering targets, not thresholds mandated by the PDF. IoU means intersection area divided by union area. Report visible and partially occluded results separately, and mark metrics with no applicable examples as not evaluated.

| Scope | Target on held-out footage |
|---|---|
| Decode / preprocess | No dropped or reordered frames; coordinate round-trip error at most 1 source pixel per edge. |
| Flow quality | Where ground truth exists, report mean endpoint error in source pixels on all valid within-shot pairs and on accepted pairs separately. Report accepted and rejected pair counts, with cuts and first frames counted separately. |
| Causality and continuity | No cross-cut flow or state reuse. Identical frame prefixes give the same decisions. Rejected pairs never remove frames from export or from otherwise eligible evaluation. |
| Detector | At IoU >= 0.5, target recall >= 90% on fully visible frames and >= 70% on partly visible frames. Count other people separately from background false detections. |
| Selection / association | Correct initial target within 0.5 s of first clear visibility in automatic mode; zero switches to another person, verified against labels rather than the numeric ID. |
| Recovery | Correct observed box at IoU >= 0.5 within 0.5 s of reappearance for >= 90% of labeled events. Report event counts and false reacquisitions. |
| Export | JSON count = decoded input count = decoded output count; all boxes valid; timestamps agree within one output time-base tick. |
| End to end | Correct target box at IoU >= 0.5 on >= 90% of evaluable frames, counting misses as failures. Report observed-only and observed-plus-predicted coverage. Sustained throughput >= source FPS; report p95 frame latency against the frame budget (33.3 ms at 30 FPS). |

## 6. Failure analysis and improvements

| Failure | Likely cause and impact | Improvement to test |
|---|---|---|
| Uncertain reference boxes | Small, blurred shapes may not support precise manual labels. | Compare independent reviews and report disagreement rather than inventing precise boxes. |
| Apparent recovery across an edit | Different shots may show different moments or subjects. | Audit shot boundaries and report unverified continuity separately from within-shot recovery. |
| Misleading demo | Grayscale conversion can reduce contrast in the original false-color interval; audio duration can inflate the expected frame count. | Compare the transition frames with the original and check timestamps against the video stream, not container duration. |
| Drift behind an obstacle | Motion extrapolation becomes unreliable; the box follows background. | Shorten prediction duration or stop when uncertainty grows; measure false boxes during full occlusion. |
| Wrong person after a crossing | Motion and color cues overlap, causing an identity switch. | Require a larger match margin; evaluate a learned appearance descriptor only if simpler cues fail. |
| Lost track during a camera pan | Background motion violates the motion model. | Estimate global motion from background features and compare recovery delay before and after compensation. |
| Seed on a warm background object | Brightness alone matches vehicles, animals or heated ground. | Require independent motion and brightness over several frames before seeding. |
| Seed on vegetation or a caption | Swaying branches and screen-fixed graphics do not follow the ground motion. | Check for consistent displacement over the seed window; mask fixed graphics. |
| Track lost when the person stops | The change map goes empty. | Rely on the template and local contrast; measure stationary intervals separately. |
| No change signal for a slow person | He moves less than his own size within the comparison window, so his new position overlaps the old one. | Compare with an older frame, at the cost of a less accurate alignment. |
| Processing below real time | Inference or encoding exceeds the frame budget. RAFT-Large already took over 300 ms per pair on CPU at 320 x 192, so real time is not expected on this machine. | Profile by block, then test RAFT-Small, flow on every few frames, or a GPU, and recheck recall. |

## 7. Submission checklist

- **Report, maximum six PDF pages** (or 15 slides): 1. problem and architecture; 2. detector literature and choice; 3. tracking and occlusion logic; 4. evaluation protocol and results; 5. failure examples and root causes; 6. improvements, limitations and run instructions.
- **Running code or GitHub link:** entry point, example JSON configuration, pinned dependencies, model source and setup instructions, focused tests, and commands for both movies.
- **Demonstration:** annotated MP4 and matching JSON for the assignment clip. Include examples of detection, temporary loss and recovery when present, and document the second-movie smoke test.
