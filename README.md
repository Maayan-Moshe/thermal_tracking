# Person tracking in aerial thermal video

This program finds one small, warm person in grayscale thermal video filmed from high above, and follows them from frame to frame. It draws a red box around the person and a green dot at the box center. It needs no manual marking.

- [The exercise](#the-exercise)
- [How it works](#how-it-works)
- [Results and limitations](#results-and-limitations)
- [Installation](#installation)
- [Quick start](#quick-start)
- [All commands and options](#all-commands-and-options)
- [Output files](#output-files)
- [Viewing frames in ImageJ](#viewing-frames-in-imagej)
- [Labeling a movie](#labeling-a-movie)
- [Settings](#settings)
- [Troubleshooting](#troubleshooting)
- [Project structure and tests](#project-structure-and-tests)

## The exercise

The project answers a home assignment, *Detection and Precision Tracking System*. The input is a [short video](https://youtube.com/shorts/wXDXFysTJIk) of a person walking outdoors. The person may be partly or fully hidden, may change in appearance, and may be hard to tell apart from the background.

| Requested | Where it is covered |
|---|---|
| Detect and track the person, and keep their identity through occlusions | This program; see [the limitations](#results-and-limitations) for what is not achieved |
| System design with at least one deep learning block | [How it works](#how-it-works) and section 2 of the [plan](./tracking_plan.md) |
| Literature review and model choice | Section 4 of the plan |
| Measurable success criteria | "Proposed acceptance targets" in the plan |
| Failure analysis and improvements | Section 6 of the plan |
| Demonstration video | `<movie>.annotated.mp4`, created by `--track` |

The assignment also asks for a report of at most 6 pages or 15 slides. That document is not part of this project.

## How it works

An ordinary person detector does not work here, because the person is only a bright spot about 50 pixels wide. Movement is a better clue: the whole ground moves smoothly with the camera, while the person moves separately.

1. **Check for a cut.** Align each frame with the previous one. If they still look different, the scene has changed and tracking starts again.
2. **Measure camera motion (deep learning).** The pretrained network [RAFT](https://arxiv.org/abs/2003.12039) estimates how every pixel moved since an earlier frame. A single smooth ground motion is fitted to the result.
3. **Find what moved.** Shift an earlier frame to match the current one. Look for a small area that is newly bright and also brighter than its surroundings.
4. **Start tracking.** Require several recent sightings that form one path and stand out clearly from all other changes.
5. **Follow.** Predict the next position from the camera motion and the person's own speed. If the person stops, use their appearance and brightness instead of movement.
6. **Handle a loss.** Continue the prediction for up to 0.4 seconds, then stop drawing a box. Look nearby for up to 3 seconds, then search the whole image again.

Only the current and earlier frames are used, never later ones.

See the [algorithmic flow](./algorithmic_flow.md) for the two processing
passes, scoring rules, and a frame-by-frame example of losing a target.

### Tracking states

| State | Meaning | Drawn |
|---|---|---|
| `searching` | No person has been found yet | No box |
| `observed` | The person was found in this frame | Solid red box, green center |
| `predicted` | Briefly not visible; the position is an estimate | Dashed red box, green center |
| `lost` | Not found after the short prediction | No box |

### What the movie must look like

- Filmed from high above, so that the person is small.
- Grayscale thermal, with warm objects shown bright.
- The person moves at some point, separately from the ground.
- Mainly one moving person. With several, the one with the strongest evidence is followed.

Different picture sizes and frame rates are handled automatically.

## Results and limitations

Measured on `assignment.grayscale.mp4` (1,200 frames, 487 of them labeled by hand). "On target" means that the predicted center lies inside the manual box.

| Method | On target | Boxes off target |
|---|---:|---:|
| YOLOX-S person detector | 1 of 487 | 0 |
| Motion only, each frame separately | 291 of 487 | 76 |
| **Full tracking** | **325 of 487 (67%)** | **0** |

The typical (median) distance between the predicted and manual centers is 5 pixels.

- **Tuned on the same movie.** The method was designed using this clip, so expect different results elsewhere. No second movie has been tested. A smaller, mirrored copy at half the frame rate gave 167 of 246 on target, but it shows the same footage.
- **Not real time.** Processing takes about 1.8 seconds per frame on the laptop CPU used for testing.
- **Movement is needed to start.** A person who stays still from the beginning is not found.
- **Faint people are missed**, for example under tree branches.
- **Identity is not confirmed after a restart.** After a cut or a long loss, the person gets a new number.
- **On-screen text** can be mistaken for a person.

## Installation

The instructions are for Windows PowerShell. Python 3.13 or newer is required; the project was tested on 3.14. Run every command from the project folder.

**1. Create the environment and install the packages**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements-benchmark.txt
```

For manual labeling only, the smaller [requirements.txt](./requirements.txt) is enough.

**2. Download the model weights** (about 57 MB)

```powershell
New-Item -ItemType Directory -Force .\.venv\models
curl.exe -L "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx" -o .\.venv\models\yolox_s.onnx
curl.exe -L "https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth" -o .\.venv\models\raft_large_C_T_SKHT_V2-ff5fadd5.pth
```

Keep the file names. The program checks both files before using them. After this step it works without an internet connection.

**3. Add the movie.** Movies are not stored in the repository. Place yours in the project folder and set `input` in [config.json](./config.json), or use `--input`. The supplied labels fit only the exact original `assignment.grayscale.mp4`.

**4. Choose the output folders.** `output_dir` and `debug_frames_dir` in `config.json` point to `C:\thermal_tracking\results`. To save inside the project instead, use:

```json
"output_dir": "results",
"debug_frames_dir": "results\\debug",
```

Allow about 1 GB of disk space per frame folder for a movie like this one. `--track` creates five folders.

## Quick start

```powershell
.\.venv\Scripts\python.exe -m tracking --config .\config.json --track
```

Then open `<movie>.annotated.mp4` in the output folder. For the 40-second assignment movie, the first run takes roughly half an hour or more on a laptop CPU. Later runs take a few minutes, because the measured camera motion is reused.

## All commands and options

```text
python -m tracking --config CONFIG [--input MOVIE]
                   [--track | --compare | --review | --benchmark] [--overwrite]
```

### Modes

Choose at most one.

| Mode | What it does |
|---|---|
| `--track` | Finds and follows the person. Runs the `--compare` analysis first if it is missing or out of date. **This is the main mode.** |
| `--compare` | Runs three methods on each frame separately, without tracking: YOLOX-S, motion, and both combined. |
| `--review` | Opens a window for drawing boxes and labeling frames by hand. |
| `--benchmark` | Tests YOLOX-S and RAFT on generated clock animations with known answers. Does not use your movie. |
| *(none)* | Exports all frames with your manual boxes, and a summary of the labels. |

### Other options

| Option | Meaning |
|---|---|
| `--config FILE` | Settings file. Always required. |
| `--input MOVIE` | Use this movie instead of the one in the settings file. Not available with `--benchmark`. |
| `--overwrite` | Replace earlier results. Without it, the program stops if results exist. Manual labels are never replaced. |
| `-h`, `--help` | Show the available options. |

### Examples

```powershell
# Track the person in another movie
.\.venv\Scripts\python.exe -m tracking --config .\config.json --track --input ".\another movie.mp4"

# Track again after changing a setting
.\.venv\Scripts\python.exe -m tracking --config .\config.json --track --overwrite

# Compare the detection methods
.\.venv\Scripts\python.exe -m tracking --config .\config.json --compare

# Label frames by hand
.\.venv\Scripts\python.exe -m tracking --config .\config.json --review

# Export the frames with the manual boxes
.\.venv\Scripts\python.exe -m tracking --config .\config.json --overwrite

# Check the models on generated clocks
.\.venv\Scripts\python.exe -m tracking --config .\config.json --benchmark
```

Paths in `config.json` are relative to that file. The `--input` path is relative to the current folder.

## Output files

`<movie>` is the movie's file name without its extension.

| In `output_dir` | Created by | Contents |
|---|---|---|
| `<movie>.annotated.mp4` | `--track` | Movie with boxes and centers, original size, timing and audio |
| `<movie>.json` | `--track` | Position and state for every frame, and scores if labels exist |
| `<movie>.methods.json` | `--compare`, `--track` | Results of the separate methods and the measured camera motion |
| `<movie>.review.json` | no mode, `--review` | Summary of the manual labels |

| In `debug_frames_dir\<movie>` | Created by | Contents |
|---|---|---|
| `01_review` | no mode, `--review` | Manual boxes, marked `REF` |
| `02_appearance` | `--compare`, `--track` | YOLOX-S detections |
| `03_flow` | `--compare`, `--track` | Motion with camera motion removed. Color shows direction, brightness shows speed. |
| `03_motion` | `--compare`, `--track` | Motion detections |
| `04_hybrid` | `--compare`, `--track` | Motion detection, or YOLOX-S if there is none |
| `05_tracking` | `--track` | Final tracking result |

`--benchmark` writes to `debug_frames_dir\synthetic_clock`.

### One frame in `<movie>.json`

```json
{
  "frame": 100, "time_ms": 3333.333, "target_id": 1, "state": "observed",
  "center": [411, 740], "bbox": [393, 721, 38, 40],
  "score": null, "shot": 0, "tracking_ms": 129.7
}
```

| Field | Meaning |
|---|---|
| `frame`, `time_ms` | Frame number from 0, and time since the first frame |
| `target_id` | Number of the followed target. It increases each time tracking starts again. |
| `center` | Center `[x, y]` in pixels from the top left |
| `bbox` | Box `[left, top, width, height]` in pixels |
| `score` | Match quality when the position came from appearance. `null` when it came from movement or a prediction. |
| `shot` | Scene number from 0. It increases at each detected cut. |
| `tracking_ms` | Time for the tracking step only, without the camera motion analysis |

`center` and `bbox` are `null` when no box is drawn.

## Viewing frames in ImageJ

1. Choose **File > Import > Image Sequence...**
2. Select the first image in a folder, such as `05_tracking\frame_000000.png`.
3. Select **Use virtual stack** if memory is limited.

ImageJ counts from 1, so slice 1 is frame 0. All folders have the same frame numbers and can be compared side by side.

## Labeling a movie

Labels are optional. They are used only to measure accuracy, never for tracking.

1. Start `--review`. It opens at the first frame without a label.
2. Set **Shot** to 1, and increase it by one at each cut.
3. Drag on the image to draw a box, or choose another visibility.
4. Select **Save & next** (`Ctrl+S`) or **Save & previous**.
5. Close the window to continue later, or select **Finish & export PNGs**.

| Visibility | Use when |
|---|---|
| `visible` | The whole person can be seen |
| `partly_visible` | Part of the person is hidden; draw the visible part |
| `fully_hidden` | The person is in the picture area but covered |
| `out_of_view` | The person is outside the picture |
| `indeterminate` | You cannot tell |
| `unreviewed` | Not labeled yet |

For a visible person without a reliable box, enter a reason instead. To label many frames without a box at once, enter the last frame in **Apply through frame**. The arrow keys move between frames after you click the image.

Labels are saved in `labels\<movie>.review.csv`. Run `--track --overwrite` afterwards to update the scores.

## Settings

All settings are in [config.json](./config.json). Pixel values refer to an image whose short side is `working_short_side`, and frame counts refer to `reference_fps`. Both are converted for each movie. Changing an `aerial` setting repeats the slow analysis; changing a `follow` setting does not.

### General

| Setting | Meaning |
|---|---|
| `input` | Movie to process |
| `split` | `evaluation` or `tuning`: the purpose of this movie's labels. `--input` always uses `evaluation`. |
| `labels_dir` | Folder for manual labels |
| `output_dir` | Folder for movies and JSON files |
| `debug_frames_dir` | Folder for the exported frames |

### Settings to try first

| Problem | Setting | Change |
|---|---|---|
| The person is larger than about 130 pixels | `aerial.max_box_px` | Increase |
| A weakly visible person is not found | `follow.seed_score`, `aerial.min_change`, `aerial.min_contrast` | Decrease |
| Tracking starts on the wrong object | `follow.seed_score`, `follow.min_distinctness` | Increase |
| Cuts are missed | `aerial.cut_difference` | Decrease |
| Normal movement is treated as a cut | `aerial.cut_difference` | Increase |
| The person is given up too early | `follow.reacquire_seconds` | Increase |

### `aerial`: camera motion and movement

| Setting | Default | Meaning |
|---|---:|---|
| `threads` | 14 | CPU threads. Set it to suit your computer. |
| `working_short_side` | 720 | Short side of the analyzed image, in pixels |
| `reference_fps` | 30 | Frame rate that the frame counts refer to |
| `flow_reduction` | 2 | Shrink the image for RAFT by 1 or 2. 1 is much slower. |
| `person_score` | 0.25 | Lowest accepted YOLOX-S confidence |
| `frame_gap` | 5 | Frames between the two images given to RAFT |
| `min_inlier_fraction` | 0.6 | Share of the image that must fit one camera motion |
| `inlier_px` | 2 | Largest deviation from the camera motion that still fits |
| `min_change` | 15 | Smallest brightness increase that counts as movement (0-255) |
| `min_contrast` | 25 | Smallest brightness above the surroundings (0-255) |
| `min_box_px`, `max_box_px` | 8, 130 | Accepted person size |
| `box_margin_px` | 6 | Space added on each side of the box |
| `cut_difference` | 15 | Brightness difference after alignment that counts as a cut |
| `flow_scale_px` | 10 | Movement shown at full brightness in `03_flow` |
| `moving_px` | 3 | Movement that counts as "moving" in the scores |

### `follow`: starting and following

| Setting | Default | Meaning |
|---|---:|---|
| `seed_hits`, `seed_window` | 5, 8 | Start after this many sightings within this many frames |
| `seed_score` | 35 | Lowest average strength needed to start |
| `min_distinctness` | 1.8 | How many times stronger than any other change a mover must be |
| `strong_score` | 100 | Strength at which a mover is accepted even if others are similar |
| `template_weight`, `contrast_weight`, `change_weight` | 0.4, 0.4, 0.2 | Importance of appearance, brightness and movement |
| `min_match` | 0.5 | Lowest match quality that counts as observed |
| `strong_match` | 0.65 | Match quality needed to update the stored appearance |
| `search_px`, `max_search_px` | 16, 40 | Normal and largest search distance |
| `search_growth_px` | 1.5 | Extra search distance per missed frame |
| `template_update`, `velocity_update` | 0.05, 0.2 | How quickly appearance and speed adapt (0-1) |
| `max_prediction_seconds` | 0.4 | Longest prediction without seeing the person |
| `reacquire_seconds` | 3.0 | How long to look nearby before searching everywhere |
| `confirm_hits`, `confirm_px` | 4, 20 | Sightings needed to jump to a new position, and the largest step between them |
| `switch_px`, `max_speed_px` | 60, 3 | How far away the person may reappear, plus extra distance per missed frame |
| `contrast_ratio` | 3.0 | Largest accepted change in the person's brightness |

### `benchmark`: clock test and model location

| Setting | Default | Meaning |
|---|---:|---|
| `models_dir` | `.venv\models` | Folder with the model weights. **Also used by `--track` and `--compare`.** |
| `threads`, `fps` | 4, 12 | CPU threads and frame rate of the clock test |
| `clock_score` | 0.5 | Lowest accepted clock confidence |
| `min_clock_motion_px` | 2 | Movement needed for a motion box |
| `flow_scale_px` | 6 | Movement shown at full brightness |
| `intensity_tolerance`, `max_bad_fraction` | 30, 0.35 | Limits for rejecting an unreliable frame pair |

## Troubleshooting

| Message or problem | What to do |
|---|---|
| `... exists; use --overwrite` | Results already exist. Add `--overwrite` to replace them. |
| `No module named 'cv2'`, `'torch'` or `'onnxruntime'` | Install `requirements-benchmark.txt`, and start Python from `.venv`. |
| `Unexpected checkpoint checksum` | The download is incomplete. Delete that model file and download it again. |
| `review sheet belongs to another movie` | The labels were made for a different file with the same name. Move the CSV out of `labels`. |
| `Unexpected files in ...` or `Unexpected benchmark entry` | An output folder contains other files. Move them and try again. |
| Access denied while saving | Close ImageJ, the video player and the spreadsheet, then try again. |
| No box anywhere | Check that the movie [meets the requirements](#what-the-movie-must-look-like). `03_motion` shows what was detected before tracking. |

## Project structure and tests

| Path | Contents |
|---|---|
| [tracking](./tracking) | Detection, tracking and scoring |
| [tracking/data_io](./tracking/data_io) | Reading movies and labels, writing results |
| [tracking/visualization](./tracking/visualization) | Drawing and the labeling window |
| [tests](./tests) | Automated tests |
| [labels](./labels) | Manual labels |
| [tracking_plan.md](./tracking_plan.md) | Design, model review, measurements and failure analysis |
| [coding_standards.md](./coding_standards.md) | Coding rules for the project |

Run all tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s .\tests
```

The tests use small generated movies and need neither the model weights nor the assignment movie.
