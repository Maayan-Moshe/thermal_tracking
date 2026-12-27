# How the thermal tracker follows one person

The tracker answers two different questions. **To start a track**, it looks
for a bright spot that moves relative to the ground. **To keep a track**, it
also checks whether the person still looks like the image patch it saved.
That distinction explains why the tracker can follow someone who stops, but
cannot acquire someone who has been stationary from the start.

## End-to-end flow

`python -m tracking --track` runs two passes in presentation order. The
second pass reads the first pass's results, but each decision uses only the
current frame and earlier frames. Manual labels are for evaluation only.

```mermaid
flowchart TD
    A[Movie and settings] --> B{Matching analysis saved?}
    B -- No --> C[Pass 1: detect cuts and estimate camera motion]
    C --> D[Find the strongest newly bright region per frame]
    D --> E[Save per-frame analysis]
    B -- Yes --> F[Pass 2: read each frame and its analysis]
    E --> F
    F --> G{Active track within time limit?}
    G -- No --> H[Check recent sightings for a consistent path]
    G -- Yes --> I[Predict position and test motion or appearance]
    H --> J[Record state and draw any visible box]
    I --> J
    J --> K[Verify annotated movie and export results]
```

[The tracking runner](./tracking/data_io/track.py) reuses
`<movie>.methods.json` when the movie's SHA-256 digest and the frame-rate
adjusted `aerial` settings match. Changing only `follow` settings therefore
reruns the follower without repeating optical flow.

The examples below use [the configuration](./config.json) at its reference
rate of 30 FPS. [Scaling](./tracking/scaling.py) adjusts the frame gap,
confirmation windows and search distances for other rates. Distances are
in **working pixels**: the short side targets 720 pixels and both dimensions
are rounded to multiples of 16. For example, a 1440 x 1080 movie is analyzed
at 960 x 720, with optical flow estimated at 480 x 360.

## Pass 1: separate the person's motion from the camera's

### 1. Detect a change of scene

The tracker follows image features between adjacent frames using
Lucas-Kanade optical flow. It fits a homography (a mapping between views of
the ground), then compares the blurred images where they overlap. A pan can
shift almost every pixel but still leave a good match after alignment.

A new shot starts if less than 10% overlaps or the mean absolute brightness
difference in the overlap exceeds 15. The detector clears its history. When
the follower reaches that shot, it discards the old track and sightings.

### 2. Align an older view of the ground

The software uses two motion estimates in opposite directions:

| Estimate | Direction | Purpose |
| --- | --- | --- |
| Sparse Lucas-Kanade features | Previous frame to current frame | Check for cuts and carry stored positions into the current image. |
| Dense RAFT optical flow | Current frame back to an earlier frame | Find where to sample the earlier image for each current pixel. |

[The aerial detector](./tracking/data_io/aerial.py) looks back up to five
frames without crossing a cut. It samples the RAFT field on an 8-pixel grid
and uses RANSAC to fit one ground mapping. A sample is an inlier if it agrees
with the mapping within the 2-pixel tolerance.

The detector waits for a full five-frame gap and skips motion detection if
fewer than 60% of samples agree. If the earlier frame also has a reliable
mapping, it chains the two mappings to look back up to ten frames. This
gives a slow walker more time to move away from their previous position.

### 3. Select one candidate

[Motion analysis](./tracking/motion.py) measures two properties at each pixel:

- **Change:** how much brighter the pixel is than the brightest pixel in a
  7 x 7 neighborhood of the aligned past image. Negative differences and
  areas without reliable overlap are discarded.
- **Contrast:** how much the pixel stands out from its local background.
  A white top-hat filter subtracts a smoothed background estimate that
  removes small bright objects.

Pixels need change of at least 15 and contrast of at least 25. For those
pixels, `evidence = sqrt(change * contrast)`; elsewhere it is zero. A hot
roof can have high contrast but little change. Newly exposed ground can
change without forming a small bright spot. Neither signal alone suffices.

The highest evidence value is the **motion score**. Around that peak, the
detector keeps the connected bright region near changed pixels and centers
the box using contrast as the weight. The region's longer side must be
8-130 pixels before adding a 6-pixel margin on each side. If this region
fails, the detector does not try the runner-up.

**Distinctness** compares the peak with the strongest evidence outside its
neighborhood. It helps distinguish one isolated mover from widespread
changes caused by poor alignment.

The analysis also saves YOLOX person detections, a hybrid result that prefers
motion over YOLOX, and residual-flow images for comparison. **The follower
does not use YOLOX or the hybrid box.** Its appearance check uses a patch
learned from the tracked person.

## Pass 2: decide what to draw on each frame

### 4. Start a track

[The target finder](./tracking/acquisition.py) keeps eight frames of recent
sightings, shifting older positions with the camera. It ignores boxes touching
the image border and requires either distinctness of at least 1.8 or a
motion score of at least 100.

Starting at the current sighting, it walks backward through the window.
Each matching position must be within 20 pixels per elapsed frame of the
last match, so a short gap is allowed. At least five matching sightings
with a mean motion score of at least 35 start a track. The follower assigns
a new ID and stores the box, image patch and peak contrast. Velocity starts
at zero. Earlier frames remain `searching`; they are not filled in later.

### 5. Predict and check the evidence

[The follower](./tracking/follower.py) first moves the previous center with
the camera, then adds the person's estimated motion relative to the ground:

```text
predicted center = camera-adjusted previous center + target velocity
```

It checks the evidence in this order:

1. **Nearby mover.** Reject candidates outside the allowed travel distance
   or with peak contrast less than one third or more than three times the
   stored value. Unless the track is `lost`, accept a remaining candidate
   within 16 pixels of the prediction immediately.
2. **Repeated mover.** Otherwise, count consecutive clear sightings that
   stay close together after camera adjustment. Four confirm a candidate.
   A `lost` track requires this confirmation to recover; it does not try
   template matching.
3. **Local appearance.** For a track that is not lost, search around the
   prediction. The radius starts at 16 pixels and grows by 1.5 pixels per
   missed frame, up to 40. Each position receives a score:

   ```text
   match = proximity * (0.4 * template similarity
                      + 0.4 * local contrast
                      + 0.2 * new brightness)
   ```

   Proximity decreases with distance from the prediction. Template similarity
   is normalized correlation. Contrast and new brightness are averaged
   locally, divided by the stored peak contrast and capped at 1. A stationary
   person can still score well on the first two terms.
4. **Choose the observation.** A confirmed mover wins if the best local
   score is below 0.65. Otherwise, a local score of at least 0.50 with a
   usable box counts as an observation. If neither wins, record a miss.

Motion observations replace the box size and template. Strong local matches
(at least 0.65) blend 5% of the new appearance into the stored template and
contrast. Weaker accepted matches update position without changing appearance.
Consecutive observations blend 20% of the measured ground-relative movement
into velocity. Switching to a confirmed mover resets velocity.

### 6. Handle missed observations

Suppose frame 100 is the last observation at 30 FPS. With no cut, no new
evidence and a prediction that stays in view, the output is:

| Frames | State | What appears in the video |
| --- | --- | --- |
| 100 | `observed` | Solid red box and green center. |
| 101-112 | `predicted` | Dashed box and green center for up to 0.4 seconds. |
| 113-190 | `lost` | No box. Keep the ID and move the search position with the camera only. |
| 191 onward | `searching` | No box or ID until a new track qualifies. |

The three-second recovery window starts at the **last observation**, not
when the dashed box disappears. If too little of the predicted box remains
in view, the tracker enters `lost` early. Recovery within the window keeps
the ID. After expiry, the finder can start a new ID immediately if recent
sightings qualify. A new ID does not establish that this is the same person.

## Reading the results

The runner maps boxes back to source pixels, writes annotated PNGs and an
MP4, and checks the movie's dimensions, frame count and timestamps. The
final `<movie>.json` contains one record per frame, including time, shot,
target ID, state, center and `[x, y, width, height]` box.

The final `score` is a **local match score**, not the motion score from
`<movie>.methods.json`. An `observed` frame can have a null score when the
box came directly from motion. If manual labels exist, the runner also
[evaluates](./tracking/scoring.py) tracking against motion alone.

For commands and output locations, see the [README](./README.md).
