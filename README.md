# Physio AI — Phase 1 Prototype: Squat Form Analysis

This is a standalone script that analyzes a video of someone squatting and
flags common form issues: insufficient depth, knee valgus ("knees caving
in"), and excessive forward lean. It's the "prove the core tech works"
step before you build any app around it.

## Setup (on your own machine)

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

**Important version note:** this pins `mediapipe==0.10.14`. Newer
mediapipe releases (0.10.30+) removed the simple `mp.solutions.pose` API
in favor of a newer "Tasks" API that requires separately downloading a
`.task` model file. The older version is much faster to get started with
for a prototype — you can migrate to the Tasks API later if you want the
latest model improvements.

## Get a test video

You need a video of a person doing squats, ideally:
- filmed from the **side** (front-on views make knee-angle math harder)
- **full body in frame** (head to feet)
- decent lighting, form-fitting clothing (baggy clothes hurt keypoint
  accuracy)

Easiest options:
- Film yourself on your phone doing a few squats (a few "good form" reps
  and a few deliberately "bad form" reps — knees caving in, not going
  low enough, leaning too far forward)
- Save it as `samples/squat_sample.mp4`

## Run it

```bash
python3 pose_analysis.py --input samples/squat_sample.mp4 --output_dir output --side right
```

Use `--side left` if your left side is more visible to the camera instead.

## What you get

- `output/annotated_output.mp4` — your video with the skeleton overlay and
  live angle readout, red text flags issues (valgus, forward lean) frame by
  frame
- `output/frame_angles.csv` — raw per-frame knee/back angles, useful if you
  want to plot them (e.g. in Excel or matplotlib) to see the squat pattern
  over time
- A printed summary: detection rate, minimum knee angle reached, whether
  full depth was hit

## What to check first

1. **Detection rate** — if this is low (<80%), pose estimation is
   struggling with your video (lighting, framing, clothing). Fix the
   filming setup before trying to tune anything else.
2. **Does the knee angle plot make sense?** — it should trace a smooth
   U-shape per rep (180° standing → drops to ~80-100° at the bottom →
   back to 180°). Jagged/noisy angles usually mean landmark detection is
   unstable on that frame.
3. **Do the flags match what you see?** — watch the annotated video and
   check if "KNEE VALGUS" appears exactly when the knees visibly cave in.
   The thresholds in the script (`valgus_threshold_px_ratio`,
   `depth_angle_threshold`, `back_lean_threshold`) are starting guesses —
   you'll want to tune them against real reps.

## Next steps once this works

- Tune thresholds against several real videos (ideally with physio input
  on what "good form" means for this exercise)
- Add rep counting (detect local minima in the knee angle signal)
- Try a second exercise to see how much of this generalizes
- Only after this is solid: wrap it in a web app (patient upload +
  physio review dashboard)
