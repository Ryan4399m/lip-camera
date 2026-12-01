This was genereated by Claude

# lipcam

Camera-side lip and jaw tracking that produces the same measurements as the Maya/Ziva face, so real speech and simulated transitions can be compared point for point.

```
phone/webcam video ──track──────▶ .landmarks.npz ──┐
screenshots ──image─────────────▶ .landmarks.npz ──┤
                                                   ├─process──▶ .lip.csv + .lip.meta.json ──pose──▶ .pose.json
pipeline output (dataV22.py) ──sim_convert──▶ .sim.csv ──┘       (same columns for both)
```

Both paths go through the same code: pick named skin points (`points.json`), remove head motion with a similarity fit on points that don't move in speech, subtract the neutral pose, convert to mm, and measure lip width, lip aperture, and jaw displacement in the frontal plane. Every length is also given divided by rest mouth width (`*_rw`), which is what you compare across faces of different size.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install mediapipe opencv-python numpy scipy matplotlib pytest
curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
python -m pytest -q test_geometry.py
```

Written against mediapipe 0.10.33, which only has the Tasks API (`mp.solutions` is gone). Use `opencv-python`, not the headless build, or the windows won't open. On macOS, give your terminal camera permission.

## First session, on your own face

1. `python lipcam.py live --ruler-mm 50` and sort out framing and lighting.
2. Press `i` to label mesh indices around the mouth (press again for the whole face, `space` to freeze). Check every index in `points.json` sits where its name says. Fix the file if not.
3. Press `n` with a relaxed face and lips lightly together. Watch the stabilisation residual while you talk: it should stay well under 0.5 mm. If it jumps when you smile, drop the outer canthi from the stable set.
4. Hold a ruler flat at lip level, press `c`, and click two marks 50 mm apart. The HUD then shows the ruler scale next to the iris estimate; they should agree within about 10%.
5. Press `r`, say "ooh", "pa", "ba" a few times, press `r` again. Then:

```bash
python lipcam.py track takes/take_XXXX.avi --overlay
python lipcam.py process takes/take_XXXX.landmarks.npz --neutral 0:30 --scale takes/live.calib.json
```

Watch the overlay video before trusting any numbers.

## Map a video already on your laptop

You do not need to copy a recording into `takes/`. Pass its full or relative
path directly to `track`; common video containers such as `.mov`, `.mp4`, and
`.avi` are read through OpenCV:

```bash
python lipcam.py track "/Users/me/Movies/face_take.mov" \
  --output takes/face_take --overlay
python lipcam.py calib "/Users/me/Movies/face_take.mov" --ruler-mm 50 --frame 30
python lipcam.py process takes/face_take.landmarks.npz \
  --neutral 0:30 --scale takes/face_take.calib.json
```

`--output` is optional. Without it, the generated files sit beside the source
recording. With it, the landmark file is written as
`<output>.landmarks.npz`, and `--overlay` writes `<output>.overlay.mp4`.
The original recording is never modified. Tracking stores landmarks and timing,
not video frames, so the source video can remain in its original location.
The loader tries the installed FFmpeg, macOS AVFoundation, and default OpenCV
backends, so the filename extension is not restricted by this application.
A format is usable only when one of those backends has a decoder for its
container and codec; an unsupported codec produces an explicit decode error.

## Still images (screenshots)

To turn video screenshots into target lip poses, give one rest image and one or
more target images:

```bash
python lipcam.py image rest.png m.png s.png --output takes/ms --labels rest,m,s --overlay
python lipcam.py process takes/ms.landmarks.npz
python lipcam.py pose takes/ms.lip.csv
```

- `image` runs the Face Landmarker in IMAGE mode (one face) on each file and writes
  `<output>.landmarks.npz` in the same format as `track`. Frame 0 is the rest image;
  `t_ms` is empty. Images are read through `np.fromfile`, so paths with spaces or
  non-ASCII characters work on Windows.
- The npz also stores each image's own `frame_width`/`frame_height`, the `labels`
  (default `rest`, `target1`, `target2`, ...) and `kind = "images"`. `process` converts
  each frame with its own size, so crops and screenshots of different sizes line up,
  and stabilisation removes the remaining scale and position differences.
  `stab_scale` therefore also reflects a change of screenshot resolution, not only of
  face size; keep screenshots at the same resolution where you can.
- If the rest image has no face, `image` stops. A target without a face is recorded
  with `found=False` and a warning. A warning is also printed when a target's aspect
  ratio differs from the rest image's by more than 2%.
- `--overlay` writes `<output>.<label>.overlay.png` with the named points labelled.
  Check these before trusting the numbers.
- For image input, `process` defaults to `--neutral 0:1` (the rest image), and carries
  `labels` and `input_kind` into `.lip.meta.json`.

## Target poses: `pose`

`pose` turns a `.lip.csv` (and the `.lip.meta.json` beside it) into `<name>.pose.json`,
the file the model-side script reads. It runs the same way on camera and simulation
output, so a generated target can be checked with the same ruler.

```bash
python lipcam.py pose takes/ms.lip.csv                                 # images: one target per non-rest image
python lipcam.py pose takes/take.lip.csv --target-frame 412 --window 2 # video: frame 412, averaged +/-2 frames
python lipcam.py pose takes/take.lip.csv --target-ms 3450
python lipcam.py pose takes/take.lip.csv --auto --search 300:600       # largest RMS frontal lip displacement
python lipcam.py pose dataV22.sim.lip.csv                              # simulation: last frame
```

- **Images:** one target per non-neutral frame, labelled from `image --labels`.
- **Video:** choose the frame with `--target-frame`, the nearest frame to `--target-ms`,
  or `--auto`: the tracked frame with the largest RMS frontal (x, y) displacement of the
  lip points, inside `--search a:b` and outside the neutral range. `--window K` averages
  ±K tracked frames (default 0).
- **Simulation:** the last frame, unless `--target-frame` is given.
- `--label` names a single target.

```json
{
  "schema": "lipcam-pose/1",
  "kind": "camera | simulation",
  "source": "<input path>",
  "neutral_range": [0, 1],
  "rest_width_mm": 0.0,
  "scale_source": "...",
  "point_names": ["corner_R", "..."],
  "targets": [
    {
      "label": "m",
      "frames": [1],
      "t_ms": null,
      "metrics_mm": {"width": 0, "aperture_in": 0, "aperture_out": 0, "jaw_dx": 0, "jaw_dy": 0, "jaw_dz": 0, "protrusion_z": 0},
      "metrics_rw": {"...same keys, divided by rest width...": 0},
      "jaw_rot_x_deg": null,
      "points_rw": {"corner_R": [0.0, 0.0, 0.0]},
      "quality": {"found": true, "stab_rms_mm": null, "stab_scale": null, "warnings": []}
    }
  ],
  "notes": "points_rw = displacement from neutral / rest mouth width, canonical axes (x viewer's right, y up, z toward camera); z from a single frontal camera is unreliable"
}
```

- `metrics_*` are the same quantities as the `.lip.csv` columns (absolute width and
  apertures, chin displacement), averaged over `frames`.
- `point_names` and `points_rw` cover every non-stable point that has data
  (the simulation has no `inner_corner_*`). Missing values are `null`.
- `quality.warnings` flags `stab_rms_mm > 0.5`, `stab_scale` outside 0.9–1.1, a
  negative aperture, and targets without a face.

## Capture protocol for real data

A webcam at 30 fps gives about 2 frames across a 65 ms transition, so measurements should come from high-frame-rate video tracked offline. `live` is for setup and demos.

- **Camera:** phone rear camera at 120 or 240 fps, exposure and focus locked, on a tripod about 1 m away, zoomed so the face fills the frame. Distance matters because the lips sit a few cm in front of the eyes, and the magnification difference between them is roughly that depth over the camera distance: a few percent at 1 m, 5–7% at 40 cm.
- **Light:** bright and flicker-free. Mains-powered LEDs and fluorescents flicker at 120 Hz in Canada, which shows up as frame-to-frame brightness pulsing at 240 fps and perturbs the tracker. Daylight or DC-powered LED panels avoid it.
- **Each take:** about 1 s of relaxed neutral first, with the ruler held at lip level for part of it. A clap gives an event you can see and hear to confirm audio sync. Record 5–10 tokens per sound.
- **Check the file:** `ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate,avg_frame_rate,nb_frames,duration take.mov`. If the two frame rates differ, it's variable frame rate; `track` uses the container timestamps, so that's handled, but confirm the duration matches real time.
- **Audio for Praat:** `ffmpeg -i take.mov -vn -ac 1 -ar 44100 take.wav`.
- **Scale:** `python lipcam.py calib take.mov --ruler-mm 50 --frame <a frame with the ruler>` writes `take.calib.json`, which `process` picks up automatically.
- **Data:** `.landmarks.npz` holds coordinates only, no images. Keep raw video under whatever protocol covers the recording.

## Simulation side

The face pipeline writes Python data files like `dataV22.py`: one list of vertex positions per mesh per frame (`x_middleres_<Mesh><frame>`) plus face lists. `sim_convert.py` reads them as data (it never executes them), picks the named points automatically, and writes a CSV that `process` treats exactly like camera data:

```bash
python sim_convert.py dataV22.py --plot
python lipcam.py process dataV22.sim.csv --neutral 0:1 --no-stabilise
```

**Choosing the neutral.** CSV frame 0 is the neutral: the frame used for point picking and
the reference for `jaw_rot_x_deg`. Each data file holds `x_middleres_<Mesh>0` (frame 14)
and `x_middleres_<Mesh>1` (frame 50). In every `dataV22_phoneme_*.py`, suffix 0 is the
model's rest pose. In `dataV22_AU0_neutral.py`, **suffix 1** is the rest pose, and its suffix 0
differs from it by up to 8.6 units, so it must not be used as frame 0. Choose the neutral
explicitly with `--neutral-file PATH` and `--neutral-frame K` (K is the suffix; default 1
if the file has it, otherwise 0). That frame becomes CSV frame 0, followed by the frames of
the listed files as before. The recommended commands:

```bash
python sim_convert.py --neutral-file dataV22_AU0_neutral.py dataV22_phoneme_EH.py --plot
python lipcam.py process dataV22_phoneme_EH.sim.csv --neutral 0:1 --no-stabilise
python lipcam.py pose dataV22_phoneme_EH.sim.lip.csv
```

Without `--neutral-file`, frame 0 of the first file is the neutral, as before. A warning is
printed when the first file's name contains `neutral` and its frame 0 lips differ from its
frame 1 lips by more than 1e-3. The chosen file and suffix are recorded as `neutral_source`
in `.sim.points.json`. (The rest poses of `dataV22_AU0_neutral.py` suffix 1 and
`dataV22_phoneme_EH.py` suffix 0 agree to within 5e-6 units, which is float32 rounding.)

- **Orientation** is detected from where the lips sit relative to the jaw. The dataV22 face looks down −Z with Y up, so its axes map as `-X,Y,-Z`, and the CSV is written already in the canonical frame.
- **Points** come from the lip mesh (`OrbicularisOris`) and the jaw bone (`Jaw`), not skin:
  - The mouth corners are the lateral ends of the opening, found as the extreme of the shortest surface path around each corner.
  - The inner lip points are the midline edges of the opening.
  - The outer lip points are the most forward midline points of each lip (labrale superius/inferius), not the vermilion border the camera tracks, so treat `aperture_out` as approximate.
  - The chin is the bony menton; the camera sees soft tissue about 1 cm lower, which moves slightly more because it is further from the jaw's rotation axis.
  - Check the picks in `dataV22.sim.png`. To override one, set `"sim": {"mesh": "OrbicularisOris", "vtx": 1234}` for that point in `points.json`.
- **Lip contours:** 24 extra points sample the four lip contours (see below). On the
  simulation, one vertex is picked per curve and sample on the neutral frame:
  - inner curves come from the corner paths (upper inner midline → corner → lower inner
    midline): before the corner is `upper_inner`, after it `lower_inner`; the path vertex
    with x nearest the sample is used;
  - outer points are the **anterior ridge**, not the vermilion border: in a column
    `|x − x_target| < 1.5·h` (h = median edge length), the most anterior vertex of the
    upper (or lower) lip in front of that sample's inner pick, matching `upper_outer`/`lower_outer`.
  `sim_convert` stops with an error unless all picks are distinct, x increases from R75 to
  L75 along every curve, and `upper_outer.y > upper_inner.y ≥ lower_inner.y > lower_outer.y`
  at every sample. They are written to the `.sim.csv` and `.sim.points.json` and drawn in
  orange in `--plot`.
- **Stabilisation:** the files contain no skull, and the jaw moves as a pure rotation about a fixed axis, so the skull is fixed in world space. Use `--no-stabilise`.
- **Jaw angle:** `jaw_rot_x_deg` in the `.sim.csv` is the jaw's rigid rotation from CSV frame 0, the neutral (positive = opening). It is exact for the simulation and, unlike chin displacement, doesn't depend on face size.
- **Multiple files:** several files become one sequence in the order given: `python sim_convert.py pose_000.py pose_001.py ...`.

## Jaw opening angle

The model's jaw is long relative to its mouth, so chin drop in rest-width units doesn't
carry over between faces; the angle does. `process` writes `jaw_rot_x_deg` (positive =
opening) for both kinds of input, and `pose` reports it per target.

- **Simulation:** the exact rigid-fit angle from the `.sim.csv`, passed through unchanged.
- **Camera:** `θ = degrees(asin(clip(−jaw_dy_mm / D_mm, −1, 1)))`, with
  `D_mm = jaw_lever_ratio × H_mm` and `H_mm` the vertical distance from `nasion` (168) to
  `chin` (152) at neutral. `D` stands for the horizontal condyle–menton distance, which the
  camera can't see. `--jaw-lever-ratio` (default 0.65) is an **approximate,
  anthropometric** adult value; it, `nasion_chin_mm` and `jaw_lever_mm` are written to
  `.lip.meta.json`. Treat camera angles as estimates, good for comparing poses of the same
  speaker rather than as absolute angles.

## Lip contour points

Six lip points under-determine a lip shape, so `points.json` also lists the four MediaPipe
lip rings (`contours`: `upper_outer`, `lower_outer`, `upper_inner`, `lower_inner`, each from
the subject's right corner to the left corner) and the sample positions
(`contour_samples`: 0.25, 0.5, 0.75). That gives 4 curves × 2 sides × 3 samples = 24
points with role `contour`, named `<curve>_<R|L><25|50|75>`, e.g. `upper_outer_R50`.

- **Sample position** is `u = (x − x_mid) / (rest_width / 2)` in canonical x, with `x_mid`
  and `rest_width` from `corner_R`/`corner_L` at neutral. The subject's right is −x, so
  `R50` is u = −0.5. Camera and simulation points are matched by this horizontal position.
- **Camera:** after the neutral template is built, each sample takes the two consecutive
  ring landmarks whose x brackets it and their linear weight. Every frame uses that same
  fixed combination, so the point follows the same piece of lip. A sample outside a ring's
  x range is clamped to the nearest landmark with a warning. The landmarks and weights
  used are written to `.lip.meta.json` (`contour_landmarks`).
- **Simulation:** see *Simulation side*.
- Contour points are never stable. `process` writes them as `d_<name>_<axis>_mm` columns
  and `pose` includes them in `points_rw` like any other non-stable point.

## Output columns

| Column | Meaning |
|---|---|
| `t_ms` | Frame time. Empty for the simulation until solver steps are mapped to real time. |
| `stab_rms_mm` | Residual of the stable points after the head fit. Your per-frame quality flag. |
| `stab_scale` | Fitted scale vs neutral; drift away from 1 means the speaker moved toward or away from the camera. |
| `width` | Lip corner to corner. |
| `aperture_in`, `aperture_out` | Signed vertical gap between inner (13/14) or outer (0/17) lip midpoints. Negative means the points crossed, which is usually tracker error. |
| `jaw_dx/dy/dz` | Chin displacement from neutral. |
| `protrusion_z` | Mean forward motion of the outer lip midpoints. See limitations. |
| `jaw_rot_x_deg` | Jaw opening angle in degrees (positive = opening). Exact for the simulation, estimated for the camera (see *Jaw opening angle*). |
| `d_<point>_<axis>_mm` | Per-point displacement from neutral. |

Every metric has a `_mm` and a `_rw` (divided by rest mouth width) version. Axes: x toward the viewer's right, y up, z toward the camera. R and L in point names mean the subject's right and left.

## Limitations to state in any report

- **Depth from one frontal camera is a network guess.** Don't report `protrusion_z` or `jaw_dz` from camera data until you have a calibrated profile view.
- **Tracker error is the noise floor.** Hand-annotate 50–100 frames, including fast transitions and closures, and don't claim simulation-vs-real differences smaller than the tracker's error in mm. The inner-lip points are the least reliable.
- **Iris scale is a cross-check,** good to roughly 5–10%: people's irises vary by about ±0.5 mm, and one pixel on a 60 px iris is almost 2%. Use the ruler for reported numbers.
- **The default 2-D head fit** removes drift, roll and distance changes but not nodding or turning. Those show up as a rising `stab_rms_mm`, so filter on it.
- **No smoothing is applied.** Smoothing changes peak velocity and time-to-peak, so do it in analysis and report the filter.
- **Webcam timestamps** are host arrival times, not exposure times. Phone video is better for timing.
- **Simulation scale is unconfirmed.** At 0.962 mm per unit, the dataV22 mouth is 66 mm wide and the jaw about 190 mm from condyle to chin, roughly 1.3–1.5× an adult. Compare the `_rw` columns until the unit is confirmed.
