#!/usr/bin/env python3
"""lipcam: camera-side lip and jaw tracking for comparison against the Maya/Ziva face.

    live     webcam preview with lip overlay; record raw video; capture neutral; ruler calibration
    track    MediaPipe Face Landmarker on a recorded video -> <name>.landmarks.npz (all 478 points)
    calib    click two ruler marks on a video frame -> <name>.calib.json (mm per pixel)
    process  .npz (camera) or .sim.csv (sim_convert.py) -> stabilised trajectories + metrics CSV

Measurements always come from recorded video tracked offline. `live` is for framing,
lighting, checking the point mapping, and quick demos.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import geometry as G

HERE = Path(__file__).resolve().parent
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
DEFAULT_MODEL = HERE / "face_landmarker.task"
DEFAULT_POINTS = HERE / "points.json"

COL_LIP, COL_STABLE = (60, 60, 255), (255, 200, 0)          # BGR
COL_TEXT, COL_WARN, COL_IDX = (255, 255, 255), (0, 210, 255), (210, 210, 210)
METRICS = ("width", "aperture_in", "aperture_out", "jaw_dx", "jaw_dy", "jaw_dz", "protrusion_z")


# ----------------------------------------------------------------------------- shared

def load_points(path):
    spec = json.loads(Path(path).read_text())["points"]
    names = list(spec)
    missing = [n for n in G.REQUIRED if n not in spec]
    if missing:
        sys.exit(f"{path}: missing required points {missing}")
    stable = [i for i, n in enumerate(names) if spec[n]["role"] == "stable"]
    if len(stable) < 4:
        sys.exit(f"{path}: need at least 4 points with role 'stable'")
    return names, spec, stable


def base_of(p: Path) -> Path:
    """take_03.mp4, take_03.landmarks.npz, take_03.calib.json -> .../take_03"""
    for suf in (".landmarks.npz", ".frames.csv", ".calib.json"):
        if p.name.endswith(suf):
            return p.with_name(p.name[: -len(suf)])
    return p.with_suffix("")


def sibling(base: Path, suffix: str) -> Path:
    return base.with_name(base.name + suffix)


def require_file(path: Path, label: str) -> Path:
    """Return an existing regular file or stop with an actionable error."""
    if not path.exists():
        sys.exit(f"{label} not found: {path}")
    if not path.is_file():
        sys.exit(f"{label} is not a file: {path}")
    return path


def open_video(path: Path):
    """Open a video by content using available OpenCV backends, not its suffix."""
    backends = []
    for name in ("CAP_FFMPEG", "CAP_AVFOUNDATION", "CAP_ANY"):
        backend = getattr(cv2, name, None)
        if backend is not None and backend not in backends:
            backends.append(backend)
    for backend in backends:
        cap = cv2.VideoCapture(str(path), backend)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        if ok and frame is not None and frame.size:
            cap.release()
            reopened = cv2.VideoCapture(str(path), backend)
            if reopened.isOpened():
                return reopened
            reopened.release()
        cap.release()
    sys.exit(f"could not decode any frames from video: {path}")


def load_frame_times(path: Path) -> np.ndarray | None:
    """Load live-capture timestamps, ignoring absent or invalid sidecars."""
    if not path.exists():
        return None
    try:
        values = np.loadtxt(path, delimiter=",", skiprows=1, usecols=1, ndmin=1)
    except (OSError, ValueError):
        print(f"warning: ignoring invalid frame timing sidecar: {path}")
        return None
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        print(f"warning: ignoring invalid frame timing sidecar: {path}")
        return None
    return values.astype(float)


def track_base(video: Path, output: str | None) -> Path:
    """Resolve the shared basename for landmark and optional overlay outputs."""
    return base_of(Path(output)) if output else base_of(video)


def parse_range(text, n):
    a, b = (int(x) if x else None for x in text.split(":"))
    a, b = a or 0, n if b is None else b
    if not 0 <= a < b <= n:
        sys.exit(f"range {text} is outside 0:{n}")
    return a, b


class Tracker:
    """MediaPipe Face Landmarker in VIDEO mode (uses temporal tracking between frames;
    timestamps must strictly increase, in integer milliseconds)."""

    def __init__(self, model_path):
        model_path = Path(model_path)
        if not model_path.exists():
            sys.exit(f"Model file not found: {model_path}\n"
                     f"Download it once with:\n  curl -L -o {model_path} {MODEL_URL}")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.version = getattr(mp, "__version__", "unknown")
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self.lm = vision.FaceLandmarker.create_from_options(opts)
        self.last_ts = -1

    def __call__(self, frame_bgr, t_ms):
        ts = max(int(round(t_ms)), self.last_ts + 1)
        self.last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.face_landmarks:
            return None
        return np.array([(p.x, p.y, p.z) for p in res.face_landmarks[0]], dtype=np.float64)


def to_px(p):
    return int(round(p[0])), int(round(-p[1]))       # canonical y is up; image y is down


def draw_points(img, C, names, spec, stable):
    for i, n in enumerate(names):
        cv2.circle(img, to_px(C[spec[n]["mediapipe"]]), 3,
                   COL_STABLE if i in stable else COL_LIP, -1, cv2.LINE_AA)


def draw_indices(img, C, names, spec, stable, whole_face):
    """Label mesh indices so points.json can be checked against the real face."""
    n_mesh = len(C)
    if whole_face:
        box_idx = range(n_mesh)
    else:
        box_idx = [spec[n]["mediapipe"] for i, n in enumerate(names) if i not in stable]
    xs, ys = C[list(box_idx), 0], -C[list(box_idx), 1]
    pad = 0.35 * (xs.max() - xs.min())
    x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
    for k in range(n_mesh):
        x, y = C[k, 0], -C[k, 1]
        if x0 <= x <= x1 and y0 <= y <= y1:
            cv2.circle(img, (int(x), int(y)), 1, COL_IDX, -1)
            cv2.putText(img, str(k), (int(x) + 2, int(y) - 2), cv2.FONT_HERSHEY_PLAIN,
                        0.7, COL_IDX, 1, cv2.LINE_AA)

def draw_brow_indices(img, C, names, spec):
    """Display Face Mesh indices in separate regions around each eyebrow."""

    n_mesh = min(len(C), 468)

    # Identify the currently configured eyebrow landmarks.
    brow_groups = {
        "brow_R": [
            spec[n]["mediapipe"]
            for n in names if n.startswith("brow_R_")
        ],
        "brow_L": [
            spec[n]["mediapipe"]
            for n in names if n.startswith("brow_L_")
        ],
    }

    regions = []

    for indices in brow_groups.values():
        if not indices:
            continue

        # Coordinates of the existing eyebrow points.
        points = C[indices]
        xs = points[:, 0]
        ys = -points[:, 1]

        # Expand the region to include nearby mesh landmarks.
        width = max(xs.max() - xs.min(), 1)
        height = max(ys.max() - ys.min(), 1)

        pad_x = width * 0.35
        pad_y = max(height * 2.0, width * 0.25)

        regions.append((
            xs.min() - pad_x,
            xs.max() + pad_x,
            ys.min() - pad_y,
            ys.max() + pad_y
        ))

    # Draw indices only inside the eyebrow regions.
    for k in range(n_mesh):
        x = C[k, 0]
        y = -C[k, 1]
        

        inside = any(
            x0 <= x <= x1 and y0 <= y <= y1
            for x0, x1, y0, y1 in regions
        )

        if inside and k < 400:
            px, py = int(x), int(y)

            cv2.circle(img, (px, py), 2, COL_IDX, -1, cv2.LINE_AA)

            cv2.putText(
                img,
                str(k),
                (px + 3, py - 3),
                cv2.FONT_HERSHEY_PLAIN,
                0.8,
                COL_IDX,
                1,
                cv2.LINE_AA
            )
            print(k)

def draw_hud(img, lines):
    y = 24
    for text, col in lines:
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (8, y - h - 6), (16 + w, y + 6), (0, 0, 0), -1)
        cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        y += h + 14


def click_ruler(frame, ruler_mm):
    """Click two ruler marks ruler_mm apart. Returns (mm_per_px, points) or None on Esc."""
    win = f"calibrate: click two marks {ruler_mm:g} mm apart (Esc cancels)"
    pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, cb)
    while len(pts) < 2:
        show = frame.copy()
        for p in pts:
            cv2.drawMarker(show, p, COL_WARN, cv2.MARKER_CROSS, 24, 1)
        cv2.imshow(win, show)
        if (cv2.waitKey(20) & 0xFF) == 27:
            cv2.destroyWindow(win)
            return None
    cv2.destroyWindow(win)
    d = float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]))
    return ruler_mm / d, pts


# ----------------------------------------------------------------------------- live

class Camera:
    """Reads frames on a background thread so recording is never throttled by
    tracking or drawing. Each recording gets a sidecar CSV of per-frame host
    arrival times, because webcams rarely deliver exactly their nominal rate."""

    def __init__(self, index, width, height, fps, fourcc):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            sys.exit(f"cannot open camera {index}")
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps_nominal = self.cap.get(cv2.CAP_PROP_FPS) or float(fps)
        self.fps_measured = 0.0
        self.n_written = 0
        self._lock = threading.Lock()
        self._latest, self._seq = None, 0
        self._writer = self._tsfile = self._ts = self._rec_t0 = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        last = None
        while self._running:
            ok, frame = self.cap.read()
            t = time.perf_counter()
            if not ok:
                time.sleep(0.01)
                continue
            if last is not None and t > last:
                inst = 1.0 / (t - last)
                self.fps_measured = inst if not self.fps_measured else 0.95 * self.fps_measured + 0.05 * inst
            last = t
            with self._lock:
                self._seq += 1
                self._latest = (frame, t, self._seq)
                if self._writer is not None:
                    self._writer.write(frame)
                    self._ts.writerow([self.n_written, f"{(t - self._rec_t0) * 1000.0:.3f}"])
                    self.n_written += 1

    def latest(self):
        with self._lock:
            return self._latest

    @property
    def recording(self):
        return self._writer is not None

    def rec_elapsed(self):
        return time.perf_counter() - self._rec_t0 if self._rec_t0 else 0.0

    def start_recording(self, path: Path):
        fps = self.fps_measured or self.fps_nominal
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (self.W, self.H))
        if not w.isOpened():
            print(f"could not open video writer for {path}")
            return False
        f = open(path.with_suffix(".frames.csv"), "w", newline="")
        ts = csv.writer(f)
        ts.writerow(["frame", "t_ms"])
        with self._lock:
            self._tsfile, self._ts, self._rec_t0, self.n_written = f, ts, time.perf_counter(), 0
            self._writer = w
        return True

    def stop_recording(self):
        with self._lock:
            w, f = self._writer, self._tsfile
            self._writer = self._tsfile = self._ts = None
        if w is not None:
            w.release()
        if f is not None:
            f.close()

    def close(self):
        self.stop_recording()
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


def cmd_live(a):
    names, spec, stable = load_points(a.points)
    mp_idx = np.array([spec[n]["mediapipe"] for n in names])
    tracker = Tracker(a.model)
    cam = Camera(a.camera, a.width, a.height, a.fps, a.fourcc)
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"camera {a.camera}: {cam.W}x{cam.H}, {cam.fps_nominal:.1f} fps nominal")

    win = "lipcam   r record | n neutral | c calibrate | i indices | space freeze | q quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    neutral, buf, iris_buf, collecting = None, [], [], 0
    mm_per_px, iris_mm_per_px = a.mm_per_px, None
    show_idx, frozen, last_seq, vis, raw = 0, False, -1, None, None
    t0 = time.perf_counter()

    while True:
        item = None if frozen else cam.latest()
        if item is not None and item[2] != last_seq:
            raw, t, last_seq = item
            L = tracker(raw, (t - t0) * 1000.0)
            vis = raw.copy()
            hud = []
            if cam.recording:
                hud.append((f"REC {cam.rec_elapsed():6.1f} s   {cam.n_written} frames", COL_WARN))
            hud.append((f"camera {cam.fps_measured:5.1f} fps measured", COL_TEXT))
            if L is None:
                hud.append(("no face found", COL_WARN))
            else:
                C = G.mp_to_canonical(L, cam.W, cam.H)
                P = C[mp_idx]
                if show_idx:
                    draw_indices(vis, C, names, spec, stable, whole_face=show_idx == 2)
                draw_points(vis, C, names, spec, stable)
                if collecting:
                    buf.append(P)
                    iris_buf.append(G.iris_diameter_px(C))
                    collecting -= 1
                    hud.append((f"capturing neutral, hold still ({collecting})", COL_WARN))
                    if collecting == 0:
                        B = np.stack(buf)
                        neutral = G.neutral_template(B, np.ones(len(B), bool), stable, 0, len(B), planar=True)
                        iris_values = np.asarray(iris_buf, dtype=float)
                        iris_values = iris_values[np.isfinite(iris_values)]
                        iris_mm_per_px = (G.IRIS_DIAMETER_MM / float(np.median(iris_values))
                                          if len(iris_values) else None)
                        if neutral[names.index("corner_R"), 0] > neutral[names.index("corner_L"), 0]:
                            print("warning: corner_R is right of corner_L in the image. "
                                  "Is the video mirrored, or are the labels swapped?")
                        buf, iris_buf = [], []
                if neutral is None and not collecting:
                    hud.append(("press n: relaxed face, lips lightly together", COL_TEXT))
                elif neutral is not None:
                    scale = mm_per_px or iris_mm_per_px
                    if scale is None:
                        hud.append(("iris unavailable; use ruler calibration", COL_WARN))
                    else:
                        Q, rms, _ = G.stabilise(P[None], [True], stable, neutral, planar=True)
                        m, rest = G.frontal_metrics(Q * scale, neutral * scale, names)
                        src = f"ruler {mm_per_px:.4f}" if mm_per_px else "iris"
                        iris_text = f"{iris_mm_per_px:.4f}" if iris_mm_per_px else "unavailable"
                        hud += [
                            (f"scale {src} mm/px   (iris estimate {iris_text})", COL_TEXT),
                            (f"stabilisation residual {rms[0] * scale:.2f} mm",
                             COL_TEXT if rms[0] * scale < 0.5 else COL_WARN),
                            (f"width {m['width'][0]:5.1f} mm ({m['width'][0] - rest:+.1f})   "
                             f"aperture in {m['aperture_in'][0]:5.1f}  out {m['aperture_out'][0]:5.1f} mm",
                             COL_TEXT),
                            (f"jaw dx {m['jaw_dx'][0]:+5.1f}  dy {m['jaw_dy'][0]:+5.1f} mm", COL_TEXT),
                        ]
            draw_hud(vis, hud)
        if vis is not None:
            cv2.imshow(win, vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("r"):
            if cam.recording:
                cam.stop_recording()
                print(f"stopped: {cam.n_written} frames")
            else:
                path = outdir / f"take_{datetime.now():%Y%m%d_%H%M%S}.avi"
                if cam.start_recording(path):
                    print(f"recording {path}")
        elif key == ord("n"):
            collecting, buf, iris_buf = a.neutral_frames, [], []
        elif key == ord("i"):
            show_idx = (show_idx + 1) % 3
        elif key == ord(" "):
            frozen = not frozen
        elif key == ord("c"):
            if a.ruler_mm is None:
                print("start live with --ruler-mm <length between the marks you will click>")
            elif raw is not None:
                res = click_ruler(raw, a.ruler_mm)
                if res:
                    mm_per_px = res[0]
                    rec = {"mm_per_px": mm_per_px, "ruler_mm": a.ruler_mm, "points_px": res[1],
                           "camera": a.camera, "resolution": [cam.W, cam.H], "time": datetime.now().isoformat()}
                    (outdir / "live.calib.json").write_text(json.dumps(rec, indent=2))
                    print(f"calibrated: {mm_per_px:.5f} mm/px (valid only at this camera distance and zoom)")
    cam.close()
    cv2.destroyAllWindows()


# ----------------------------------------------------------------------------- track

def cmd_track(a):
    video = require_file(Path(a.video), "video")
    base = track_base(video, a.output)
    base.parent.mkdir(parents=True, exist_ok=True)
    cap = open_video(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if W <= 0 or H <= 0:
        cap.release()
        sys.exit(f"video has no readable frames: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    side = video.with_suffix(".frames.csv")
    side_t = load_frame_times(side)
    time_source = "sidecar host arrival times" if side_t is not None else "container timestamps"
    print(f"{video.name}: {W}x{H}, {fps:.2f} fps nominal, ~{n_hint} frames, time from {time_source}")

    names, spec, stable = load_points(a.points)
    tracker = Tracker(a.model)
    writer = None
    if a.overlay:
        writer = cv2.VideoWriter(str(sibling(base, ".overlay.mp4")), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps or 30.0, (W, H))
        if not writer.isOpened():
            cap.release()
            sys.exit(f"could not create overlay video: {sibling(base, '.overlay.mp4')}")

    Ls, ts = [], []
    t_prev, i, t_start = None, 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if side_t is not None and i < len(side_t):
            t = float(side_t[i])
        else:
            t = cap.get(cv2.CAP_PROP_POS_MSEC)      # pts of the frame just read
            if t_prev is not None and not t > t_prev:
                t = t_prev + (1000.0 / fps if fps else 1.0)
        t_prev = t
        L = tracker(frame, t)
        Ls.append(L)
        ts.append(t)
        if writer is not None:
            if L is not None:
                C = G.mp_to_canonical(L, W, H)

                # Draw all face mesh landmark indices
                draw_indices(frame, C, names, spec, stable, whole_face=True)

                # Draw your selected named landmarks
                draw_points(frame, C, names, spec, stable)

            cv2.putText(
                frame,
                f"{i}  {t:.1f} ms",
                (12, H - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                COL_TEXT,
                1
            )
            writer.write(frame)
        i += 1
        if i % 250 == 0:
            print(f"  {i} frames, {i / (time.perf_counter() - t_start):.0f} frames/s")
    cap.release()
    if writer is not None:
        writer.release()

    shapes = {x.shape for x in Ls if x is not None}
    if not shapes:
        sys.exit("no face found in any frame")
    n_lm = shapes.pop()[0]
    found = np.array([x is not None for x in Ls])
    lm = np.stack([x if x is not None else np.full((n_lm, 3), np.nan) for x in Ls]).astype(np.float32)
    out = sibling(base, ".landmarks.npz")
    np.savez_compressed(out, landmarks=lm, found=found, t_ms=np.array(ts), width=W, height=H, fps=fps,
                        time_source=time_source, source=str(video), mediapipe_version=tracker.version)
    print(f"wrote {out}: {found.sum()}/{len(found)} frames with a face")
    if a.overlay:
        print(f"wrote {sibling(base, '.overlay.mp4')}")


# ----------------------------------------------------------------------------- calib

def cmd_calib(a):
    video = require_file(Path(a.video), "video")
    cap = open_video(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"cannot read frame {a.frame} of video: {video}")
    res = click_ruler(frame, a.ruler_mm)
    if res is None:
        sys.exit("cancelled")
    out = sibling(base_of(video), ".calib.json")
    out.write_text(json.dumps({"mm_per_px": res[0], "ruler_mm": a.ruler_mm, "points_px": res[1],
                               "frame": a.frame, "source": str(video)}, indent=2))
    print(f"{res[0]:.5f} mm/px -> {out}")


# ----------------------------------------------------------------------------- process

def parse_axes(text):
    """'X,Y,Z' or e.g. '-X,Y,-Z': which Maya world axis becomes canonical x, y, z."""
    try:
        M = G.axes_matrix(text)
    except ValueError as e:
        sys.exit(f"--maya-axes: {e}")
    if np.linalg.det(M) < 0:
        print("warning: --maya-axes is a reflection; left and right will be swapped")
    return M


def load_camera(a, inp, names, spec):
    d = np.load(inp)
    found = d["found"].astype(bool)
    C = G.mp_to_canonical(d["landmarks"], int(d["width"]), int(d["height"]))
    P = C[:, [spec[n]["mediapipe"] for n in names], :]
    a0, a1 = parse_range(a.neutral, len(P))
    meta = {"kind": "camera", "time_source": str(d["time_source"]),
            "mediapipe_version": str(d["mediapipe_version"]), "source_video": str(d["source"])}

    iris = []
    if C.shape[1] >= 478:
        for i in range(a0, a1):
            if found[i]:
                diameter = G.iris_diameter_px(C[i])
                if np.isfinite(diameter):
                    iris.append(diameter)
    iris_scale = G.IRIS_DIAMETER_MM / float(np.median(iris)) if iris else None
    calib = sibling(base_of(inp), ".calib.json")
    if a.scale == "auto":
        a.scale = str(calib) if calib.exists() else "iris"
    if a.scale == "iris":
        if iris_scale is None:
            sys.exit("no iris landmarks available; pass --scale <mm_per_px> or a calib json")
        mm, src = iris_scale, f"iris ({G.IRIS_DIAMETER_MM} mm assumed)"
    elif a.scale.endswith(".json"):
        mm, src = float(json.loads(Path(a.scale).read_text())["mm_per_px"]), f"ruler ({Path(a.scale).name})"
    else:
        mm, src = float(a.scale), "manual"
    meta.update(scale_source=src, iris_mm_per_px=iris_scale)
    if iris_scale and "ruler" in src and abs(mm / iris_scale - 1) > 0.15:
        print(f"warning: ruler ({mm:.4f}) and iris ({iris_scale:.4f}) scales differ by more than 15%")
    return P, found, d["t_ms"].astype(float), (a0, a1), mm, meta


def load_maya(a, inp, names, stable):
    with open(inp, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{inp} is empty")
    P = np.full((len(rows), len(names), 3), np.nan)
    for j, n in enumerate(names):
        if f"{n}_x" in rows[0]:
            P[:, j] = [[float(r[f"{n}_{c}"]) for c in "xyz"] for r in rows]
    P = P @ parse_axes(a.maya_axes).T
    need = set(G.REQUIRED) | (set() if a.no_stabilise else {names[i] for i in stable})
    missing = sorted(n for n in need if np.isnan(P[:, names.index(n)]).all())
    if missing:
        sys.exit(f"{inp} has no data for {missing}; check the sim_convert picks or set their 'sim' entry in points.json")
    cols = [names.index(n) for n in need]
    found = np.isfinite(P[:, cols]).all(axis=(1, 2))
    a0, a1 = parse_range(a.neutral, len(P))
    frames = np.array([float(r["frame"]) for r in rows])
    meta = {"kind": "simulation", "maya_axes": a.maya_axes, "maya_frames": [frames[0], frames[-1]],
            "scale_source": f"{a.maya_mm_per_unit} mm per Maya unit"}
    return P, found, np.full(len(P), np.nan), (a0, a1), a.maya_mm_per_unit, meta


def cmd_process(a):
    names, spec, stable = load_points(a.points)
    inp = Path(a.input)
    is_cam = inp.suffix == ".npz"
    if is_cam:
        P, found, t_ms, (a0, a1), mm, meta = load_camera(a, inp, names, spec)
    else:
        P, found, t_ms, (a0, a1), mm, meta = load_maya(a, inp, names, stable)
    planar = {"2d": True, "3d": False, "auto": is_cam}[a.fit]

    if a.no_stabilise:
        idx = [i for i in range(a0, a1) if found[i]]
        with warnings.catch_warnings():                         # unmapped points are all-NaN; that's fine
            warnings.simplefilter("ignore", RuntimeWarning)
            neutral = np.nanmean(P[idx], axis=0)
        Q, rms, sc = P.copy(), np.full(len(P), np.nan), np.ones(len(P))
    else:
        neutral = G.neutral_template(P, found, stable, a0, a1, planar)
        Q, rms, sc = G.stabilise(P, found, stable, neutral, planar)
    Q, neutral, rms = Q * mm, neutral * mm, rms * mm
    m, rest = G.frontal_metrics(Q, neutral, names)

    if neutral[names.index("corner_R"), 0] > neutral[names.index("corner_L"), 0]:
        print("warning: corner_R is right of corner_L at neutral. Mirrored video, swapped labels, or wrong --maya-axes?")

    moving = [j for j in range(len(names)) if j not in stable]
    header = ["frame", "t_ms", "found", "stab_rms_mm", "stab_scale"]
    header += [f"{k}_mm" for k in METRICS] + [f"{k}_rw" for k in METRICS]
    header += [f"d_{names[j]}_{c}_mm" for j in moving for c in "xyz"]
    out = sibling(base_of(inp), ".lip.csv")

    def fmt(v):
        return "" if not np.isfinite(v) else f"{v:.4f}"

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(len(Q)):
            row = [i, fmt(t_ms[i]), int(found[i]), fmt(rms[i]), fmt(sc[i])]
            row += [fmt(m[k][i]) for k in METRICS] + [fmt(m[k][i] / rest) for k in METRICS]
            row += [fmt(v) for j in moving for v in Q[i, j] - neutral[j]]
            w.writerow(row)

    meta.update(input=str(inp), points_file=str(a.points), neutral_range=[a0, a1],
                fit="none" if a.no_stabilise else ("2d" if planar else "3d"),
                stable_points=[names[i] for i in stable], mm_per_unit=mm, rest_width_mm=rest,
                frames=int(len(Q)), frames_found=int(found.sum()),
                stab_rms_mm_median=None if a.no_stabilise else float(np.nanmedian(rms)),
                stab_rms_mm_p95=None if a.no_stabilise else float(np.nanpercentile(rms, 95)),
                note="*_mm in millimetres; *_rw divided by rest mouth width; z is pseudo-depth for a single frontal camera")
    sibling(base_of(inp), ".lip.meta.json").write_text(json.dumps(meta, indent=2))

    print(f"wrote {out}")
    print(f"  frames {found.sum()}/{len(found)} tracked, neutral {a0}:{a1}, scale {meta['scale_source']}")
    print(f"  rest mouth width {rest:.2f} mm")
    if not a.no_stabilise:
        print(f"  stabilisation residual median {meta['stab_rms_mm_median']:.3f} mm, "
              f"95th pct {meta['stab_rms_mm_p95']:.3f} mm")
        if meta["stab_rms_mm_p95"] > 0.5:
            print("  warning: residual above 0.5 mm in >5% of frames; check head motion and the stable set")


# ----------------------------------------------------------------------------- CLI

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--points", default=str(DEFAULT_POINTS))
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("live", help="webcam preview, recording, neutral capture, calibration")
    s.add_argument("--camera", type=int, default=0)
    s.add_argument("--width", type=int, default=1280)
    s.add_argument("--height", type=int, default=720)
    s.add_argument("--fps", type=float, default=60)
    s.add_argument("--fourcc", default="MJPG", help="camera stream format; '' to leave default")
    s.add_argument("--ruler-mm", type=float, help="distance between the two ruler marks you will click")
    s.add_argument("--mm-per-px", type=float, help="known scale, skips calibration")
    s.add_argument("--neutral-frames", type=int, default=30)
    s.add_argument("--outdir", default="takes")
    s.set_defaults(fn=cmd_live)

    s = sub.add_parser("track", help="track a recorded video -> .landmarks.npz")
    s.add_argument("video", help="path to a local video file (.mov, .mp4, .avi, ...)")
    s.add_argument("--output", help="output basename or .landmarks.npz path")
    s.add_argument("--overlay", action="store_true",
                   help="also write <output>.overlay.mp4 with mapped points for checking")
    s.set_defaults(fn=cmd_track)

    s = sub.add_parser("calib", help="ruler calibration on one video frame -> .calib.json")
    s.add_argument("video")
    s.add_argument("--ruler-mm", type=float, required=True)
    s.add_argument("--frame", type=int, default=0)
    s.set_defaults(fn=cmd_calib)

    s = sub.add_parser("process", help=".landmarks.npz or Maya .csv -> .lip.csv + .lip.meta.json")
    s.add_argument("input")
    s.add_argument("--neutral", default="0:10", help="frame index range a:b averaged as the neutral pose")
    s.add_argument("--scale", default="auto", help="auto | iris | <mm_per_px> | path/to.calib.json (camera only)")
    s.add_argument("--fit", choices=["auto", "2d", "3d"], default="auto",
                   help="head-stabilisation fit; auto = 2d for camera, 3d for simulation")
    s.add_argument("--no-stabilise", action="store_true", help="skip stabilisation (e.g. skull fixed in the sim)")
    s.add_argument("--maya-axes", default="X,Y,Z", help="Maya axes -> canonical (x right, y up, z toward camera)")
    s.add_argument("--maya-mm-per-unit", type=float, default=0.962)
    s.set_defaults(fn=cmd_process)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
