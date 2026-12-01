"""Run with:  python -m pytest -q test_geometry.py   (or just python test_geometry.py)

Synthetic data only: a face with known geometry, moved by known head motion, with
known lip/jaw displacements. The pipeline has to give those displacements back.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import geometry as G
import lipcam

HERE = Path(__file__).resolve().parent
DOC = json.loads((HERE / "points.json").read_text())
SPEC = DOC["points"]
CONTOUR_NAMES = [n for n, _, _ in G.contour_names(DOC["contours"], DOC["contour_samples"])]
NAMES = list(SPEC)
STABLE = [i for i, n in enumerate(NAMES) if SPEC[n]["role"] == "stable"]
RNG = np.random.default_rng(0)


def test_track_output_base_defaults_to_video_stem(tmp_path):
    video = tmp_path / "recording.mov"
    assert lipcam.track_base(video, None) == tmp_path / "recording"


def test_track_output_base_accepts_landmark_output_path(tmp_path):
    video = tmp_path / "recording.mov"
    output = tmp_path / "mapped" / "face.landmarks.npz"
    assert lipcam.track_base(video, str(output)) == tmp_path / "mapped" / "face"


def test_require_file_rejects_missing_video(tmp_path):
    missing = tmp_path / "missing.mp4"
    try:
        lipcam.require_file(missing, "video")
    except SystemExit as exc:
        assert str(exc) == f"video not found: {missing}"
    else:
        raise AssertionError("missing video should be rejected")


def test_track_help_mentions_local_video_output():
    result = subprocess.run(
        [sys.executable, str(HERE / "lipcam.py"), "track", "--help"],
        check=True, capture_output=True, text=True,
    )
    assert "path to a local video file" in result.stdout
    assert "--output" in result.stdout


def test_open_video_decodes_common_container(tmp_path):
    source = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (32, 24))
    assert writer.isOpened()
    writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    writer.release()
    cap = lipcam.open_video(source)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape[:2] == (24, 32)


def test_load_frame_times_ignores_invalid_sidecar(tmp_path, capsys):
    sidecar = tmp_path / "take.frames.csv"
    sidecar.write_text("frame,t_ms\n0,not-a-time\n")
    assert lipcam.load_frame_times(sidecar) is None
    assert "ignoring invalid frame timing sidecar" in capsys.readouterr().out


# A rough face in mm, canonical frame (x right, y up, z toward camera), origin at nasion.
FACE_MM = {
    "nasion": (0, 0, 0), "bridge_1": (0, -8, 3), "bridge_2": (0, -16, 7), "bridge_3": (0, -24, 11),
    "canthus_in_R": (-16, -2, -8), "canthus_in_L": (16, -2, -8),
    "canthus_out_R": (-44, -1, -18), "canthus_out_L": (44, -1, -18),
    "corner_R": (-25, -72, 2), "corner_L": (25, -72, 2),
    "upper_outer": (0, -64, 12), "lower_outer": (0, -80, 10),
    "upper_inner": (0, -70, 9), "lower_inner": (0, -73, 8),
    "inner_corner_R": (-21, -71, 3), "inner_corner_L": (21, -71, 3),
    "chin": (0, -118, 4),
}


def rot(roll, yaw=0.0):
    c, s = np.cos(roll), np.sin(roll)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    c, s = np.cos(yaw), np.sin(yaw)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return Rz @ Ry


def test_umeyama_recovers_known_transform():
    A = RNG.normal(size=(12, 3))
    R = rot(0.3, -0.2)
    B = 1.7 * A @ R.T + np.array([3.0, -1.0, 2.0])
    s, Rf, t = G.umeyama(A, B)
    assert np.isclose(s, 1.7) and np.allclose(Rf, R) and np.allclose(t, [3, -1, 2])
    assert np.isclose(np.linalg.det(Rf), 1.0)


def test_umeyama_never_reflects():
    for _ in range(50):
        A, B = RNG.normal(size=(6, 3)), RNG.normal(size=(6, 3))
        assert np.linalg.det(G.umeyama(A, B)[1]) > 0


def test_axes_matrix_rejects_invalid_axis_name():
    with pytest.raises(ValueError, match="invalid entry"):
        G.axes_matrix("X,Q,Z")


def test_umeyama_rejects_nan_and_degenerate_points():
    with pytest.raises(ValueError, match="finite"):
        G.umeyama(np.array([[0.0, 0.0], [1.0, np.nan]]), np.ones((2, 2)))
    with pytest.raises(ValueError, match="identical"):
        G.umeyama(np.zeros((3, 2)), np.ones((3, 2)))


def test_iris_diameter_returns_nan_for_missing_iris_points():
    C = np.zeros((478, 3))
    C[469, 0] = np.nan
    assert np.isnan(G.iris_diameter_px(C))


def test_iris_diameter_is_order_independent():
    C = np.zeros((478, 3))
    for ring, cx in zip(G.IRIS_RINGS, (-100.0, 100.0)):
        ang = RNG.permutation([0, 90, 180, 270]) + 7.0       # shuffled, slightly rotated
        for k, deg in zip(ring, ang):
            C[k, :2] = cx + 30 * np.cos(np.radians(deg)), 30 * np.sin(np.radians(deg))
    assert abs(G.iris_diameter_px(C) - 60.0) < 1e-9


def synthetic_sequence(T=60):
    """Returns neutral (n,3) mm, frames (T,n,3) mm in the head frame, and the true motions."""
    N = np.array([FACE_MM[n] for n in NAMES], float)
    X = np.repeat(N[None], T, axis=0)
    ix = NAMES.index
    k = np.clip((np.arange(T) - 15) / 10.0, 0, 1)            # ramp 15 -> 25, then hold
    X[:, ix("corner_R"), 0] -= 2 * k                          # width +4 mm
    X[:, ix("corner_L"), 0] += 2 * k
    X[:, ix("lower_inner"), 1] -= 5 * k                       # inner aperture +5 mm
    X[:, ix("lower_outer"), 1] -= 5 * k
    X[:, ix("chin"), 1] -= 6 * k                              # jaw drops 6 mm
    X[:, ix("upper_outer"), 2] += 3 * k                       # protrusion
    X[:, ix("lower_outer"), 2] += 3 * k
    return N, X, k


def head_motion(X, planar):
    """Apply per-frame head motion: drift, roll, and a +/-4% distance change."""
    T = len(X)
    out = np.empty_like(X)
    for i in range(T):
        th = 0.06 * np.sin(i / 9.0)
        s = 1.0 + 0.04 * np.sin(i / 13.0)
        R = rot(th) if planar else rot(th, 0.05 * np.sin(i / 7.0))
        out[i] = s * X[i] @ R.T + np.array([2 * np.sin(i / 5.0), np.cos(i / 6.0), 0.5])
    return out


def test_stabilise_recovers_lip_motion_under_head_motion():
    for planar in (True, False):
        N, X, k = synthetic_sequence()
        P = head_motion(X, planar)
        found = np.ones(len(P), bool)
        neutral = G.neutral_template(P, found, STABLE, 0, 10, planar)
        Q, rms, _ = G.stabilise(P, found, STABLE, neutral, planar)
        m, rest = G.frontal_metrics(Q, neutral, NAMES)
        # neutral is expressed in frame 0's pose, so compare relative quantities
        s0 = np.linalg.norm(neutral[STABLE][0] - neutral[STABLE][4]) / np.linalg.norm(N[STABLE][0] - N[STABLE][4])
        assert np.nanmax(rms) < 1e-9
        assert np.allclose((m["width"] - rest) / s0, 4 * k, atol=1e-6)
        assert np.allclose(m["jaw_dy"] / s0, -6 * k, atol=1e-6)


def with_rings(N, X, k):
    """Add the contour ring landmarks to a synthetic sequence: each ring runs from its corner
    to its midline point (x linear, y and z quadratic in ring position), and the interior of
    both lower rings moves down with the lower lip (-5 k mm). Returns (mediapipe ids, (T, m, 3))."""
    pos = {SPEC[n]["mediapipe"]: j for j, n in enumerate(NAMES)}
    ids, tracks = [SPEC[n]["mediapipe"] for n in NAMES], [X]
    for curve, ring in DOC["contours"].items():
        mid = len(ring) // 2
        for i, r in enumerate(ring):
            if r in ids:
                continue
            t = (i - mid) / mid
            c, e = N[pos[ring[mid]]], N[pos[ring[0 if t < 0 else -1]]]
            p0 = c + (e - c) * np.array([abs(t), t * t, t * t])
            tr = np.repeat(p0[None, None], len(X), axis=0)
            if curve.startswith("lower"):
                tr[:, 0, 1] -= 5 * k
            ids.append(r)
            tracks.append(tr)
    return ids, np.concatenate(tracks, axis=1)


def fake_npz(path, mm_per_px=0.2, W=1920, H=1080):
    """Write a .landmarks.npz as `track` would, from the synthetic sequence."""
    N, X, k = synthetic_sequence()
    ids, X = with_rings(N, X, k)
    P = head_motion(X, planar=True)
    T = len(P)
    L = RNG.uniform(0.3, 0.7, size=(T, 478, 3))
    px = P / mm_per_px + np.array([W / 2, -H / 3, 0])         # to canonical px, face placed in image
    for j, mi in enumerate(ids):
        L[:, mi, 0] = px[:, j, 0] / W
        L[:, mi, 1] = -px[:, j, 1] / H
        L[:, mi, 2] = -px[:, j, 2] / W
    r = G.IRIS_DIAMETER_MM / 2 / mm_per_px
    for ring, j in zip(G.IRIS_RINGS, (NAMES.index("canthus_in_R"), NAMES.index("canthus_in_L"))):
        for q, deg in zip(ring, (0, 90, 180, 270)):
            L[:, q, 0] = (px[:, j, 0] + r * np.cos(np.radians(deg))) / W
            L[:, q, 1] = -(px[:, j, 1] + r * np.sin(np.radians(deg))) / H
    found = np.ones(T, bool)
    found[40] = False
    L[40] = np.nan
    np.savez_compressed(path, landmarks=L.astype(np.float32), found=found, t_ms=np.arange(T) * 1000 / 240,
                        width=W, height=H, fps=240.0, time_source="synthetic", source="synthetic",
                        mediapipe_version="none")
    return k


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    col = lambda c: np.array([float(r[c]) if r[c] else np.nan for r in rows])
    return col


def test_process_camera_end_to_end(tmp_path=None):
    tmp = Path(tmp_path or HERE / "_tmp")
    tmp.mkdir(exist_ok=True)
    k = fake_npz(tmp / "take_syn.landmarks.npz")
    subprocess.run([sys.executable, str(HERE / "lipcam.py"), "process",
                    str(tmp / "take_syn.landmarks.npz"), "--neutral", "0:10"], check=True)
    col = read_csv(tmp / "take_syn.lip.csv")
    meta = json.loads((tmp / "take_syn.lip.meta.json").read_text())
    ok = np.isfinite(col("width_mm"))
    assert not ok[40] and ok.sum() == len(ok) - 1
    # float32 storage + head scale drift limit this to ~0.05 mm
    assert abs(meta["rest_width_mm"] - 50.0) < 0.1
    assert np.allclose(col("width_mm")[ok] - 50.0, 4 * k[ok], atol=0.1)
    assert np.allclose(col("jaw_dy_mm")[ok], -6 * k[ok], atol=0.1)
    assert np.allclose(col("aperture_in_mm")[ok], 3 + 5 * k[ok], atol=0.1)
    assert np.allclose(col("width_rw")[ok], (50 + 4 * k[ok]) / 50, atol=0.003)
    assert meta["stab_rms_mm_p95"] < 0.05


def test_process_maya_end_to_end(tmp_path=None):
    tmp = Path(tmp_path or HERE / "_tmp")
    tmp.mkdir(exist_ok=True)
    N, X, k = synthetic_sequence()
    units = X / 0.962                                          # Maya units
    with open(tmp / "sim_syn.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame"] + [f"{n}_{c}" for n in NAMES for c in "xyz"])
        for i, fr in enumerate(units):
            w.writerow([i + 1] + list(fr.ravel()))
    subprocess.run([sys.executable, str(HERE / "lipcam.py"), "process", str(tmp / "sim_syn.csv"),
                    "--neutral", "0:1"], check=True)
    col = read_csv(tmp / "sim_syn.lip.csv")
    assert np.allclose(col("width_mm") - 50.0, 4 * k, atol=1e-3)
    assert np.allclose(col("protrusion_z_mm"), 3 * k, atol=1e-3)
    assert np.allclose(col("jaw_dy_mm"), -6 * k, atol=1e-3)


def lip_ring(A=30.0, B=14.0, r=5.0, nu=96, nv=24):
    """Elliptical torus in canonical axes: opening from x = -(A-r) to A-r and y = -(B-r) to B-r.
    B*B/A must exceed r or the tube self-intersects at the corners."""
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    v = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    U, W = np.meshgrid(u, v, indexing="ij")
    core = np.stack([A * np.cos(U), B * np.sin(U), 0 * U], -1)
    n = np.stack([B * np.cos(U), A * np.sin(U), 0 * U], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    P = core + r * (np.cos(W)[..., None] * n + np.sin(W)[..., None] * np.array([0, 0, 1.0]))
    idx = lambda i, j: (i % nu) * nv + (j % nv)
    faces = []
    for i in range(nu):
        for j in range(nv):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            faces += [[a, b, c], [a, c, d]]
    return P.reshape(-1, 3), faces


def jaw_mesh():
    V = np.array([[0, -45, -50], [0, -15, -50], [10, -30, -50], [-10, -30, -50], [0, -30, -40], [0, -30, -60]], float)
    F = [[0, 2, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 4, 2], [1, 3, 4], [1, 5, 3], [1, 2, 5]]
    return V, F


def test_sim_convert_on_pipeline_format(tmp_path=None):
    tmp = Path(tmp_path or HERE / "_tmp")
    tmp.mkdir(exist_ok=True)
    L0, LF = lip_ring()
    J0, JF = jaw_mesh()
    th = np.radians(5.0)                                        # open the jaw 5 degrees about +x
    Rx = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    piv = np.array([0, -20.0, -70.0])
    J1 = (J0 - piv) @ Rx.T + piv
    L1 = L0.copy()
    L1[L1[:, 1] < 0, 1] -= 1.0                                  # lower lip down 1
    to_maya = lambda P: P * np.array([-1, 1, -1])               # face looks down -Z, like dataV22
    lines = ["'''\nsynthetic\n'''", "#start"]
    for f, (L, J) in enumerate(((L0, J0), (L1, J1))):
        lines += [f"x_middleres_OrbicularisOris{f} = {json.dumps(to_maya(L).tolist())}",
                  f"x_middleres_OrbicularisOris_face_{f} = {json.dumps(LF)}",
                  f"x_middleres_Jaw{f} = {json.dumps(to_maya(J).tolist())}",
                  f"x_middleres_Jaw_face_{f} = {json.dumps(JF)}"]
    lines += ["# dummy data, no use", "x_joint_cancatenate0 = [[1.0, 2.0, 3.0]]"]
    src = tmp / "synthetic_pose.py"
    src.write_text("\n".join(lines) + "\n")
    subprocess.run([sys.executable, str(HERE / "sim_convert.py"), str(src)], check=True)
    rec = json.loads((tmp / "synthetic_pose.sim.points.json").read_text())
    assert rec["axes"] == "-X,Y,-Z"
    P = {k: np.array(v) for k, v in rec["position_frame0"].items()}
    assert np.allclose(P["corner_L"][:2], [25, 0], atol=1.0) and np.allclose(P["corner_R"][:2], [-25, 0], atol=1.0)
    assert np.allclose(P["upper_inner"], [0, 9, 0], atol=0.2) and np.allclose(P["lower_inner"], [0, -9, 0], atol=0.2)
    assert np.allclose(P["upper_outer"], [0, 14, 5], atol=0.2) and np.allclose(P["lower_outer"], [0, -14, 5], atol=0.2)
    assert np.allclose(P["chin"], [0, -45, -50])
    col = read_csv(tmp / "synthetic_pose.sim.csv")
    assert np.allclose(col("jaw_rot_x_deg"), [0, 5.0], atol=1e-6)
    subprocess.run([sys.executable, str(HERE / "lipcam.py"), "process", str(tmp / "synthetic_pose.sim.csv"),
                    "--neutral", "0:1", "--no-stabilise", "--maya-mm-per-unit", "1"], check=True)
    out = read_csv(tmp / "synthetic_pose.sim.lip.csv")
    assert np.allclose(out("aperture_in_mm"), [18, 19], atol=1e-6)
    assert list(rec["contours"]) == CONTOUR_NAMES
    for n in CONTOUR_NAMES:                     # sampled where u says (mesh spacing ~2), on the right lip
        u = rec["contours"][n]["u"]
        assert abs(P[n][0] - 25 * u) < 3.0 and np.sign(P[n][1]) == (1 if n.startswith("upper") else -1)
    assert np.allclose(out("d_lower_inner_L50_y_mm"), [0, -1], atol=1e-6)
    subprocess.run([sys.executable, str(HERE / "lipcam.py"), "pose", str(tmp / "synthetic_pose.sim.lip.csv")],
                   check=True)
    pose = json.loads((tmp / "synthetic_pose.sim.pose.json").read_text())
    assert set(CONTOUR_NAMES) <= set(pose["targets"][0]["points_rw"])
    assert np.allclose(out("jaw_rot_x_deg"), [0, 5.0], atol=1e-5)          # exact sim angle passed through
    assert abs(pose["targets"][0]["jaw_rot_x_deg"] - 5.0) < 1e-5


# ----------------------------------------------------------------------------- stills and pose

def test_mp_to_canonical_per_frame_sizes():
    L = RNG.uniform(0, 1, size=(3, 5, 3))
    W, H = np.array([1920, 1080, 640]), np.array([1080, 1080, 480])
    C = G.mp_to_canonical(L, W, H)
    for i in range(3):
        assert np.allclose(C[i], G.mp_to_canonical(L[i], int(W[i]), int(H[i])))
    assert np.allclose(G.mp_to_canonical(L, 100, 50), G.mp_to_canonical(L, np.full(3, 100), np.full(3, 50)))


def test_target_frame_selection():
    found = np.ones(10, bool)
    score = np.array([9.0, 0, 1, 5, 2, 5, 3, np.nan, 8, 0])
    assert G.auto_target_frame(score, found, (0, 10), (0, 1)) == 8      # frame 0 is neutral, 7 is NaN
    assert G.auto_target_frame(score, found, (1, 8), (0, 1)) == 3       # tie 3/5 -> earliest
    found[8] = False
    assert G.auto_target_frame(score, found, (0, 10), (0, 1)) == 3
    with pytest.raises(ValueError):
        G.auto_target_frame(score, found, (0, 1), (0, 1))
    t = np.array([0.0, 4.2, 8.3, np.nan, 16.7])
    assert G.nearest_frame(t, 9.0) == 2 and G.nearest_frame(t, 100) == 4
    assert G.window_frames(1, 2, 5) == [0, 1, 2, 3]
    assert G.window_frames(4, 1, 5, found=[1, 1, 1, 0, 1]) == [4]
    D = np.zeros((2, 2, 3))
    D[1] = [[3, 4, 100], [0, 0, 100]]                                   # z must be ignored
    assert np.allclose(G.frontal_rms(D), [0, np.sqrt(12.5)])


def test_average_frames_ignores_nan():
    X = np.array([[1.0, np.nan], [3.0, np.nan], [5.0, 2.0]])
    assert np.allclose(G.average_frames(X, [0, 1]), [2.0, np.nan], equal_nan=True)
    assert np.allclose(G.average_frames(X, [0, 1, 2]), [3.0, 2.0])
    assert np.isnan(G.average_frames(X, [])).all()


def fake_images_npz(path, mm_per_px=0.2):
    """Rest screenshot 1920x1080; target screenshot is a 1080x1080 crop (x from 420) of a
    frame where the lips moved (synthetic frame 30: width +4, aperture +5, jaw -6 mm)."""
    N, X, k = synthetic_sequence()
    ids, X = with_rings(N, X, k)
    P = [X[0], X[30]]
    sizes = [(1920, 1080, 0), (1080, 1080, 420)]
    L = RNG.uniform(0.3, 0.7, size=(2, 478, 3))
    for f, (W, H, x0) in enumerate(sizes):
        px = P[f] / mm_per_px + np.array([1920 / 2 - x0, -1080 / 3, 0])
        for j, mi in enumerate(ids):
            L[f, mi] = px[j, 0] / W, -px[j, 1] / H, -px[j, 2] / W
        r = G.IRIS_DIAMETER_MM / 2 / mm_per_px
        for ring, j in zip(G.IRIS_RINGS, (NAMES.index("canthus_in_R"), NAMES.index("canthus_in_L"))):
            for q, deg in zip(ring, (0, 90, 180, 270)):
                L[f, q, 0] = (px[j, 0] + r * np.cos(np.radians(deg))) / W
                L[f, q, 1] = -(px[j, 1] + r * np.sin(np.radians(deg))) / H
    np.savez_compressed(path, landmarks=L.astype(np.float32), found=np.ones(2, bool), t_ms=np.full(2, np.nan),
                        width=1920, height=1080, fps=np.nan, time_source="none (still images)", source="syn",
                        mediapipe_version="none", frame_width=np.array([1920, 1080]),
                        frame_height=np.array([1080, 1080]), labels=np.array(["rest", "m"]), kind="images")


def run(*args):
    return subprocess.run([sys.executable, str(HERE / "lipcam.py"), *map(str, args)],
                          check=True, capture_output=True, text=True).stdout


def test_images_process_and_pose(tmp_path):
    fake_images_npz(tmp_path / "stills.landmarks.npz")
    run("process", tmp_path / "stills.landmarks.npz")                  # neutral defaults to 0:1 for images
    meta = json.loads((tmp_path / "stills.lip.meta.json").read_text())
    assert meta["input_kind"] == "images" and meta["labels"] == ["rest", "m"]
    assert meta["neutral_range"] == [0, 1]
    col = read_csv(tmp_path / "stills.lip.csv")
    assert abs(col("width_mm")[1] - 54.0) < 0.05                        # crop removed by per-frame size
    assert abs(col("stab_scale")[1] - 1.0) < 1e-3
    out = run("pose", tmp_path / "stills.lip.csv")
    assert "m: frames [1]" in out
    pose = json.loads((tmp_path / "stills.pose.json").read_text())
    assert pose["schema"] == "lipcam-pose/1" and pose["kind"] == "camera"
    assert [t["label"] for t in pose["targets"]] == ["m"]
    t = pose["targets"][0]
    assert t["frames"] == [1] and t["t_ms"] is None and t["quality"]["found"]
    assert abs(t["metrics_rw"]["jaw_dy"] - (-6 / 50)) < 2e-3
    assert abs(t["points_rw"]["corner_L"][0] - 2 / 50) < 2e-3
    assert set(t["points_rw"]) == {n for n in NAMES if SPEC[n]["role"] != "stable"} | set(CONTOUR_NAMES)
    assert len(CONTOUR_NAMES) == 24 and pose["point_names"][-24:] == CONTOUR_NAMES
    assert abs(t["points_rw"]["lower_inner_R50"][1] - (-5 / 50)) < 2e-3
    assert set(t["metrics_mm"]) == set(lipcam.METRICS) == set(t["metrics_rw"])
    assert t["quality"]["warnings"] == []


def test_pose_video_target_selection(tmp_path):
    k = fake_npz(tmp_path / "take.landmarks.npz")
    run("process", tmp_path / "take.landmarks.npz", "--neutral", "0:10")
    with pytest.raises(subprocess.CalledProcessError):
        run("pose", tmp_path / "take.lip.csv")                          # video needs a target choice
    run("pose", tmp_path / "take.lip.csv", "--auto", "--search", "0:30")
    t = json.loads((tmp_path / "take.pose.json").read_text())["targets"][0]
    assert 25 <= t["frames"][0] <= 29                                   # ramp ends at 25, then holds
    run("pose", tmp_path / "take.lip.csv", "--target-ms", 20 * 1000 / 240 + 1, "--window", 2, "--label", "x")
    t = json.loads((tmp_path / "take.pose.json").read_text())["targets"][0]
    assert t["label"] == "x" and t["frames"] == [18, 19, 20, 21, 22]
    assert abs(t["metrics_mm"]["jaw_dy"] - (-6 * k[18:23].mean())) < 0.1
    run("pose", tmp_path / "take.lip.csv", "--target-frame", 40, "--window", 1)
    t = json.loads((tmp_path / "take.pose.json").read_text())["targets"][0]
    assert t["frames"] == [39, 41] and not t["quality"]["found"]          # frame 40 has no face


def test_pose_simulation_defaults_to_last_frame(tmp_path):
    test_process_maya_end_to_end(tmp_path)
    run("pose", tmp_path / "sim_syn.lip.csv")
    pose = json.loads((tmp_path / "sim_syn.pose.json").read_text())
    assert pose["kind"] == "simulation" and pose["targets"][0]["frames"] == [59]
    assert abs(pose["targets"][0]["metrics_rw"]["width"] - 54 / 50) < 1e-4


def test_image_rejects_rest_without_face(tmp_path):
    blank = tmp_path / "rest image ü.png"
    lipcam.write_image(blank, np.full((240, 320, 3), 128, np.uint8))
    lipcam.write_image(tmp_path / "t.png", np.full((240, 320, 3), 128, np.uint8))
    r = subprocess.run([sys.executable, str(HERE / "lipcam.py"), "image", str(blank), str(tmp_path / "t.png"),
                        "--output", str(tmp_path / "x")], capture_output=True, text=True)
    assert r.returncode != 0 and "no face found in the rest image" in r.stderr


# ----------------------------------------------------------------------------- contours

def test_contour_names_order_and_sign():
    c = G.contour_names({"upper_outer": [0], "lower_inner": [0]}, [0.5, 0.25, 0.75])
    assert [n for n, _, _ in c[:6]] == ["upper_outer_" + s for s in ("R75", "R50", "R25", "L25", "L50", "L75")]
    assert [u for _, _, u in c[:6]] == [-0.75, -0.5, -0.25, 0.25, 0.5, 0.75]
    assert len(c) == 12 and c[6][1] == "lower_inner"
    with pytest.raises(ValueError):
        G.contour_names({"a": [0]}, [1.5])


def test_contour_weights_bracket_and_clamp():
    ring_x = np.array([-10.0, -6, -2, 2, 6, 10])
    idx, w, cl = G.contour_weights(ring_x, 0.0, 10.0, [-0.75, -0.5, 0.5, -1.2])
    assert idx[:3].tolist() == [[0, 1], [1, 2], [3, 4]]
    assert np.allclose(w[:3], [0.625, 0.25, 0.75])
    assert cl.tolist() == [False, False, False, True] and idx[3].tolist() == [0, 0] and w[3] == 0
    # the combination recovers the target x at neutral and is carried rigidly by any similarity
    X = np.stack([ring_x, RNG.normal(size=6), RNG.normal(size=6)], -1)
    Y = G.apply_contours(X, idx[:3], w[:3])
    assert np.allclose(Y[:, 0], [-7.5, -5, 5])
    s, R, t = 1.3, rot(0.4, 0.2), np.array([1.0, 2, 3])
    assert np.allclose(G.apply_contours(G.apply(s, R, t, X), idx, w), G.apply(s, R, t, G.apply_contours(X, idx, w)))
    # (T, m, 3) input
    assert G.apply_contours(np.stack([X, X]), idx, w).shape == (2, 4, 3)


def test_load_points_generates_contours(tmp_path):
    names, spec, stable = lipcam.load_points(HERE / "points.json")
    assert names[-24:] == CONTOUR_NAMES and names[: len(NAMES)] == NAMES
    assert all(spec[n]["role"] == "contour" and spec[n]["mediapipe"] is None for n in CONTOUR_NAMES)
    assert spec["upper_outer_R50"]["u"] == -0.5 and spec["upper_outer_R50"]["ring"][0] == 61
    assert not set(stable) & {names.index(n) for n in CONTOUR_NAMES}
    bad = dict(DOC, points=dict(SPEC, nose={"mediapipe": 1, "role": "nose"}))
    (tmp_path / "p.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="unknown roles"):
        lipcam.load_points(tmp_path / "p.json")


def test_camera_contours_follow_the_lip(tmp_path):
    k = fake_npz(tmp_path / "take.landmarks.npz")
    out = run("process", tmp_path / "take.landmarks.npz", "--neutral", "0:10")
    assert "warning" not in out
    col = read_csv(tmp_path / "take.lip.csv")
    meta = json.loads((tmp_path / "take.lip.meta.json").read_text())
    ok = np.isfinite(col("width_mm"))
    for side in "RL":
        assert np.allclose(col(f"d_lower_inner_{side}50_y_mm")[ok], -5 * k[ok], atol=0.1)
        assert np.allclose(col(f"d_lower_outer_{side}25_y_mm")[ok], -5 * k[ok], atol=0.1)
        assert np.allclose(col(f"d_upper_outer_{side}50_y_mm")[ok], 0, atol=0.1)
    a, b, w = meta["contour_landmarks"]["upper_outer_R50"]
    ring = DOC["contours"]["upper_outer"]
    assert ring.index(b) == ring.index(a) + 1 and 0 <= w <= 1


def write_pipeline_file(path, frames):
    """frames: {suffix: (lip vertices, jaw vertices)} in canonical axes -> dataV22-style file."""
    LF, JF = lip_ring()[1], jaw_mesh()[1]
    to_maya = lambda P: P * np.array([-1, 1, -1])
    lines = ["#start"]
    for f, (L, J) in frames.items():
        lines += [f"x_middleres_OrbicularisOris{f} = {json.dumps(to_maya(L).tolist())}",
                  f"x_middleres_OrbicularisOris_face_{f} = {json.dumps(LF)}",
                  f"x_middleres_Jaw{f} = {json.dumps(to_maya(J).tolist())}",
                  f"x_middleres_Jaw_face_{f} = {json.dumps(JF)}"]
    path.write_text("\n".join(lines) + "\n")


def test_sim_neutral_file(tmp_path):
    L0, J0 = lip_ring()[0], jaw_mesh()[0]
    L1 = L0.copy()
    L1[L1[:, 1] < 0, 1] -= 1.0
    write_pipeline_file(tmp_path / "au0_neutral.py", {0: (L0 * 1.05, J0), 1: (L0, J0)})   # suffix 1 = rest
    write_pipeline_file(tmp_path / "pose.py", {0: (L0, J0), 1: (L1, J0)})
    sim = lambda *a: subprocess.run([sys.executable, str(HERE / "sim_convert.py"), *map(str, a)],
                                    check=True, capture_output=True, text=True).stdout
    # without the option: unchanged behaviour (first file's frame 0 is neutral), plus a warning
    out = sim(tmp_path / "au0_neutral.py", tmp_path / "pose.py", "--out", tmp_path / "old.sim.csv")
    assert "warning" in out and "--neutral-file" in out
    assert len(read_csv(tmp_path / "old.sim.csv")("frame")) == 4
    assert "warning" not in sim(tmp_path / "pose.py", "--out", tmp_path / "plain.sim.csv")
    # with it: neutral-file suffix 1 first, then the listed files' frames
    sim("--neutral-file", tmp_path / "au0_neutral.py", tmp_path / "pose.py")
    col = read_csv(tmp_path / "pose.sim.csv")
    rec = json.loads((tmp_path / "pose.sim.points.json").read_text())
    assert len(col("frame")) == 3 and rec["neutral_source"]["suffix"] == 1
    lips = [f"{n}_{c}" for n in ("corner_R", "corner_L", "upper_inner", "lower_inner", "upper_outer_L50") for c in "xyz"]
    assert max(abs(col(c)[0] - col(c)[1]) for c in lips) < 1e-6
    assert np.allclose(col("lower_inner_y")[2] - col("lower_inner_y")[1], -1.0)
    sim("--neutral-file", tmp_path / "au0_neutral.py", "--neutral-frame", 0, tmp_path / "pose.py")
    assert abs(read_csv(tmp_path / "pose.sim.csv")("corner_L_x")[0] - 25 * 1.05) < 1.5
    with pytest.raises(subprocess.CalledProcessError):
        sim("--neutral-file", tmp_path / "au0_neutral.py", "--neutral-frame", 7, tmp_path / "pose.py")


# ----------------------------------------------------------------------------- jaw angle

def test_jaw_angle_recovers_known_rotation():
    D = 76.7
    pivot = np.array([0.0, -40.0, -60.0])
    chin = pivot + np.array([0.0, 0.0, D])                      # chin D in front of the axis, level with it
    for deg in (-5.0, 0.0, 3.07, 10.0, 25.0):
        th = np.radians(deg)                                    # opening: chin down and back, about +x
        Rx = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
        moved = (chin - pivot) @ Rx.T + pivot
        assert abs(G.jaw_angle_deg(moved[1] - chin[1], D) - deg) < 1e-9
    assert np.isnan(G.jaw_angle_deg(np.nan, D)) and G.jaw_angle_deg(-2 * D, D) == 90.0
    with pytest.raises(ValueError):
        G.jaw_angle_deg(1.0, 0.0)


def test_camera_jaw_angle_column(tmp_path):
    k = fake_npz(tmp_path / "take.landmarks.npz")
    run("process", tmp_path / "take.landmarks.npz", "--neutral", "0:10", "--jaw-lever-ratio", "0.7")
    col = read_csv(tmp_path / "take.lip.csv")
    meta = json.loads((tmp_path / "take.lip.meta.json").read_text())
    assert meta["jaw_lever_ratio"] == 0.7 and "approximate, anthropometric" in meta["jaw_lever_note"]
    assert abs(meta["nasion_chin_mm"] - 118) < 0.2
    ok = np.isfinite(col("width_mm"))
    expect = np.degrees(np.arcsin(6 * k / (0.7 * 118)))
    assert np.allclose(col("jaw_rot_x_deg")[ok], expect[ok], atol=0.1)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
