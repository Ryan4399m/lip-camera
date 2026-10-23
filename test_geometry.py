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
SPEC = json.loads((HERE / "points.json").read_text())["points"]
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


def fake_npz(path, mm_per_px=0.2, W=1920, H=1080):
    """Write a .landmarks.npz as `track` would, from the synthetic sequence."""
    N, X, k = synthetic_sequence()
    P = head_motion(X, planar=True)
    T = len(P)
    L = RNG.uniform(0.3, 0.7, size=(T, 478, 3))
    px = P / mm_per_px + np.array([W / 2, -H / 3, 0])         # to canonical px, face placed in image
    for j, n in enumerate(NAMES):
        mi = SPEC[n]["mediapipe"]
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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
