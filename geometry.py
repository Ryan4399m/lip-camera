"""Pure-numpy geometry shared by the camera and simulation paths.

Canonical head frame used everywhere (right-handed):
    x -> viewer's right (the subject's left)
    y -> up
    z -> toward the camera, so lip protrusion is +z

Every function here is unit-agnostic: lengths come out in whatever units go in.
"""
from __future__ import annotations

import numpy as np

# Population mean horizontal visible iris diameter, 11.7 +/- 0.5 mm. This is the
# constant Google's MediaPipe Iris work uses for metric depth (Ablavatski et al. 2020).
IRIS_DIAMETER_MM = 11.7

# Named points that the metrics need. Names must match points.json.
REQUIRED = ("corner_R", "corner_L", "upper_outer", "lower_outer",
            "upper_inner", "lower_inner", "chin")

# MediaPipe Face Landmarker iris boundary indices (4 per eye; 468 and 473 are centres).
IRIS_RINGS = ((469, 470, 471, 472), (474, 475, 476, 477))


def mp_to_canonical(L: np.ndarray, width: int, height: int) -> np.ndarray:
    """MediaPipe normalised landmarks -> canonical pixel units.

    MediaPipe gives x right and y down, both normalised by image width/height,
    and z as relative depth (smaller = closer) on roughly the same scale as x.
    """
    L = np.asarray(L, dtype=np.float64)
    out = np.empty_like(L)
    out[..., 0] = L[..., 0] * width
    out[..., 1] = -L[..., 1] * height
    out[..., 2] = -L[..., 2] * width
    return out


def axes_matrix(text: str) -> np.ndarray:
    """'X,Y,Z' or e.g. '-X,Y,-Z': which source axis becomes canonical x, y, z.
    Returns M with canonical = source @ M.T. Raises ValueError if not a signed permutation."""
    M = np.zeros((3, 3))
    toks = text.upper().replace(" ", "").split(",")
    if len(toks) != 3:
        raise ValueError(f"axes '{text}' needs three comma-separated entries")
    for row, tok in enumerate(toks):
        axis = tok.lstrip("+-")
        if axis not in "XYZ" or len(axis) != 1:
            raise ValueError(f"axes '{text}' contains invalid entry '{tok}'")
        M[row, "XYZ".index(axis)] = -1.0 if tok.startswith("-") else 1.0
    if abs(abs(np.linalg.det(M)) - 1.0) > 1e-9:
        raise ValueError(f"axes '{text}' is not a permutation of X,Y,Z")
    return M


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity transform with dst ~= s * R @ src + t (Umeyama 1991).

    src, dst: (n, d) corresponding points. Returns (s, R, t); R is a proper rotation.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.ndim != 2 or dst.shape != src.shape or src.shape[1] not in (2, 3):
        raise ValueError("src and dst must have matching (n, 2) or (n, 3) shapes")
    n, d = src.shape
    if n < d or not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("src and dst need enough finite corresponding points")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    variance = (sc ** 2).sum() / n
    if variance <= np.finfo(float).eps:
        raise ValueError("src points must not all be identical")
    U, D, Vt = np.linalg.svd(dc.T @ sc / n)
    S = np.eye(d)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:   # forbid reflections
        S[-1, -1] = -1.0
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / variance) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def fit_similarity(src: np.ndarray, dst: np.ndarray, planar: bool):
    """3-D similarity from src to dst. With planar=True, rotation/scale are fitted in
    x-y only (roll + in-plane translation + scale), and z is only scaled and re-centred.
    Planar is the safer choice for a single frontal camera, whose z is a network guess."""
    if not planar:
        return umeyama(src, dst)
    s, R2, t2 = umeyama(src[:, :2], dst[:, :2])
    R = np.eye(3)
    R[:2, :2] = R2
    tz = dst[:, 2].mean() - s * src[:, 2].mean()
    return s, R, np.array([t2[0], t2[1], tz])


def apply(s: float, R: np.ndarray, t: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return s * pts @ R.T + t


def neutral_template(P, found, stable, a, b, planar=False) -> np.ndarray:
    """Average of frames [a, b) after aligning each to the first tracked one on the
    stable points. P: (T, n, 3). Returns (n, 3) in the first frame's units."""
    P = np.asarray(P, dtype=np.float64)
    found = np.asarray(found, dtype=bool)
    stable = np.asarray(stable, dtype=int)
    if P.ndim != 3 or len(found) != len(P) or len(stable) < 2:
        raise ValueError("P, found, and stable points have incompatible shapes")
    valid = np.isfinite(P[:, stable]).all(axis=(1, 2))
    idx = [i for i in range(a, b) if found[i] and valid[i]]
    if not idx:
        raise ValueError(f"no tracked frames in neutral range {a}:{b}")
    ref = P[idx[0]]
    aligned = [apply(*fit_similarity(P[i, stable], ref[stable], planar), P[i]) for i in idx]
    return np.mean(aligned, axis=0)


def stabilise(P, found, stable, neutral, planar=False):
    """Map each frame into the neutral frame by a similarity fit on the stable points.

    Returns Q (T, n, 3), rms residual of the stable points after the fit (T,), and
    the fitted scale (T,). A rising residual means the 'stable' points moved relative
    to each other (expression, bad tracking) or the head rotated out of plane.
    """
    P = np.asarray(P, dtype=np.float64)
    found = np.asarray(found, dtype=bool)
    stable = np.asarray(stable, dtype=int)
    neutral = np.asarray(neutral, dtype=np.float64)
    if P.ndim != 3 or len(found) != len(P) or len(stable) < 2:
        raise ValueError("P, found, and stable points have incompatible shapes")
    if neutral.shape != P.shape[1:] or not np.isfinite(neutral[stable]).all():
        raise ValueError("neutral must match one frame and contain finite stable points")
    T = P.shape[0]
    Q = np.full_like(P, np.nan, dtype=np.float64)
    rms = np.full(T, np.nan)
    scale = np.full(T, np.nan)
    for i in range(T):
        if not found[i] or not np.isfinite(P[i, stable]).all():
            continue
        s, R, t = fit_similarity(P[i, stable], neutral[stable], planar)
        Q[i] = apply(s, R, t, P[i])
        r = Q[i, stable] - neutral[stable]
        if planar:
            r = r[:, :2]
        rms[i] = np.sqrt((r ** 2).sum(1).mean())
        scale[i] = s
    return Q, rms, scale


def iris_diameter_px(C: np.ndarray) -> float:
    """Horizontal iris diameter from canonical landmarks (478, 3), averaged over both
    eyes. Independent of the boundary-point order: the horizontal diameter is the
    pair of boundary points with the largest x separation."""
    C = np.asarray(C, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] <= max(max(r) for r in IRIS_RINGS) or C.shape[1] < 2:
        raise ValueError("C must contain the 478-point MediaPipe landmark layout")
    ds = []
    for ring in IRIS_RINGS:
        pts = C[list(ring), :2]
        if not np.isfinite(pts).all():
            return float("nan")
        pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
        i, j = max(pairs, key=lambda p: abs(pts[p[0], 0] - pts[p[1], 0]))
        ds.append(np.linalg.norm(pts[i] - pts[j]))
    return float(np.mean(ds))


def frontal_metrics(Q, neutral, names):
    """Lip and jaw measures in the frontal (x, y) plane, so a frontal camera and the
    simulation are measured the same way. Depth is reported separately (protrusion_z).

    Q: (T, n, 3) stabilised; neutral: (n, 3). Returns (dict of (T,) arrays, rest width).
    Apertures are signed vertical gaps: negative means the tracked upper lip point is
    below the lower one, which during closure usually means tracker error.
    """
    ix = {k: i for i, k in enumerate(names)}

    def gap_xy(A, a, b):
        return np.linalg.norm(A[..., ix[a], :2] - A[..., ix[b], :2], axis=-1)

    def dy(a, b):
        return Q[:, ix[a], 1] - Q[:, ix[b], 1]

    rest_width = float(gap_xy(neutral, "corner_R", "corner_L"))
    chin = Q[:, ix["chin"]] - neutral[ix["chin"]]
    lips_z = (Q[:, ix["upper_outer"], 2] - neutral[ix["upper_outer"], 2]
              + Q[:, ix["lower_outer"], 2] - neutral[ix["lower_outer"], 2]) / 2
    m = {
        "width": gap_xy(Q, "corner_R", "corner_L"),
        "aperture_in": dy("upper_inner", "lower_inner"),
        "aperture_out": dy("upper_outer", "lower_outer"),
        "jaw_dx": chin[:, 0],
        "jaw_dy": chin[:, 1],
        "jaw_dz": chin[:, 2],
        "protrusion_z": lips_z,
    }
    return m, rest_width
