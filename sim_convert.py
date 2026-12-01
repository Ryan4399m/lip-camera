#!/usr/bin/env python3
"""sim_convert: the face pipeline's data files (e.g. dataV22.py) -> the CSV `lipcam.py process` reads.

The pipeline writes Python source with one list per mesh per frame:
    x_middleres_<Mesh><frame>        = [[x, y, z], ...]    vertex positions
    x_middleres_<Mesh>_face_<frame>  = [[i, j, k], ...]    faces (same every frame)
The file is parsed as data and never executed.

    python sim_convert.py dataV22.py --plot
    python lipcam.py process dataV22.sim.csv --neutral 0:1 --no-stabilise

Several files are joined into one sequence in the order given. CSV frame 0 is the neutral
pose used for automatic point picking and as the jaw-rotation reference. By default that is
the first frame of the first file; --neutral-file/--neutral-frame choose it explicitly:

    python sim_convert.py --neutral-file dataV22_AU0_neutral.py dataV22_phoneme_EH.py --plot

puts suffix 1 of dataV22_AU0_neutral.py (its rest pose) first, then the frames of the files.

These are muscle and bone surfaces, not skin, so the named points are the closest
anatomical equivalents of what the camera tracks (see pick_points). The 24 lip contour
samples from points.json are picked by pick_contours and checked by check_contours.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

import geometry as G

HERE = Path(__file__).resolve().parent
NAME = re.compile(r"^x_(?P<res>[A-Za-z]+)_(?P<mesh>.+?)(?P<face>_face_)?(?P<frame>\d+)$")
ONE_LINE = re.compile(r"^([A-Za-z_]\w*)\s*=\s*(\[.*\])\s*$")


# ----------------------------------------------------------------------------- reading

def parse_assignments(text):
    """name -> list for every `name = [...]` in the file. One-line JSON-compatible lists take
    a fast path; anything else (multi-line lists, tuples, nan) falls back to a full ast parse."""
    out, leftovers = {}, False
    for line in text.splitlines():
        s = line.strip()
        m = ONE_LINE.match(s)
        if m:
            try:
                out[m.group(1)] = json.loads(m.group(2))
                continue
            except ValueError:
                pass
        if re.match(r"^[A-Za-z_]\w*\s*=\s*[\[(]", s):
            leftovers = True
    if leftovers:
        for node in ast.parse(text).body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name) and node.targets[0].id not in out):
                try:
                    out[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return out


def read_file(path, faces):
    """One data file -> {frame suffix: {mesh: (n,3) array}}; face lists are added to `faces`.
    Only meshes with faces (seen in this or an earlier file) are kept."""
    per = {}
    for name, val in parse_assignments(Path(path).read_text(encoding="utf-8", errors="replace")).items():
        m = NAME.match(name)
        if not m:
            continue
        if m["face"]:
            faces.setdefault(m["mesh"], val)
        else:
            a = np.asarray(val, dtype=float)
            if a.ndim == 2 and a.shape[1] == 3:
                per.setdefault(int(m["frame"]), {})[m["mesh"]] = a
    print(f"{Path(path).name}: frames {sorted(per)}, meshes {sorted(per[min(per)]) if per else []}")
    return {k: {mesh: v for mesh, v in per[k].items() if mesh in faces} for k in sorted(per)}


def load_frames(paths, neutral=None):
    """-> list of {mesh: (n,3) array}, {mesh: faces}, [(path, {suffix: frame})], neutral source.
    Frames ordered by file, then frame number. neutral = (path, K or None) puts frame K of
    that file first (K defaults to 1 if the file has it, else 0)."""
    frames, faces, files, source = [], {}, [], None
    if neutral is not None:
        path, K = neutral
        per = read_file(path, faces)
        if K is None:
            K = 1 if 1 in per else 0
        if K not in per:
            sys.exit(f"--neutral-frame {K}: {path} has frames {sorted(per)}")
        frames.append(per[K])
        source = {"file": str(path), "suffix": K}
        print(f"neutral: {Path(path).name} frame {K} -> CSV frame 0")
    for path in paths:
        per = read_file(path, faces)
        files.append((path, per))
        frames += [per[k] for k in per]
        if source is None and per:
            source = {"file": str(path), "suffix": min(per)}
    if not frames:
        sys.exit("no mesh frames found")
    for mesh, v in frames[0].items():
        for i, fr in enumerate(frames):
            if mesh not in fr or fr[mesh].shape != v.shape:
                sys.exit(f"mesh {mesh} is missing or changes vertex count at frame {i}")
    return frames, faces, files, source


def neutral_warning(files, lips):
    """Without --neutral-file, warn when a '*neutral*' first file's frame 0 is not its rest pose."""
    path, per = files[0]
    if "neutral" not in Path(path).name.lower() or 0 not in per or 1 not in per:
        return None
    if lips not in per[0] or lips not in per[1] or per[0][lips].shape != per[1][lips].shape:
        return None
    d = float(np.abs(per[0][lips] - per[1][lips]).max())
    if d <= 1e-3:
        return None
    msg = (f"warning: {Path(path).name}: frame 0 {lips} differs from frame 1 by up to {d:.3g} units, "
           f"and frame 0 is being used as neutral. If frame 1 is the rest pose, pass "
           f"--neutral-file {Path(path).name} (frame 1 is its default) and list only the pose files.")
    print(msg)
    return d


# ----------------------------------------------------------------------------- orientation

def detect_axes(frame0, lips, jaw):
    """Pipeline axes -> canonical (x viewer's right, y up, z toward camera), assuming Y up.
    The face points from the jaw's centroid toward the lips' centroid."""
    d = frame0[lips].mean(0) - frame0[jaw].mean(0)
    if abs(d[2]) >= abs(d[0]):
        return "X,Y,Z" if d[2] > 0 else "-X,Y,-Z"
    return "-Z,Y,X" if d[0] > 0 else "Z,Y,-X"


# ----------------------------------------------------------------------------- picking

def graph(faces, V):
    import scipy.sparse as sp
    a, b = [], []
    for f in faces:
        for i in range(len(f)):
            a.append(f[i])
            b.append(f[(i + 1) % len(f)])
    e = np.unique(np.array([a + b, b + a]).T, axis=0)       # each undirected edge once per direction
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    A = sp.csr_matrix((w, (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    return A, float(np.median(w))


def midline_sheets(C, A, h):
    """The two surface patches a thin slab at x = 0 cuts from the lip ring: upper and lower lip."""
    from scipy.sparse.csgraph import connected_components
    for k in (1.5, 2.5, 4.0, 6.0):
        band = np.where(np.abs(C[:, 0]) < k * h)[0]
        n, lab = connected_components(A[band][:, band], directed=False)
        sizes = np.bincount(lab)
        if n >= 2 and np.sort(sizes)[-2] >= 5:
            top = np.argsort(sizes)[-2:]
            a, b = band[lab == top[0]], band[lab == top[1]]
            return (a, b) if C[a, 1].mean() > C[b, 1].mean() else (b, a)
    raise RuntimeError("could not split the lip mesh into upper and lower lips at the midline")


def corner_path(C, A, start, end, side, h):
    """Shortest surface path from the upper to the lower inner lip on one side of the midline.
    It has to go round the mouth corner, so its most lateral vertex is the commissure."""
    from scipy.sparse.csgraph import dijkstra
    margin = max(abs(C[start, 0]), abs(C[end, 0])) + 1.5 * h
    keep = np.where(side * C[:, 0] > -margin)[0]
    pos = {v: i for i, v in enumerate(keep)}
    _, pred = dijkstra(A[keep][:, keep], indices=pos[start], return_predecessors=True)
    path, i = [], pos[end]
    while i >= 0:
        path.append(keep[i])
        i = pred[i]
    if path[-1] != start:
        raise RuntimeError("no surface path round the mouth corner")
    return np.array(path[::-1])


def pick_points(frame0, faces, lips, jaw, M):
    """Named vertices on the lip muscle and jaw bone, chosen on the neutral frame.

    corner_R/L    lateral end of the mouth opening (cheilion)
    upper/lower_inner  midline edge of each lip at the opening (stomion side)
    upper/lower_outer  most anterior midline point of each lip (labrale superius/inferius)
    chin          lowest midline point of the jaw (bony menton; the camera sees soft tissue ~1 cm lower)
    """
    C = frame0[lips] @ M.T
    A, h = graph(faces[lips], frame0[lips])
    up, lo = midline_sheets(C, A, h)
    # within each lip, keep the column of vertices closest to x = 0
    up, lo = (s[np.abs(C[s, 0]) <= np.abs(C[s, 0]).min() + 0.5 * h] for s in (up, lo))
    ui, li = up[np.argmin(C[up, 1])], lo[np.argmax(C[lo, 1])]
    picks = {
        "upper_inner": ui, "lower_inner": li,
        "upper_outer": up[np.argmax(C[up, 2])], "lower_outer": lo[np.argmax(C[lo, 2])],
    }
    paths = {}
    for name, side in (("corner_L", +1), ("corner_R", -1)):    # canonical +x = subject's left
        p = corner_path(C, A, ui, li, side, h)
        picks[name] = p[np.argmax(side * C[p, 0])]
        paths[name] = p
    J = frame0[jaw] @ M.T
    _, hj = graph(faces[jaw], frame0[jaw])
    for k in (0.25, 0.5, 1.0, 1.5):                            # stay as close to the midline as the mesh allows
        band = np.where(np.abs(J[:, 0]) < k * hj)[0]
        if len(band) >= 3:
            break
    chin = band[np.argmin(J[band, 1])]
    out = {n: {"mesh": lips, "vtx": int(v)} for n, v in picks.items()}
    out["chin"] = {"mesh": jaw, "vtx": int(chin)}
    return out, paths


def pick_contours(frame0, faces, lips, M, picks, paths, contours):
    """One lip-mesh vertex per contour sample (see geometry.contour_names), on the neutral frame.

    Sample x: x_target = x_mid + u * half_width, from the corner picks.
    inner curves  the corner path (upper inner midline -> corner -> lower inner midline):
                  before the corner vertex is upper_inner, after it lower_inner; take the
                  path vertex with x nearest x_target.
    outer curves  in the column |x - x_target| < 1.5 h, the vertices above (upper) or below
                  (lower) that sample's inner pick and in front of it; the most anterior one.
                  Like upper/lower_outer, this is the anterior ridge, not the vermilion border.
    """
    C = frame0[lips] @ M.T
    _, h = graph(faces[lips], frame0[lips])
    cR, cL = C[picks["corner_R"]["vtx"]], C[picks["corner_L"]["vtx"]]
    x_mid, half = (cR[0] + cL[0]) / 2, np.linalg.norm(cL[:2] - cR[:2]) / 2
    halves = {}
    for side, corner in (("R", "corner_R"), ("L", "corner_L")):
        p = paths[corner]
        ci = int(np.where(p == picks[corner]["vtx"])[0][0])
        halves[side] = {"upper_inner": p[:ci], "lower_inner": p[ci + 1:]}
    out = {}
    for name, curve, u in sorted(contours, key=lambda c: "outer" in c[1]):   # inner first
        side = "R" if u < 0 else "L"
        xt = x_mid + u * half
        if curve in ("upper_inner", "lower_inner"):
            path = halves[side][curve]
            if not len(path):
                raise RuntimeError(f"{name}: the {curve} half of the {side} corner path is empty")
            v = path[np.argmin(np.abs(C[path, 0] - xt))]
        elif curve in ("upper_outer", "lower_outer"):
            inner = C[out[name.replace("outer", "inner", 1)]["vtx"]]
            col = np.where(np.abs(C[:, 0] - xt) < 1.5 * h)[0]
            above = C[col, 1] > inner[1] if curve == "upper_outer" else C[col, 1] < inner[1]
            cand = col[above & (C[col, 2] > inner[2])]
            if not len(cand):
                raise RuntimeError(f"{name}: no lip vertex in front of the inner pick at x = {xt:.2f}")
            v = cand[np.argmax(C[cand, 2])]
        else:
            raise RuntimeError(f"unknown contour '{curve}'; sim_convert knows upper/lower_inner/outer")
        out[name] = {"mesh": lips, "vtx": int(v)}
    return out


def check_contours(frame0, M, picks, contours):
    """Fail loudly if the contour picks are not a sane lip outline."""
    pos = lambda n: frame0[picks[n]["mesh"]][picks[n]["vtx"]] @ M.T
    errs = []
    seen = {}
    for n, p in picks.items():
        seen.setdefault((p["mesh"], p["vtx"]), []).append(n)
    errs += [f"same vertex picked for {ns}" for ns in seen.values() if len(ns) > 1]
    for curve in dict.fromkeys(c for _, c, _ in contours):
        ns = [n for n, c, _ in contours if c == curve]
        xs = [pos(n)[0] for n in ns]
        if not all(b > a for a, b in zip(xs, xs[1:])):
            errs.append(f"{curve}: x does not increase from {ns[0]} to {ns[-1]}: {np.round(xs, 3).tolist()}")
    for n, c, _ in contours:
        if c != "upper_outer":
            continue
        tag = n[len("upper_outer"):]
        if not all(f"{k}{tag}" in picks for k in ("upper_inner", "lower_inner", "lower_outer")):
            continue
        ys = [pos(f"{k}{tag}")[1] for k in ("upper_outer", "upper_inner", "lower_inner", "lower_outer")]
        if not ys[0] > ys[1] >= ys[2] > ys[3]:
            errs.append(f"sample {tag[1:]}: need upper_outer.y > upper_inner.y >= lower_inner.y > lower_outer.y, "
                        f"got {np.round(ys, 3).tolist()}")
    if errs:
        sys.exit("contour picks failed checks:\n  " + "\n  ".join(errs)
                 + "\nCheck the --plot image; override a pick with its 'sim' entry in points.json.")


# ----------------------------------------------------------------------------- output

def jaw_rotation(J0, Jf, M):
    """Rigid fit of the whole jaw against frame 0: signed angle about canonical x
    (positive = opening, chin down and back), and the fit residual."""
    s, R, t = G.umeyama(J0 @ M.T, Jf @ M.T, with_scale=False)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    if ang > 1e-9:
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        ang *= np.sign(w[0]) if abs(w[0]) > 1e-12 else 1.0
    res = float(np.linalg.norm(G.apply(s, R, t, J0 @ M.T) - Jf @ M.T, axis=1).max())
    return ang, res


def plot(frame0, faces, lips, jaw, M, picks, paths, out, contour_curves=None):
    """Front and side views of the lip mesh with the named picks (red), the corner paths
    (blue) and the contour samples (orange, labelled R75 .. L75 along each curve)."""
    contour_curves = contour_curves or {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C, J = frame0[lips] @ M.T, frame0[jaw] @ M.T
    tri = [f for f in faces[lips] if len(f) == 3]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    for a, (i, lab) in zip(ax, ((0, "front (x = viewer's right)"), (2, "side (z = toward camera)"))):
        a.triplot(C[:, i], C[:, 1], tri, lw=0.08, color="0.6")
        a.scatter(J[::5, i], J[::5, 1], s=0.3, c="0.8")
        for p in paths.values():
            a.plot(C[p, i], C[p, 1], lw=1, c="tab:blue")
        for n, v in picks.items():
            if n in contour_curves:
                continue
            P = (J if v["mesh"] == jaw else C)[v["vtx"]]
            a.scatter(P[i], P[1], s=30, c="tab:red", zorder=3)
            a.annotate(n, (P[i], P[1]), textcoords="offset points", xytext=(5, 5), fontsize=8)
        for curve in dict.fromkeys(contour_curves.values()):
            ns = [n for n, c in contour_curves.items() if c == curve]
            P = np.array([C[picks[n]["vtx"]] for n in ns])
            a.plot(P[:, i], P[:, 1], "o-", ms=3, lw=0.8, c="tab:orange", zorder=3)
            for n, q in zip(ns, P):
                a.annotate(n[len(curve) + 1:], (q[i], q[1]), textcoords="offset points",
                           xytext=(2, 4 if "upper" in curve else -9), fontsize=5, color="tab:orange")
        a.set_title(lab)
        a.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--points", default=str(HERE / "points.json"),
                   help="named points; any entry with a 'sim' {mesh, vtx} overrides the automatic pick")
    p.add_argument("--lips", default="OrbicularisOris")
    p.add_argument("--jaw", default="Jaw")
    p.add_argument("--axes", default="auto", help="auto, or e.g. -X,Y,-Z (pipeline axes -> canonical)")
    p.add_argument("--out", help="output CSV (default <first file>.sim.csv)")
    p.add_argument("--plot", action="store_true", help="save a PNG of the picked points to check them")
    p.add_argument("--neutral-file", help="data file holding the neutral pose; that frame becomes CSV frame 0")
    p.add_argument("--neutral-frame", type=int,
                   help="suffix K in x_middleres_<Mesh>K of --neutral-file (default 1 if present, else 0)")
    a = p.parse_args()
    if a.neutral_frame is not None and not a.neutral_file:
        sys.exit("--neutral-frame needs --neutral-file")

    frames, faces, files, neutral_source = load_frames(
        a.files, (a.neutral_file, a.neutral_frame) if a.neutral_file else None)
    f0 = frames[0]
    for m in (a.lips, a.jaw):
        if m not in f0:
            sys.exit(f"mesh '{m}' not found; available: {sorted(f0)}")
    if not a.neutral_file:
        neutral_warning(files, a.lips)
    axes = detect_axes(f0, a.lips, a.jaw) if a.axes == "auto" else a.axes
    M = G.axes_matrix(axes)
    print(f"axes {axes} -> canonical (x viewer's right, y up, z toward camera)")

    picks, paths = pick_points(f0, faces, a.lips, a.jaw, M)
    doc = json.loads(Path(a.points).read_text())
    spec = doc["points"]
    for n, v in spec.items():
        if v.get("sim") and v.get("role") != "contour":
            picks[n] = {"mesh": v["sim"]["mesh"], "vtx": int(v["sim"]["vtx"])}
    contours = G.contour_names(doc.get("contours") or {}, doc.get("contour_samples") or [])
    if contours:
        try:
            picks.update(pick_contours(f0, faces, a.lips, M, picks, paths, contours))
        except RuntimeError as e:
            sys.exit(f"contour picking failed: {e}")
        for n, _, _ in contours:                                    # manual overrides
            if (spec.get(n) or {}).get("sim"):
                picks[n] = {"mesh": spec[n]["sim"]["mesh"], "vtx": int(spec[n]["sim"]["vtx"])}
    names = [n for n in spec if n in picks and spec[n].get("role") != "contour"] + [n for n, _, _ in contours]
    check_contours(f0, M, {n: picks[n] for n in names}, contours)

    first = Path(a.files[0])
    out = Path(a.out) if a.out else first.with_suffix(".sim.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "jaw_rot_x_deg", "jaw_fit_residual"] + [f"{n}_{c}" for n in names for c in "xyz"])
        for i, fr in enumerate(frames):
            ang, res = jaw_rotation(f0[a.jaw], fr[a.jaw], M)
            row = [i, f"{ang:.6f}", f"{res:.3g}"]
            for n in names:
                row += [f"{x:.6f}" for x in fr[picks[n]["mesh"]][picks[n]["vtx"]] @ M.T]
            w.writerow(row)
            print(f"  frame {i}: jaw rotation {ang:+.3f} deg (rigid-fit residual {res:.1e})")
    rec = {"files": a.files, "axes": axes, "neutral_frame": 0, "neutral_source": neutral_source,
           "points": {n: picks[n] for n in names},
           "contours": {n: {"curve": c, "u": u} for n, c, u in contours},
           "position_frame0": {n: (f0[picks[n]["mesh"]][picks[n]["vtx"]] @ M.T).round(3).tolist() for n in names}}
    out.with_suffix(".points.json").write_text(json.dumps(rec, indent=2))
    named = [n for n in names if n not in {c[0] for c in contours}]
    print(f"wrote {out} ({len(frames)} frames, points: {', '.join(named)}"
          + (f" + {len(contours)} contour points)" if contours else ")"))
    print(f"wrote {out.with_suffix('.points.json')}")
    if a.plot:
        plot(f0, faces, a.lips, a.jaw, M, {n: picks[n] for n in names}, paths, out.with_suffix(".png"),
             {n: c for n, c, _ in contours})


if __name__ == "__main__":
    main()
