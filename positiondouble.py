## -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import pyvista as pv
from scipy.spatial.distance import cdist

DEBUG_ALIGN = True

ENABLE_STAND_UP = True
RZ_PI = np.array([[-1.0, 0.0, 0.0],
                  [ 0.0,-1.0, 0.0],
                  [ 0.0, 0.0, 1.0]], dtype=float)

# ============================================================
# Optional: uniform scaling
# ============================================================
def normalize_scale_to_target_span(mesh: pv.PolyData, target_span: float = 200.0) -> float:
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
    sx, sy, sz = (xmax - xmin), (ymax - ymin), (zmax - zmin)
    span = max(float(sx), float(sy), float(sz), 1e-12)
    s = float(target_span) / span
    mesh.points *= s
    return s


# ============================================================
# Area-weighted normal tensor (MATLAB-style)
# ============================================================
def _area_weighted_normal_tensor(m: pv.PolyData) -> tuple[np.ndarray, float]:
    tri = m if m.is_all_triangles else m.triangulate(inplace=False)
    tri = tri.compute_normals(cell_normals=True, point_normals=False, inplace=False)
    tri = tri.compute_cell_sizes(length=False, area=True, volume=False)

    n = tri.cell_normals.astype(float)
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    a = tri.cell_data["Area"].astype(float)

    SA = float(np.sum(a)) or 1.0
    outer = np.einsum("ni,nj->nij", n, n)
    M = (a[:, None, None] * outer).sum(axis=0) / SA
    return M, SA


# ============================================================
# MATLAB: NormInertiaPosing_for_GUI
# ============================================================
def norm_inertia_posing_for_gui(M: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eig(M)
    vals = np.abs(vals)

    colmax = int(np.argmax(vals))
    colmin = int(np.argmin(vals))

    zax = vecs[:, colmin].real
    xax = vecs[:, colmax].real
    tyax = np.cross(zax, xax)

    remaining = {0, 1, 2} - {colmin, colmax}
    colav = remaining.pop()
    v_av = vecs[:, colav].real

    eps8 = 8.0 * np.finfo(float).eps
    yax = -v_av if np.any(np.abs(v_av - tyax) > eps8) else v_av

    return np.column_stack([xax, yax, zax])

def norm2_posing_for_gui(M: np.ndarray) -> np.ndarray:
    """
    MATLAB Norm2Posing_for_GUI-equivalent:
    מקבל טנזור 3x3 סימטרי (מבוסס נורמלים+שטחים) ומחזיר Tr עם עמודות [x,y,z].
    z = eigenvector של הערך העצמי המינימלי
    x = eigenvector של הערך העצמי המקסימלי
    y = cross(z, x) כדי להבטיח מערכת ימנית + תיקון det
    """
    M = 0.5 * (M + M.T)  # להבטיח סימטריות

    vals, vecs = np.linalg.eigh(M)  # יציב לסימטרי, vecs עמודות

    colmin = int(np.argmin(vals))
    colmax = int(np.argmax(vals))

    zax = vecs[:, colmin]
    xax = vecs[:, colmax]

    zax = zax / (np.linalg.norm(zax) + 1e-12)
    xax = xax / (np.linalg.norm(xax) + 1e-12)

    yax = np.cross(zax, xax)
    ny = np.linalg.norm(yax)
    if ny < 1e-12:
        # נדיר: כמעט קולינארי → קח את הווקטור השלישי מהפירוק
        remaining = ({0, 1, 2} - {colmin, colmax}).pop()
        yax = vecs[:, remaining]
        yax = yax / (np.linalg.norm(yax) + 1e-12)
    else:
        yax = yax / ny

    Tr = np.column_stack([xax, yax, zax])
    if np.linalg.det(Tr) < 0:
        Tr[:, 1] *= -1.0  # להפוך Y כדי לקבל det=+1

    return Tr

# ============================================================
# MATLAB constants
# ============================================================
MR = np.array([[0, 1, 0],
               [-1, 0, 0],
               [0, 0, 1]], dtype=float)

B = np.array([[1, 0, 0],
              [0, 0, 1],
              [0, -1, 0]], dtype=float)
# MATLAB Ult2Pose_for_GUI: rotate 180° about X
RX_PI = np.array([[1.0, 0.0, 0.0],
                  [0.0,-1.0, 0.0],
                  [0.0, 0.0,-1.0]], dtype=float)

def _rotation_z(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=float)


# ============================================================
# UniteTwoContours_for_GUI (faithful)
# ============================================================
def unite_two_contours_for_gui_like_matlab(
    v: np.ndarray,
    mz_idx: np.ndarray,
    mx_idx: np.ndarray,
    dmaxmin: np.ndarray,
) -> tuple[np.ndarray, float]:

    w1 = v[mz_idx][:, [0, 2]]
    w2 = v[mx_idx][:, [0, 2]]
    w = np.vstack([w1, w2])

    wd = cdist(w, w)
    np.fill_diagonal(wd, np.nan)

    ip = [0]
    yp = [0.0]
    r = 0

    while True:
        if len(ip) >= wd.shape[0]:
            break
        row = wd[r]
        if np.all(np.isnan(row)):
            break
        iY = int(np.nanargmin(row))
        Y = float(row[iY])
        if Y >= 2.0:
            break
        wd[r, :] = np.nan
        wd[:, r] = np.nan
        ip.append(iY)
        yp.append(Y)
        r = iY

    ip = np.asarray(ip, int)
    yp = np.asarray(yp, float)

    mc = np.concatenate([mz_idx, mx_idx])
    dover = float(np.max(dmaxmin) / 40.0)

    vz = np.where(yp == 0)[0]
    vt = np.where(yp > dover)[0]
    if vt.size > 0:
        vz = np.concatenate([vz, np.arange(vt[0], len(ip))])

    if vz.size > 0:
        ip = np.delete(ip, vz)

    contour = v[mc[ip]]
    contour = np.vstack([contour, contour[0]])

    xct = contour[:, 0]
    yct = contour[:, 2]
    dxct = np.diff(xct)
    yctav = (yct[:-1] + yct[1:]) / 2.0
    if np.sum(dxct * yctav) < 0:
        contour = np.flipud(contour)

    return contour, dover


# ============================================================
# DrawContour_for_GUI
# ============================================================
def draw_contour_for_gui_like_matlab(
    v: np.ndarray,
    pitch: float | None = None,
) -> tuple[np.ndarray, float, int, np.ndarray]:

    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    dmaxmin = vmax - vmin

    if pitch is None:
        nslices = max(int(np.ceil(np.sqrt(v.shape[0]) / 1.5)), 1)
        pitch_used = (vmax[0] - vmin[0]) / nslices
    else:
        pitch_used = float(pitch)
        nslices = max(int(np.ceil((vmax[0] - vmin[0]) / pitch_used)), 1)

    xin = vmin[0]
    ixin = int(np.argmin(v[:, 0]))

    minz = np.full(nslices, np.nan)
    maxz = np.full(nslices, np.nan)
    bad = []

    for i in range(nslices):
        ix = np.flatnonzero((v[:, 0] > xin) & (v[:, 0] <= xin + pitch_used))
        if len(ix) < 2:
            bad.append([i + 1, len(ix)])
        else:
            z = v[ix, 2]
            minz[i] = ix[np.argmin(z)]
            maxz[i] = ix[np.argmax(z)]
        xin += pitch_used

    egnor = np.asarray(bad, float) if bad else np.zeros((0, 2), float)

    good = ~np.isnan(minz) & ~np.isnan(maxz)
    mz_idx = np.concatenate([[ixin], maxz[good].astype(int), minz[good].astype(int)[::-1], [ixin]])

    pitch1 = (vmax[2] - vmin[2]) / nslices
    zin = vmin[2]
    izin = int(np.argmin(v[:, 2]))

    minx = np.full(nslices, np.nan)
    maxx = np.full(nslices, np.nan)

    for i in range(nslices):
        iz = np.flatnonzero((v[:, 2] > zin) & (v[:, 2] <= zin + pitch1))
        if len(iz) >= 2:
            x = v[iz, 0]
            minx[i] = iz[np.argmin(x)]
            maxx[i] = iz[np.argmax(x)]
        zin += pitch1

    good2 = ~np.isnan(minx) & ~np.isnan(maxx)
    mx_idx = np.concatenate([[izin], maxx[good2].astype(int), minx[good2].astype(int)[::-1], [izin]])

    contour, _ = unite_two_contours_for_gui_like_matlab(v, mz_idx, mx_idx, dmaxmin)
    return contour, pitch_used, nslices, egnor


# ============================================================
# Compute front rotation w
# ============================================================
def maximal_distance_between_points_2d(points: np.ndarray) -> tuple[int, int]:
    max_dist = -1.0
    i1 = i2 = 0
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            d = np.sum((points[i] - points[j]) ** 2)
            if d > max_dist:
                max_dist = d
                i1, i2 = i, j
    return i1, i2


def compute_front_w_from_contour_xz(contour_3d: np.ndarray) -> float:
    xz = contour_3d[:, [0, 2]]
    i1, i2 = maximal_distance_between_points_2d(xz)

    dx = float(xz[i2, 0] - xz[i1, 0])
    dz = float(xz[i2, 1] - xz[i1, 1])

    # זווית הכיוון של ה-chord ביחס ל+X במישור XZ
    theta = float(np.arctan2(dz, dx))  # [-pi, pi]

    # כמו MATLAB: רוצים שאחרי הסיבוב הכיוון יהיה 90° => ציר Z
    w = (np.pi / 2.0) - theta

    # נרמול ל[-pi, pi]
    w = (w + np.pi) % (2*np.pi) - np.pi

    if DEBUG_ALIGN:
        print(f"[front chord] dx={dx:.6g}, dz={dz:.6g}, theta={np.rad2deg(theta):.6f}")
        print(f"[front] w = {np.rad2deg(w):.6f} deg")

    return w

# ============================================================
# Apply MATLAB front logic
# ============================================================
def apply_matlab_front_from_silhouette(
    aligned: pv.PolyData,
    Ttr: np.ndarray,
    *,
    pitch: float | None = None,
    debug: bool = True,
) -> tuple[pv.PolyData, np.ndarray, float]:

    def _rotation_x(angle_rad: float) -> np.ndarray:
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        return np.array([[1.0, 0.0, 0.0],
                         [0.0, c, -s],
                         [0.0, s,  c]], dtype=float)

    pts = aligned.points
    ver = pts @ MR.T

    contour, pitch_used, nslices, egnor = draw_contour_for_gui_like_matlab(ver, pitch)
    w = compute_front_w_from_contour_xz(contour)

    # front rotation
    R_total = MR.T @ B.T @ _rotation_z(w).T

    out = aligned.copy(deep=True)
    out.points = pts @ R_total

    # stand-up (אם אתה רוצה להשאיר כמו עכשיו)
    xmin, xmax, ymin, ymax, zmin, zmax = out.bounds
    dx = xmax - xmin
    dy = ymax - ymin
    dz = zmax - zmin

    stood_up = False
    if ENABLE_STAND_UP and (dy > dx) and (dy > dz):
        Rx = _rotation_x(np.pi / 2.0)
        out.points = out.points @ Rx
        R_total = R_total @ Rx
        stood_up = True

        xmin, xmax, ymin, ymax, zmin, zmax = out.bounds
        dx = xmax - xmin
        dy = ymax - ymin
        dz = zmax - zmin

    # עדכון הטרנספורם המצטבר (עקביות עם P_final = P0 @ Ttr.T)
    Ttr_new = R_total.T @ Ttr

    if debug:
        print("[front] w_deg =", float(np.rad2deg(w)))
        print(f"[front] pitch_used={pitch_used:.6g}, nslices={nslices}, egnor_rows={len(egnor)}")
        print(f"[front] stood_up={stood_up} | after: dx={dx:.3f}, dy={dy:.3f}, dz={dz:.3f}")

    return out, Ttr_new, float(np.rad2deg(w))

# ============================================================
# Main pipeline
# ============================================================
from artifact_app.processing.center_of_mass import compute_area_weighted_centroid

def align_mesh_matlab_mode(mesh: pv.PolyData, *, target_span: float | None = None):
    aligned = mesh.copy(deep=True)

    # ============================================================
    # A) center around CM (vcm)
    # ============================================================
    com = compute_area_weighted_centroid(aligned)
    aligned.points = aligned.points - com
    P0 = aligned.points.copy()  # vcm (אחרי COM)

    # ============================================================
    # B) build tensor + Tr  (NormInertiaPosing_for_GUI)
    # ============================================================
    M, _ = _area_weighted_normal_tensor(aligned)
    Tr = norm_inertia_posing_for_gui(M)

    if DEBUG_ALIGN:
        ortho_err = np.linalg.norm(Tr.T @ Tr - np.eye(3))
        det = np.linalg.det(Tr)
        print(f"[NormInertia] ortho_err={ortho_err:.3e} det={det:.6f}")

    # ============================================================
    # C) Ult3Pose_for_GUI => InvTrr, ואז vct = InvTrr * vcm'
    # ============================================================
    InvTrr = ult3_pose_for_gui_like_matlab(P0, Tr)  # מחזיר inv(Tr) או RX_PI@inv(Tr)

    # IMPORTANT: לשמור על אותה מוסכמה כמו ה-check שלך: P_new = P_old @ T.T
    aligned.points = P0 @ InvTrr.T

    Ttr = InvTrr  # זה הטרנספורם המצטבר אחרי C (במונחי מטלב)

    if DEBUG_ALIGN:
        midz = 0.5 * (float(aligned.points[:, 2].min()) + float(aligned.points[:, 2].max()))
        print(f"[Ult3Pose] midz={midz:.6g}")

    # שמור את Tuzy (אחרי C, לפני front) לשלב E
    Tuzy = Ttr.copy()

    # ============================================================
    # D) front from silhouette (עובד על vct)
    # ============================================================
    aligned, Ttr, _wdeg = apply_matlab_front_from_silhouette(
        aligned, Ttr, pitch=None, debug=DEBUG_ALIGN
    )

    # ============================================================
    # E) AlignInertiaToUzy (180° סביב Z אם צריך)
    # ============================================================
    Ttr_new = matlab_align_inertia_to_uzy(Ttr, Tuzy)

    # אם השתנה, חייבים להחיל גם על הנקודות
    if not np.allclose(Ttr_new, Ttr, atol=1e-12, rtol=1e-12):
        aligned.points = aligned.points @ RZ_PI.T
        Ttr = Ttr_new
        if DEBUG_ALIGN:
            print("[AlignInertiaToUzy] applied RZ_PI")
    else:
        if DEBUG_ALIGN:
            print("[AlignInertiaToUzy] no change")

    # ============================================================
    # Optional scale
    # ============================================================
    if target_span is not None:
        normalize_scale_to_target_span(aligned, target_span)

    # ============================================================
    # Sanity check: P0 @ Ttr.T == aligned.points
    # ============================================================
    if DEBUG_ALIGN:
        P_recon = P0 @ Ttr.T
        rel_err = np.linalg.norm(P_recon - aligned.points) / max(np.linalg.norm(aligned.points), 1e-12)
        print(f"[Ttr check] rel_err={rel_err:.3e}")

    return aligned, Ttr


def align_mesh(mesh: pv.PolyData, *, method: str = "matlab"):
    if method != "matlab":
        raise ValueError(method)
    return align_mesh_matlab_mode(mesh)
def matlab_align_inertia_to_uzy(Tia: np.ndarray, Tuzy: np.ndarray) -> np.ndarray:
    # MATLAB: DT = inv(Tia) - inv(Tuzy)
    DT = np.linalg.inv(Tia) - np.linalg.inv(Tuzy)

    if (np.linalg.norm(DT[:, 0]) > 1.0) and (np.linalg.norm(DT[:, 1]) > 1.0):
        # MATLAB: RTia = RZ_PI * Tia
        return RZ_PI @ Tia

    return Tia

def ult2_pose_flip_after_invtr(
    points: np.ndarray,
    Tr: np.ndarray,
    *,
    debug: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    שלב C נאמן למטלב:
    1) points = points @ inv(Tr).T
    2) midz = (minZ+maxZ)/2
    3) אם midz<0 → points = points @ RX_PI ; T = RX_PI @ inv(Tr)
    מחזיר: (points_out, Tuzy_only)
    כאשר תמיד מתקיים: points_out == P0 @ Tuzy_only.T
    """
    invTr = np.linalg.inv(Tr)
    pts = points @ invTr.T

    midz = 0.5 * (float(pts[:, 2].min()) + float(pts[:, 2].max()))
    flipped = False

    Tuzy_only = invTr
    if midz < 0.0:
        pts = pts @ RX_PI
        Tuzy_only = RX_PI @ invTr
        flipped = True

    if debug:
        print(f"[Ult2 early] midz={midz:.6g} flipped={flipped}")

    return pts, Tuzy_only
import numpy as np

def norm_inertia_posing_for_gui_like_matlab(M: np.ndarray) -> np.ndarray:
    """
    Faithful port of MATLAB NormInertiaPosing_for_GUI.m

    MATLAB:
      [V,D]=eig(M)
      D=abs(D)
      [maxD,colmax]=max(max(D))
      [minD,colmin]=min(max(D))
      zax=V(:,colmin); xax=V(:,colmax)
      tyax=cross(zax,xax)
      colav = the remaining column
      if any(abs(V(:,colav)-tyax)>8*eps) -> yax=-V(:,colav) else yax=V(:,colav)
      Ttr=[xax yax zax]
    """
    # [V,D]=eig(M)
    vals, vecs = np.linalg.eig(M)       # vecs columns like MATLAB V
    vals = np.abs(vals)                 # D=abs(D) but we only need diag values

    # MATLAB uses indices 1..3; Python uses 0..2
    colmax = int(np.argmax(vals))
    colmin = int(np.argmin(vals))

    zax = vecs[:, colmin].real
    xax = vecs[:, colmax].real
    tyax = np.cross(zax, xax)

    # MATLAB colav logic = "the remaining index"
    remaining = ({0, 1, 2} - {colmin, colmax})
    colav = int(next(iter(remaining)))
    v_av = vecs[:, colav].real

    eps8 = 8.0 * np.finfo(float).eps

    # MATLAB: if any(abs(V(:,colav)-tyax)>8*eps) then flip sign
    if np.any(np.abs(v_av - tyax) > eps8):
        yax = -v_av
        # MATLAB had a second check; we keep it (no error raised, just optional debug)
        # if np.any(np.abs(yax - tyax) > eps8): pass
    else:
        yax = v_av

    Ttr = np.column_stack([xax, yax, zax])
    return Ttr
def ult3_pose_for_gui_like_matlab(vcm_points: np.ndarray, Tr: np.ndarray) -> np.ndarray:
    """
    Faithful port of Ult3Pose_for_GUI:
      vct = inv(Tr)*vcm'
      midz = (maxZ+minZ)/2
      if midz < 0: InvTrr = RX_PI * inv(Tr) else InvTrr = inv(Tr)
    Returns InvTrr (3x3).
    """
    InvTr = np.linalg.inv(Tr)
    vct = (InvTr @ vcm_points.T).T
    midz = 0.5 * (float(vct[:, 2].min()) + float(vct[:, 2].max()))
    if midz < 0.0:
        return RX_PI @ InvTr
    return InvTr
