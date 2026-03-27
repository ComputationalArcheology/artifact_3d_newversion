# -*- coding: utf-8 -*-
# src/artifact_app/gui/manual_measurements_window.py
from __future__ import annotations
from artifact_app.viewer.views_spec import get_views_spec
from artifact_app.viewer.main_view import set_view_azel

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pyvista as pv

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QMessageBox
)

try:
    from pyvistaqt import QtInteractor
except Exception:
    QtInteractor = None


@dataclass
class MeasureResult:
    A: np.ndarray
    B: np.ndarray
    distance_2d: float
    distance_3d: float
    z_angle_2d_rad: float
    z_angle_3d_rad: float


class ManualMeasurementsWindow(QMainWindow):
    """
    חלון מדידות ידניות:
    - סיבוב חופשי עם העכבר
    - בחירת שתי נקודות (A,B)
    - ציור קו מדידה + קו ייחוס מקווקו + קשת זווית
    - טקסט 2D/3D + שמירה לקובץ txt
    """

    def __init__(
        self,
        mesh: pv.PolyData,
        *,
        path_name: str = "",
        object_name: str = "object",
        postype: str = "inertia",  # "manual_pos" / "uzy" / "inertia"
        parent=None,
    ):
        super().__init__(parent)

        if QtInteractor is None:
            raise RuntimeError("pyvistaqt is not available. Install pyvistaqt to use QtInteractor.")

        self.setWindowTitle("Manual Measurements")
        self.resize(1100, 800)

        self.mesh = pv.PolyData(mesh).copy()
        self.path_name = path_name or ""
        self.object_name = object_name or "object"
        self.postype = postype

        self._A: Optional[np.ndarray] = None
        self._B: Optional[np.ndarray] = None
        self._res: Optional[MeasureResult] = None

        self._measure_mode: bool = False
        self._angle_visible: bool = True

        # actors
        self._actor_mesh = None
        self._actor_A = None
        self._actor_B = None
        self._actor_dis = None
        self._actor_ref = None
        self._actor_arc = None

        # ---------- UI ----------
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.lbl_title = QLabel("", central)
        self.lbl_title.setAlignment(Qt.AlignCenter)
        self.lbl_title.setStyleSheet("font-weight:bold; font-size:14px;")
        root.addWidget(self.lbl_title)

        self.lbl_sub = QLabel("", central)
        self.lbl_sub.setAlignment(Qt.AlignCenter)
        self.lbl_sub.setStyleSheet("font-size:12px; color:#000;")
        root.addWidget(self.lbl_sub)

        self.plot = QtInteractor(central)
        self.plot.setFocusPolicy(Qt.StrongFocus)
        self.plot.setFocus()
        root.addWidget(self.plot, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        root.addLayout(btn_row)

        self.btn_restore = QPushButton("Restore view (90,0)", central)
        self.btn_measure = QPushButton("Measure (pick A ואז B)", central)
        self.btn_toggle_angle = QPushButton("Hide angle with Z", central)
        self.btn_save = QPushButton("Save data (.txt)", central)

        btn_row.addWidget(self.btn_restore)
        btn_row.addWidget(self.btn_measure)
        btn_row.addWidget(self.btn_toggle_angle)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_save)

        self.btn_restore.clicked.connect(self._on_restore_view)
        self.btn_measure.clicked.connect(self._on_measure_clicked)
        self.btn_toggle_angle.clicked.connect(self._on_toggle_angle)
        self.btn_save.clicked.connect(self._on_save)

        # ---------- Plot init ----------
        self._init_scene()

    # ---------------- scene ----------------
    def _init_scene(self) -> None:
        pl = self.plot
        pl.set_background("white")
        pl.enable_parallel_projection()

        mesh_draw = self.mesh
        try:
            mesh_draw = mesh_draw.compute_normals(
                point_normals=True,
                cell_normals=False,
                splitting=False,
                auto_orient_normals=True,
                inplace=False,
            )
        except Exception:
            pass

        self._actor_mesh = pl.add_mesh(
            mesh_draw,
            color="white",
            smooth_shading=True,
            ambient=0.18,
            diffuse=0.78,
            specular=0.20,
            specular_power=20,
            pickable=True,
        )

        # תאורה (דומה למטלב)
        try:
            pl.add_light(pv.Light(position=(0, 0, -1), color=(0.7, 0.5, 0.3)))
            pl.add_light(pv.Light(position=(-1, 0, 1), color=(1, 1, 1)))
            pl.add_light(pv.Light(position=(1, 0, 1), color=(1, 1, 1)))
        except Exception:
            pass

        self._update_titles()
        self._on_restore_view()

    def _update_titles(self) -> None:
        pos_name = {
            "manual_pos": " - Manual Positioning",
            "uzy": " - Normal (Uzy) Positioning",
        }.get(self.postype, " - Second Moment (Inertia) Positioning")

        self.lbl_title.setText(f"{self.object_name}{pos_name}")

    # ---------------- view ----------------
    def _on_restore_view(self) -> None:
        """
        Restore ל-MC לפי views_spec (ה"MC האמיתי" של המערכת).
        """
        pl = self.plot

        views = get_views_spec()
        v = views.get("MC", {"az": 0.0, "el": 0.0, "roll": 0.0})
        az = float(v.get("az", 0.0))
        el = float(v.get("el", 0.0))
        roll = float(v.get("roll", 0.0))

        c = np.asarray(self.mesh.center, float)
        b = self.mesh.bounds
        diag = float(max(b[1] - b[0], b[3] - b[2], b[5] - b[4], 1e-6))
        radius = 0.5 * diag
        r_used = max(1e-6, radius * 1.9)  # dist_scale

        pl.enable_parallel_projection()

        set_view_azel(
            pl,
            az=az,
            el=el,
            center=c,
            radius=r_used,
            ortho=True,
            margin=1.0,
            bounds=None,
        )

        if roll:
            try:
                pl.camera.Roll(float(roll))
            except Exception:
                pass

        try:
            pl.renderer.reset_camera_clipping_range()
        except Exception:
            pass

        pl.render()
        self._set_info("Rotate freely עם העכבר. למדידה לחץ Measure.")
        self._disable_picking()

    # ---------------- measure flow ----------------
    def _on_measure_clicked(self) -> None:
        if self._measure_mode:
            self._measure_mode = False
            self._disable_picking()
            self._set_info("Measure canceled.")
            return

        self._measure_mode = True
        self._clear_measurement()
        self._A = None
        self._B = None
        self._res = None

        self._set_info("בחר נקודת התחלה A על האובייקט.")
        self._enable_picking()

    def _enable_picking(self) -> None:
        pl = self.plot

        try:
            pl.setFocus()
        except Exception:
            pass

        try:
            pl.disable_picking()
        except Exception:
            pass

        def _cb(*args, **kwargs):
            point = None

            for cand in args[:2]:
                try:
                    p = np.asarray(cand, float).reshape(3)
                    if np.isfinite(p).all():
                        point = p
                        break
                except Exception:
                    pass

            if point is None:
                try:
                    p = np.asarray(pl.picked_point, float).reshape(3)
                    if np.isfinite(p).all():
                        point = p
                except Exception:
                    point = None

            if point is None:
                return

            self._on_pick_point(point)

        try:
            pl.enable_surface_point_picking(
                callback=_cb,
                show_message=False,
                show_point=False,
                left_clicking=True,
            )
        except Exception:
            pl.enable_point_picking(
                callback=_cb,
                show_message=False,
                show_point=False,
                left_clicking=True,
            )

    def _disable_picking(self) -> None:
        pl = self.plot
        try:
            pl.disable_picking()
        except Exception:
            pass

    def _on_pick_point(self, point) -> None:
        if not self._measure_mode:
            return

        p = np.asarray(point, float).reshape(3)

        if self._A is None:
            self._A = p
            self._draw_marker("A", p)
            self._set_info("בחר נקודת סוף B על האובייקט.")
            return

        if self._B is None:
            if np.allclose(p, self._A):
                return
            self._B = p
            self._draw_marker("B", p)

            self._res = self._compute_result(self._A, self._B)
            self._draw_measurement_overlay(self._res)

            self._measure_mode = False
            self._disable_picking()
            self._update_result_text(self._res)
            self._set_info("מדידה הושלמה. אפשר Save / Hide angle / Measure מחדש.")

    # ---------------- computations ----------------
    def _compute_result(self, A: np.ndarray, B: np.ndarray) -> MeasureResult:
        A = np.asarray(A, float).reshape(3)
        B = np.asarray(B, float).reshape(3)

        # 2D "MATLAB-like" initial calc (will be overwritten visually in overlay)
        if A[1] <= B[1]:
            a, b = A, B
        else:
            a, b = B, A

        dy2 = float(b[1] - a[1])
        dz2 = float(b[2] - a[2])
        dist2 = float(np.sqrt(dy2 * dy2 + dz2 * dz2))
        z_angle_2d = float(np.arcsin(dy2 / dist2)) if dist2 > 1e-12 else 0.0

        # 3D (true)
        dx = float(B[0] - A[0])
        dy = float(B[1] - A[1])
        dz = float(B[2] - A[2])
        dist3 = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        num = float(np.sqrt(dx * dx + dy * dy))
        z_angle_3d = float(np.arcsin(num / dist3)) if dist3 > 1e-12 else 0.0

        return MeasureResult(
            A=A,
            B=B,
            distance_2d=dist2,
            distance_3d=dist3,
            z_angle_2d_rad=z_angle_2d,
            z_angle_3d_rad=z_angle_3d,
        )

    # ---------------- drawing ----------------
    def _clear_measurement(self) -> None:
        pl = self.plot
        for a in (self._actor_A, self._actor_B, self._actor_dis, self._actor_ref, self._actor_arc):
            if a is not None:
                try:
                    pl.remove_actor(a)
                except Exception:
                    pass
        self._actor_A = self._actor_B = None
        self._actor_dis = self._actor_ref = self._actor_arc = None
        pl.render()

    def _overlay_plane_params(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        pl = self.plot
        cam = pl.camera

        dop = np.asarray(cam.GetDirectionOfProjection(), float)
        dop /= (np.linalg.norm(dop) + 1e-12)

        cam_pos = np.asarray(cam.GetPosition(), float)

        bnd = self.mesh.bounds
        diag = float(max(bnd[1] - bnd[0], bnd[3] - bnd[2], bnd[5] - bnd[4], 1e-6))
        eps = 0.002 * diag

        pts = np.asarray(self.mesh.points, float)
        depths = (pts - cam_pos) @ dop
        depth_plane = float(np.min(depths)) + eps

        return cam_pos, dop, depth_plane, diag

    def _project_to_overlay_plane(self, P: np.ndarray) -> tuple[np.ndarray, float]:
        cam_pos, dop, depth_plane, diag = self._overlay_plane_params()
        P = np.asarray(P, float).reshape(3)
        depth_P = float(np.dot(P - cam_pos, dop))
        Pp = P + (depth_plane - depth_P) * dop
        return Pp, diag

    def _draw_marker(self, which: str, p: np.ndarray) -> None:
        pl = self.plot

        Pp, diag = self._project_to_overlay_plane(p)
        r = 0.010 * diag

        sph = pv.Sphere(
            radius=r,
            center=tuple(Pp),
            theta_resolution=24,
            phi_resolution=24,
        )

        actor = pl.add_mesh(
            sph,
            color="red",
            smooth_shading=False,
            ambient=1.0,
            diffuse=0.0,
            specular=0.0,
            pickable=False,
        )

        if which == "A":
            if self._actor_A is not None:
                try:
                    pl.remove_actor(self._actor_A)
                except Exception:
                    pass
            self._actor_A = actor
        else:
            if self._actor_B is not None:
                try:
                    pl.remove_actor(self._actor_B)
                except Exception:
                    pass
            self._actor_B = actor

        try:
            pl.renderer.reset_camera_clipping_range()
        except Exception:
            pass

        pl.render()

    def _draw_measurement_overlay(self, res: MeasureResult) -> None:
        pl = self.plot
        cam = pl.camera

        A = res.A
        B = res.B

        # --- camera direction (unit) ---
        dop = np.asarray(cam.GetDirectionOfProjection(), float)
        dop_norm = float(np.linalg.norm(dop))
        if dop_norm < 1e-12:
            dop = np.array([1.0, 0.0, 0.0], float)
        else:
            dop /= dop_norm

        cam_pos = np.asarray(cam.GetPosition(), float)

        # --- choose a "front" plane relative to camera: closest mesh depth + eps ---
        bnd = self.mesh.bounds
        diag = float(max(bnd[1] - bnd[0], bnd[3] - bnd[2], bnd[5] - bnd[4], 1e-6))
        eps = 0.002 * diag

        pts = np.asarray(self.mesh.points, float)
        depths = (pts - cam_pos) @ dop
        depth_plane = float(np.min(depths)) + eps

        def to_overlay_plane(P: np.ndarray) -> np.ndarray:
            P = np.asarray(P, float).reshape(3)
            depth_P = float(np.dot(P - cam_pos, dop))
            return P + (depth_plane - depth_P) * dop

        def _dashed_polyline(p0: np.ndarray, p1: np.ndarray, *, dash=0.06, gap=0.04, nmax=300) -> pv.PolyData:
            p0 = np.asarray(p0, float).reshape(3)
            p1 = np.asarray(p1, float).reshape(3)
            v = p1 - p0
            L = float(np.linalg.norm(v))
            if L < 1e-12:
                return pv.PolyData()

            u = v / L
            dash_len = dash * L
            gap_len = gap * L

            pts_out = []
            lines = []
            idx = 0
            tcur = 0.0
            k = 0
            while tcur < L and k < nmax:
                t0 = tcur
                t1 = min(L, tcur + dash_len)
                P0 = p0 + t0 * u
                P1 = p0 + t1 * u
                pts_out.append(P0)
                pts_out.append(P1)
                lines.extend([2, idx, idx + 1])
                idx += 2
                tcur = t1 + gap_len
                k += 1

            poly = pv.PolyData(np.array(pts_out, float))
            poly.lines = np.array(lines, np.int64)
            return poly

        # z range (world)
        z0 = float(bnd[4])
        zf = float(bnd[5])

        # order a,b by Y (MATLAB style)
        if A[1] < B[1]:
            a, b = A, B
        else:
            a, b = B, A

        # ---------- dis_line ----------
        a_p = to_overlay_plane(a)
        b_p = to_overlay_plane(b)

        dis_pts = np.vstack([a_p, b_p])
        dis_line = pv.lines_from_points(dis_pts, close=False)
        self._actor_dis = pl.add_mesh(
            dis_line,
            color="black",
            line_width=3,
            pickable=False,
            render_lines_as_tubes=True,
        )

        # ---------- visual 2D (on overlay plane) ----------
        v = b_p - a_p
        dist2_vis = float(np.linalg.norm(v))
        if dist2_vis < 1e-12:
            pl.render()
            return
        dis_dir = v / dist2_vis

        z_ref = z0 if (b[2] < a[2]) else zf
        ref_end = to_overlay_plane(np.array([a[0], a[1], z_ref], float))

        ref_vec = ref_end - a_p
        ref_n = float(np.linalg.norm(ref_vec))
        if ref_n < 1e-12:
            pl.render()
            return
        ref_dir = ref_vec / ref_n

        # acute angle 0..90 deg
        c = float(np.clip(abs(np.dot(ref_dir, dis_dir)), -1.0, 1.0))
        theta_vis = float(np.arccos(c))  # radians

        # update res for UI
        res.distance_2d = dist2_vis
        res.z_angle_2d_rad = theta_vis

        # ---------- ref_line (dashed) ----------
        ref0 = to_overlay_plane(np.array([a[0], a[1], z0], float))
        ref1 = to_overlay_plane(np.array([a[0], a[1], zf], float))

        ref_dash = _dashed_polyline(ref0, ref1, dash=0.04, gap=0.03)
        self._actor_ref = pl.add_mesh(
            ref_dash,
            color="black",
            line_width=1,
            pickable=False,
            render_lines_as_tubes=False,
        )

        # ---------- angle arc (visual) ----------
        if self._angle_visible and theta_vis > 1e-6:
            d_world = min(dist2_vis, abs(a[2] - z_ref))
            r = 0.5 * d_world

            perp = dis_dir - float(np.dot(dis_dir, ref_dir)) * ref_dir
            perp_n = float(np.linalg.norm(perp))
            if perp_n > 1e-12:
                perp /= perp_n

                t = np.linspace(0.0, theta_vis, 31)
                arc_pts = (
                    a_p[None, :]
                    + (r * np.cos(t))[:, None] * ref_dir[None, :]
                    + (r * np.sin(t))[:, None] * perp[None, :]
                )

                arc = pv.lines_from_points(arc_pts, close=False)
                self._actor_arc = pl.add_mesh(
                    arc,
                    color="black",
                    line_width=2,
                    pickable=False,
                    render_lines_as_tubes=True,
                )

        try:
            pl.renderer.reset_camera_clipping_range()
        except Exception:
            pass

        pl.render()

    # ---------------- UI helpers ----------------
    def _update_result_text(self, res: MeasureResult) -> None:
        ang2 = float(np.degrees(res.z_angle_2d_rad))
        ang3 = float(np.degrees(res.z_angle_3d_rad))
        self.lbl_sub.setText(
            " | ".join(
                [
                    f"2D: distance={res.distance_2d:.3f} mm,  angle w/ Z={ang2:.3f}°",
                    f"3D: distance={res.distance_3d:.3f} mm,  angle w/ Z={ang3:.3f}°",
                ]
            )
        )

    def _set_info(self, text: str) -> None:
        self.statusBar().showMessage(text)

    # ---------------- toggle angle ----------------
    def _on_toggle_angle(self) -> None:
        self._angle_visible = not self._angle_visible
        self.btn_toggle_angle.setText("Hide angle with Z" if self._angle_visible else "Show angle with Z")

        if self._res is not None:
            # redraw overlay
            self._clear_measurement()
            if self._A is not None:
                self._draw_marker("A", self._A)
            if self._B is not None:
                self._draw_marker("B", self._B)
            self._draw_measurement_overlay(self._res)
            self._update_result_text(self._res)

    # ---------------- save ----------------
    def _on_save(self) -> None:
        if self._res is None:
            QMessageBox.information(self, "No data", "אין עדיין מדידה לשמירה. לחץ Measure ובחר A,B.")
            return

        default_name = f"{self.object_name} - manual measurments.txt"
        default_dir = self.path_name if self.path_name else os.path.expanduser("~")
        default_path = os.path.join(default_dir, default_name)

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save data",
            default_path,
            "Text (*.txt)",
        )
        if not path:
            return
        if not path.lower().endswith(".txt"):
            path += ".txt"

        res = self._res
        A, B = res.A, res.B

        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{np.datetime64('today')}\n")
            f.write(f"Manual measurments for  {self.object_name}\n")
            f.write(f"{self.postype}\n")
            f.write(f"Point A coordinates: [{A[0]}   {A[1]}   {A[2]}]\n")
            f.write(f"Point B coordinates: [{B[0]}   {B[1]}   {B[2]}]\n")
            f.write(f"distance between points: {res.distance_3d} mm\n")
            f.write(f"Angle with Z axis: {np.degrees(res.z_angle_3d_rad)} deg\n")
            f.write("\n%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n")

        QMessageBox.information(self, "Saved", f"נשמר:\n{path}")
