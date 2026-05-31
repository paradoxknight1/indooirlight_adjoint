#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Complex factory radiosity optimisation with multiscale spherical occluders.

This version removes lamp activation completely.

Main features
-------------
1. Factory shell:
   - rectangular floor
   - rectangular side/end walls
   - semi-cylindrical roof

2. Occlusion:
   - cylindrical tanks / columns
   - rectangular machines / racks / conveyor
   - perforated table board
   - overhead pipes
   - all occluders are represented by <= 100 multiscale spheres

3. Lamps:
   - fixed number of lamps: 30
   - fixed lamp intensity
   - no activation gate
   - no lamp-count optimisation
   - only x-y positions are optimised
   - z follows the semi-cylindrical roof underside

4. Objective:
   - floor radiosity uniformity
   - minimum floor radiosity constraint via soft penalty
   - mild position regularisation and separation regularisation

This script does not use automatic differentiation for the RHS gradient.
It computes the analytic Jacobian-transpose-vector product:

    (db/dp)^T lambda

directly.

Run
---
    python factory_analytic_jt_lambda_30lamps_no_activation.py
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from matplotlib.ticker import AutoMinorLocator


# ============================================================
# 0. Configuration
# ============================================================

OUT_DIR = Path("results_factory_analytic_30lamps_no_activation")
OUT_DIR.mkdir(exist_ok=True)

jax.config.update("jax_enable_x64", False)

# -----------------------------
# Factory geometry
# -----------------------------
FACTORY_LENGTH = np.float32(18.0)
FACTORY_WIDTH = np.float32(10.0)
SIDE_WALL_HEIGHT = np.float32(5.0)
ROOF_RADIUS = np.float32(FACTORY_WIDTH / 2.0)
ROOF_CENTER_Z = SIDE_WALL_HEIGHT
ROOF_PEAK_Z = SIDE_WALL_HEIGHT + ROOF_RADIUS

# Mesh resolution.
NX_FLOOR = 22
NY_FLOOR = 12
NZ_SIDE = 8
N_THETA_ROOF = 12
N_X_ROOF = 22
N_END_RADIAL = 6
N_END_THETA = 12

# -----------------------------
# Fixed lamps: no activation
# -----------------------------
N_LAMPS = 30
LAMP_INTENSITY_FIXED = np.float32(1.0)
LAMP_HANG_OFFSET = np.float32(0.45)
LAMP_Y_MARGIN = np.float32(0.65)
LAMP_X_MARGIN = np.float32(0.85)

# -----------------------------
# Objective
# -----------------------------
TARGET_MIN_RADIOSITY = np.float32(0.035)

UNIFORMITY_WEIGHT = np.float32(1.00)
POINTWISE_LOW_WEIGHT = np.float32(15.0)
SMOOTH_MIN_WEIGHT = np.float32(25.0)
SMOOTH_MIN_TAU = np.float32(0.020)

# No active-count penalty in this version.
LAMP_MOTION_REG = np.float32(7.0e-4)
LAMP_SEPARATION_REG = np.float32(3.0e-3)
MIN_LAMP_DISTANCE = np.float32(0.90)
WALL_PENALTY_COEFF = np.float32(5.0e-3)

# Optimisation.
N_STEPS = 360
LEARNING_RATE = np.float32(0.035)
PRINT_EVERY = 20

# Chunk sizes for analytic RHS and analytic J^T lambda.
PATCH_CHUNK_SIZE = 128
SPHERE_CHUNK_SIZE = 32

# Smooth functions.
EPS_COS = np.float32(1.0e-2)

# Soft visibility.
EPS_VISIBILITY = np.float32(0.065)
SOFTMIN_OCC_TAU = np.float32(0.060)

USE_PATCH_TO_PATCH_OCCLUSION = False


# ============================================================
# 1. Smooth helper functions
# ============================================================

def softplus(x: jnp.ndarray, eps: float = 1.0e-2) -> jnp.ndarray:
    return eps * jnp.logaddexp(0.0, x / eps)


def safe_norm(x: jnp.ndarray, axis: int = -1, eps: float = 1.0e-12) -> jnp.ndarray:
    return jnp.sqrt(jnp.sum(x * x, axis=axis) + eps)


def softplus_np(x: np.ndarray, eps: float = 1.0e-2) -> np.ndarray:
    return eps * np.logaddexp(0.0, x / eps)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


# ============================================================
# 2. Triangle mesh utilities
# ============================================================

def add_triangle(vertices: list, triangles: list, tags: list, p0, p1, p2, tag: str) -> None:
    base = len(vertices)
    vertices.extend([
        np.asarray(p0, dtype=np.float32),
        np.asarray(p1, dtype=np.float32),
        np.asarray(p2, dtype=np.float32),
    ])
    triangles.append([base, base + 1, base + 2])
    tags.append(tag)


def add_quad(vertices: list, triangles: list, tags: list, p00, p10, p11, p01, tag: str) -> None:
    add_triangle(vertices, triangles, tags, p00, p10, p11, tag)
    add_triangle(vertices, triangles, tags, p00, p11, p01, tag)


def triangle_geometry(
    vertices: np.ndarray,
    triangles: np.ndarray,
    reference_point: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]

    cross = np.cross(v1 - v0, v2 - v0)
    double_area = np.linalg.norm(cross, axis=1)
    area = 0.5 * double_area
    normals = cross / (double_area[:, None] + 1.0e-12)
    centers = (v0 + v1 + v2) / 3.0

    to_ref = reference_point[None, :] - centers
    flip = np.sum(normals * to_ref, axis=1) < 0.0
    normals[flip] *= -1.0

    return centers.astype(np.float32), normals.astype(np.float32), area.astype(np.float32)


# ============================================================
# 3. Factory shell mesh
# ============================================================

def roof_z_from_y_np(y: np.ndarray | float) -> np.ndarray | float:
    y_arr = np.asarray(y, dtype=np.float32)
    inside = np.maximum(float(ROOF_RADIUS) ** 2 - y_arr * y_arr, 1.0e-8)
    return float(ROOF_CENTER_Z) + np.sqrt(inside)


def create_factory_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices: list = []
    triangles: list = []
    tags: list[str] = []

    L = float(FACTORY_LENGTH)
    W = float(FACTORY_WIDTH)
    Hs = float(SIDE_WALL_HEIGHT)
    Rr = float(ROOF_RADIUS)

    x_values = np.linspace(-L / 2.0, L / 2.0, NX_FLOOR + 1, dtype=np.float32)
    y_values = np.linspace(-W / 2.0, W / 2.0, NY_FLOOR + 1, dtype=np.float32)

    # Floor.
    for i in range(NX_FLOOR):
        for j in range(NY_FLOOR):
            x0, x1 = x_values[i], x_values[i + 1]
            y0, y1 = y_values[j], y_values[j + 1]
            add_quad(
                vertices, triangles, tags,
                [x0, y0, 0.0],
                [x1, y0, 0.0],
                [x1, y1, 0.0],
                [x0, y1, 0.0],
                "floor",
            )

    z_values = np.linspace(0.0, Hs, NZ_SIDE + 1, dtype=np.float32)

    # Long side walls y = +/- W/2.
    for side_y in [-W / 2.0, W / 2.0]:
        for i in range(NX_FLOOR):
            for k in range(NZ_SIDE):
                x0, x1 = x_values[i], x_values[i + 1]
                z0, z1 = z_values[k], z_values[k + 1]
                add_quad(
                    vertices, triangles, tags,
                    [x0, side_y, z0],
                    [x1, side_y, z0],
                    [x1, side_y, z1],
                    [x0, side_y, z1],
                    "side_wall",
                )

    # End rectangular walls x = +/- L/2.
    for end_x in [-L / 2.0, L / 2.0]:
        for j in range(NY_FLOOR):
            for k in range(NZ_SIDE):
                y0, y1 = y_values[j], y_values[j + 1]
                z0, z1 = z_values[k], z_values[k + 1]
                add_quad(
                    vertices, triangles, tags,
                    [end_x, y0, z0],
                    [end_x, y1, z0],
                    [end_x, y1, z1],
                    [end_x, y0, z1],
                    "end_wall",
                )

    # Semi-cylindrical roof.
    theta_values = np.linspace(np.pi, 0.0, N_THETA_ROOF + 1, dtype=np.float32)
    x_roof_values = np.linspace(-L / 2.0, L / 2.0, N_X_ROOF + 1, dtype=np.float32)

    for i in range(N_X_ROOF):
        x0, x1 = x_roof_values[i], x_roof_values[i + 1]
        for j in range(N_THETA_ROOF):
            th0, th1 = theta_values[j], theta_values[j + 1]
            y0 = Rr * np.cos(th0)
            z0 = Hs + Rr * np.sin(th0)
            y1 = Rr * np.cos(th1)
            z1 = Hs + Rr * np.sin(th1)

            add_quad(
                vertices, triangles, tags,
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z1],
                [x0, y1, z1],
                "semi_cyl_roof",
            )

    # Semi-disk roof end caps.
    radial_values = np.linspace(0.0, Rr, N_END_RADIAL + 1, dtype=np.float32)
    for end_x in [-L / 2.0, L / 2.0]:
        for ir in range(N_END_RADIAL):
            r0, r1 = radial_values[ir], radial_values[ir + 1]
            for jt in range(N_END_THETA):
                th0 = np.pi - jt * np.pi / N_END_THETA
                th1 = np.pi - (jt + 1) * np.pi / N_END_THETA

                if ir == 0:
                    add_triangle(
                        vertices, triangles, tags,
                        [end_x, 0.0, Hs],
                        [end_x, r1 * np.cos(th0), Hs + r1 * np.sin(th0)],
                        [end_x, r1 * np.cos(th1), Hs + r1 * np.sin(th1)],
                        "roof_end_cap",
                    )
                else:
                    add_quad(
                        vertices, triangles, tags,
                        [end_x, r0 * np.cos(th0), Hs + r0 * np.sin(th0)],
                        [end_x, r1 * np.cos(th0), Hs + r1 * np.sin(th0)],
                        [end_x, r1 * np.cos(th1), Hs + r1 * np.sin(th1)],
                        [end_x, r0 * np.cos(th1), Hs + r0 * np.sin(th1)],
                        "roof_end_cap",
                    )

    return (
        np.asarray(vertices, dtype=np.float32),
        np.asarray(triangles, dtype=np.int32),
        np.asarray(tags, dtype=object),
    )


# ============================================================
# 4. Multiscale sphere occluders, <= 100 spheres
# ============================================================

def append_sphere(
    centers: list,
    radii: list,
    names: list,
    center,
    radius: float,
    name: str,
) -> None:
    centers.append(np.asarray(center, dtype=np.float32))
    radii.append(np.float32(radius))
    names.append(name)


def build_factory_occluder_spheres() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers: list = []
    radii: list = []
    names: list[str] = []

    def add_chain(start, end, radius, n, name):
        start_np = np.asarray(start, dtype=np.float32)
        end_np = np.asarray(end, dtype=np.float32)
        for s in np.linspace(0.0, 1.0, int(n), dtype=np.float32):
            p = (1.0 - s) * start_np + s * end_np
            append_sphere(centers, radii, names, p, radius, name)

    def add_vertical_chain(x, y, z0, z1, radius, n, name):
        add_chain((x, y, z0), (x, y, z1), radius, n, name)

    def add_box_multiscale(box_min, box_max, name, n_long=3):
        bmin = np.asarray(box_min, dtype=np.float32)
        bmax = np.asarray(box_max, dtype=np.float32)
        center = 0.5 * (bmin + bmax)
        size = bmax - bmin

        major_axis = int(np.argmax(size))
        half_minor = 0.5 * np.delete(size, major_axis)
        radius = 0.62 * float(np.linalg.norm(half_minor))

        start = center.copy()
        end = center.copy()
        start[major_axis] = bmin[major_axis] + radius * 0.50
        end[major_axis] = bmax[major_axis] - radius * 0.50
        add_chain(start, end, radius, n_long, name)

    # 1. Large cylindrical tanks: 8 spheres.
    add_vertical_chain(-5.7, -2.8, 0.55, 3.95, 0.78, 4, "vertical_cylindrical_tank_A")
    add_vertical_chain(-5.7,  2.8, 0.55, 3.95, 0.78, 4, "vertical_cylindrical_tank_B")

    # 2. Structural round columns: 24 spheres.
    for x in [-7.5, -2.5, 2.5, 7.5]:
        for y in [-4.15, 4.15]:
            add_vertical_chain(x, y, 0.65, 4.35, 0.27, 3, "round_steel_column")

    # 3. Rectangular machines/racks: 9 spheres.
    add_box_multiscale((-2.6, -4.1, 0.00), ( 1.2, -2.65, 1.75), "rectangular_machine_block_A", 3)
    add_box_multiscale(( 2.8, -4.0, 0.00), ( 6.4, -2.55, 1.55), "rectangular_machine_block_B", 3)
    add_box_multiscale((-1.4,  2.45, 0.00), ( 2.5,  3.95, 2.10), "storage_rack_box", 3)

    # 4. Long conveyor: 7 spheres.
    add_chain((-6.1, 0.0, 1.00), (6.1, 0.0, 1.00), 0.58, 7, "long_rectangular_conveyor")

    # 5. Perforated table: 24 spheres.
    table_center = np.array([4.4, 2.0, 1.05], dtype=np.float32)
    table_size = np.array([3.3, 1.65, 0.18], dtype=np.float32)
    hx, hy, _ = 0.5 * table_size

    for sx in [-1.0, 1.0]:
        for sy in [-1.0, 1.0]:
            append_sphere(
                centers, radii, names,
                table_center + np.array([sx * 0.62 * hx, sy * 0.55 * hy, 0.0], dtype=np.float32),
                0.48,
                "perforated_table_board_coarse",
            )

    hole_centers = [
        (-0.95, -0.45), (0.00, -0.45), (0.95, -0.45),
        (-0.95,  0.45), (0.00,  0.45), (0.95,  0.45),
    ]
    for hx_local, hy_local in hole_centers:
        for sx in [-1.0, 1.0]:
            append_sphere(
                centers, radii, names,
                table_center + np.array([hx_local + sx * 0.25, hy_local, 0.02], dtype=np.float32),
                0.13,
                "perforated_table_hole_rim",
            )

    for dx in [-1.45, 1.45]:
        for dy in [-0.72, 0.72]:
            add_vertical_chain(
                table_center[0] + dx,
                table_center[1] + dy,
                0.25,
                0.95,
                0.12,
                2,
                "perforated_table_leg",
            )

    # 6. Overhead pipes: 22 spheres.
    add_chain((-8.2, 0.0, 4.65), (8.2, 0.0, 4.65), 0.20, 14, "overhead_pipe_x")
    add_chain((-3.0, -4.2, 4.35), (-3.0, 4.2, 4.35), 0.17, 8, "overhead_pipe_y")

    sphere_centers = np.asarray(centers, dtype=np.float32)
    sphere_radii = np.asarray(radii, dtype=np.float32)
    sphere_names = np.asarray(names, dtype=object)

    if len(sphere_centers) > 100:
        raise RuntimeError(f"Too many occluder spheres: {len(sphere_centers)} > 100")

    print("Reduced multiscale occluder model:")
    print(f"  total spheres = {len(sphere_centers)} / 100")
    unique_names, counts = np.unique(sphere_names.astype(str), return_counts=True)
    for name, count in zip(unique_names, counts):
        print(f"  {name:36s}: {int(count):3d}")

    return sphere_centers, sphere_radii, sphere_names


# ============================================================
# 5. Fixed 30-lamp layout and parameter transform
# ============================================================

def make_initial_lamp_grid() -> np.ndarray:
    """
    30 fixed-count lamps arranged as a 6 x 5 grid.
    """
    nx, ny = 6, 5
    xs = np.linspace(
        -float(FACTORY_LENGTH) / 2.0 + float(LAMP_X_MARGIN),
         float(FACTORY_LENGTH) / 2.0 - float(LAMP_X_MARGIN),
        nx,
        dtype=np.float32,
    )
    ys = np.linspace(
        -float(FACTORY_WIDTH) / 2.0 + float(LAMP_Y_MARGIN),
         float(FACTORY_WIDTH) / 2.0 - float(LAMP_Y_MARGIN),
        ny,
        dtype=np.float32,
    )

    pts = []
    for y in ys:
        for x in xs:
            z = roof_z_from_y_np(y) - float(LAMP_HANG_OFFSET)
            pts.append([x, y, z])
    return np.asarray(pts, dtype=np.float32)


INIT_LAMP_POSITIONS = make_initial_lamp_grid()


def roof_z_and_dzdy_np(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_clip = np.clip(
        y,
        -0.5 * float(FACTORY_WIDTH) + float(LAMP_Y_MARGIN),
         0.5 * float(FACTORY_WIDTH) - float(LAMP_Y_MARGIN),
    )
    inside = np.maximum(float(ROOF_RADIUS) ** 2 - y_clip * y_clip, 1.0e-8)
    root = np.sqrt(inside)
    z = float(ROOF_CENTER_Z) + root - float(LAMP_HANG_OFFSET)
    dzdy = -y_clip / root
    return z.astype(np.float32), dzdy.astype(np.float32)


def xy_params_to_lamps_np(xy_params_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xy = xy_params_np.reshape((N_LAMPS, 2)).astype(np.float32)
    z, dzdy = roof_z_and_dzdy_np(xy[:, 1])
    lamps = np.column_stack([xy[:, 0], xy[:, 1], z]).astype(np.float32)
    return lamps, dzdy.astype(np.float32)


def project_xy_to_factory(xy_params_np: np.ndarray) -> np.ndarray:
    xy = xy_params_np.reshape((N_LAMPS, 2)).copy().astype(np.float32)

    xy[:, 0] = np.clip(
        xy[:, 0],
        -float(FACTORY_LENGTH) / 2.0 + float(LAMP_X_MARGIN),
         float(FACTORY_LENGTH) / 2.0 - float(LAMP_X_MARGIN),
    )
    xy[:, 1] = np.clip(
        xy[:, 1],
        -float(FACTORY_WIDTH) / 2.0 + float(LAMP_Y_MARGIN),
         float(FACTORY_WIDTH) / 2.0 - float(LAMP_Y_MARGIN),
    )

    return xy.reshape(-1).astype(np.float32)


def make_initial_params() -> np.ndarray:
    return project_xy_to_factory(INIT_LAMP_POSITIONS[:, :2].reshape(-1).astype(np.float32))


# ============================================================
# 6. Analytic visibility and RHS
# ============================================================

def visibility_and_dvdp0_chunked_np(
    lamp_pos: np.ndarray,
    patch_centers: np.ndarray,
    sphere_centers: np.ndarray,
    sphere_radii: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Analytic soft-min sphere visibility and derivative with respect to lamp_pos.

    Uses chunked accumulation in the sphere dimension.
    """
    P = patch_centers.shape[0]
    tau = float(SOFTMIN_OCC_TAU)
    eps_v = float(EPS_VISIBILITY)

    p0 = lamp_pos.astype(np.float32)
    p1 = patch_centers.astype(np.float32)

    max_z = np.full(P, -np.inf, dtype=np.float32)
    sum_exp = np.zeros(P, dtype=np.float32)
    sum_exp_grad = np.zeros((P, 3), dtype=np.float32)

    v_full = p1 - p0[None, :]
    denom_full = np.sum(v_full * v_full, axis=1) + 1.0e-12

    for s0 in range(0, len(sphere_centers), SPHERE_CHUNK_SIZE):
        s1 = min(s0 + SPHERE_CHUNK_SIZE, len(sphere_centers))
        c = sphere_centers[s0:s1].astype(np.float32)
        rs = sphere_radii[s0:s1].astype(np.float32)

        v = v_full[:, None, :]
        a = c[None, :, :] - p0[None, None, :]
        denom = denom_full[:, None]

        numerator = np.sum(a * v, axis=2)
        t_raw = numerator / denom
        t = np.clip(t_raw, 0.0, 1.0).astype(np.float32)

        closest = p0[None, None, :] + t[:, :, None] * v
        u = closest - c[None, :, :]
        dist = np.sqrt(np.sum(u * u, axis=2) + 1.0e-12)
        d = dist - rs[None, :]

        uhat = u / dist[:, :, None]

        grad_numer = 2.0 * p0[None, None, :] - p1[:, None, :] - c[None, :, :]
        grad_denom = -2.0 * v
        dt_dp0 = (grad_numer * denom[:, :, None] - numerator[:, :, None] * grad_denom) / (
            denom[:, :, None] * denom[:, :, None] + 1.0e-12
        )

        uhat_dot_v = np.sum(uhat * v, axis=2)
        dd_dp0_inside = (1.0 - t)[:, :, None] * uhat + uhat_dot_v[:, :, None] * dt_dp0

        dd_dp0 = dd_dp0_inside
        dd_dp0 = np.where((t_raw <= 0.0)[:, :, None], uhat, dd_dp0)
        dd_dp0 = np.where((t_raw >= 1.0)[:, :, None], 0.0, dd_dp0)

        z = -d / tau
        chunk_max = np.max(z, axis=1)
        new_max = np.maximum(max_z, chunk_max)

        old_scale = np.exp(max_z - new_max)
        old_scale = np.where(np.isfinite(max_z), old_scale, 0.0).astype(np.float32)

        exp_scaled = np.exp(z - new_max[:, None]).astype(np.float32)
        chunk_sum = np.sum(exp_scaled, axis=1)
        chunk_grad_sum = np.sum(exp_scaled[:, :, None] * dd_dp0, axis=1)

        sum_exp = sum_exp * old_scale + chunk_sum
        sum_exp_grad = sum_exp_grad * old_scale[:, None] + chunk_grad_sum
        max_z = new_max.astype(np.float32)

    d_soft = -tau * (np.log(sum_exp + 1.0e-30) + max_z)
    ddsoft_dp0 = sum_exp_grad / (sum_exp[:, None] + 1.0e-30)

    V = sigmoid_np(d_soft / eps_v).astype(np.float32)
    dV_dp0 = ((V * (1.0 - V) / eps_v)[:, None] * ddsoft_dp0).astype(np.float32)

    return V, dV_dp0


def analytic_rhs_np(
    xy_params_np: np.ndarray,
    centers_np: np.ndarray,
    normals_np: np.ndarray,
    rho_np: np.ndarray,
    sphere_centers_np: np.ndarray,
    sphere_radii_np: np.ndarray,
) -> np.ndarray:
    lamps, _ = xy_params_to_lamps_np(xy_params_np)

    N = centers_np.shape[0]
    b = np.zeros(N, dtype=np.float32)

    for m in range(N_LAMPS):
        lamp = lamps[m]

        for p0 in range(0, N, PATCH_CHUNK_SIZE):
            p1 = min(p0 + PATCH_CHUNK_SIZE, N)

            x = centers_np[p0:p1].astype(np.float32)
            n = normals_np[p0:p1].astype(np.float32)
            rho_c = rho_np[p0:p1].astype(np.float32)

            s = lamp[None, :] - x
            r2 = np.sum(s * s, axis=1) + 1.0e-12
            r = np.sqrt(r2)
            omega = s / r[:, None]

            q = np.sum(n * omega, axis=1)
            C = softplus_np(q, float(EPS_COS))

            V, _ = visibility_and_dvdp0_chunked_np(
                lamp,
                x,
                sphere_centers_np,
                sphere_radii_np,
            )

            b[p0:p1] += (
                rho_c
                * float(LAMP_INTENSITY_FIXED)
                * C
                * V
                / r2
            ).astype(np.float32)

    return b


def analytic_rhs_jt_lambda_np(
    xy_params_np: np.ndarray,
    lam_np: np.ndarray,
    centers_np: np.ndarray,
    normals_np: np.ndarray,
    rho_np: np.ndarray,
    sphere_centers_np: np.ndarray,
    sphere_radii_np: np.ndarray,
) -> np.ndarray:
    """
    Compute (db/dxy)^T lambda analytically.

    No activation variables exist in this version.
    """
    lamps, dzdy = xy_params_to_lamps_np(xy_params_np)

    N = centers_np.shape[0]
    grad_xy = np.zeros((N_LAMPS, 2), dtype=np.float32)

    for m in range(N_LAMPS):
        lamp = lamps[m]
        grad_lamp_3d = np.zeros(3, dtype=np.float32)

        for p0 in range(0, N, PATCH_CHUNK_SIZE):
            p1 = min(p0 + PATCH_CHUNK_SIZE, N)

            x = centers_np[p0:p1].astype(np.float32)
            n = normals_np[p0:p1].astype(np.float32)
            rho_c = rho_np[p0:p1].astype(np.float32)
            lam_c = lam_np[p0:p1].astype(np.float32)

            s = lamp[None, :] - x
            r2 = np.sum(s * s, axis=1) + 1.0e-12
            r = np.sqrt(r2)
            inv_r2 = 1.0 / r2
            inv_r4 = inv_r2 * inv_r2
            omega = s / r[:, None]

            q = np.sum(n * omega, axis=1)
            C = softplus_np(q, float(EPS_COS))
            dC_dq = sigmoid_np(q / float(EPS_COS))

            dq_dlamp = (n - q[:, None] * omega) / r[:, None]
            dC_dlamp = dC_dq[:, None] * dq_dlamp

            d_inv_r2_dlamp = -2.0 * s * inv_r4[:, None]

            V, dV_dlamp = visibility_and_dvdp0_chunked_np(
                lamp,
                x,
                sphere_centers_np,
                sphere_radii_np,
            )

            base = rho_c * float(LAMP_INTENSITY_FIXED)

            db_dlamp = (
                base[:, None]
                * (
                    dC_dlamp * V[:, None] * inv_r2[:, None]
                    + C[:, None] * dV_dlamp * inv_r2[:, None]
                    + C[:, None] * V[:, None] * d_inv_r2_dlamp
                )
            )

            grad_lamp_3d += np.sum(lam_c[:, None] * db_dlamp, axis=0).astype(np.float32)

        # Chain rule because z=z(y).
        grad_xy[m, 0] += grad_lamp_3d[0]
        grad_xy[m, 1] += grad_lamp_3d[1] + grad_lamp_3d[2] * dzdy[m]

    return grad_xy.reshape(-1).astype(np.float32)


# ============================================================
# 7. Radiosity model
# ============================================================

@jax.jit
def build_form_factor_matrix_no_visibility(
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    areas: jnp.ndarray,
) -> jnp.ndarray:
    xi = centers[:, None, :]
    xj = centers[None, :, :]
    ni = normals[:, None, :]
    nj = normals[None, :, :]

    rij = xj - xi
    r = safe_norm(rij, axis=-1)
    w = rij / r[..., None]

    cos_i = jnp.maximum(0.0, jnp.sum(ni * w, axis=-1))
    cos_j = jnp.maximum(0.0, jnp.sum(nj * (-w), axis=-1))

    F = areas[None, :] * cos_i * cos_j / (jnp.pi * r * r + 1.0e-12)
    F = F.at[jnp.diag_indices(F.shape[0])].set(0.0)

    row_sum = jnp.sum(F, axis=1, keepdims=True)
    scale = jnp.where(row_sum > 0.85, 0.85 / (row_sum + 1.0e-12), 1.0)
    return F * scale


# ============================================================
# 8. Objective and regularisation
# ============================================================

def make_target_weights(centers_np: np.ndarray, tags: np.ndarray) -> np.ndarray:
    is_floor = tags == "floor"
    x = centers_np[:, 0]
    y = centers_np[:, 1]

    margin = 0.35
    inside = (
        (x > -float(FACTORY_LENGTH) / 2.0 + margin)
        & (x < float(FACTORY_LENGTH) / 2.0 - margin)
        & (y > -float(FACTORY_WIDTH) / 2.0 + margin)
        & (y < float(FACTORY_WIDTH) / 2.0 - margin)
    )

    weights = np.zeros(len(centers_np), dtype=np.float32)
    weights[is_floor & inside] = 1.0
    return weights


def objective_and_dJdB_np(
    B_np: np.ndarray,
    target_weights_np: np.ndarray,
) -> tuple[float, tuple[float, float, float, float], np.ndarray]:
    B = B_np.astype(np.float32)
    w = target_weights_np.astype(np.float32)
    wsum = float(np.sum(w) + 1.0e-12)

    mu = float(np.sum(w * B) / wsum)
    diff = B - mu
    var = float(np.sum(w * diff * diff) / wsum)
    std = float(np.sqrt(var + 1.0e-12))
    uniformity = float(var / (mu * mu + 1.0e-8))

    dmu = w / wsum
    dvar = 2.0 * w * diff / wsum
    d_uniformity = (
        dvar / (mu * mu + 1.0e-8)
        - 2.0 * var * mu / ((mu * mu + 1.0e-8) ** 2) * dmu
    )

    z_low = float(TARGET_MIN_RADIOSITY) - B
    sp_low = softplus_np(z_low, eps=0.015)
    sig_low = sigmoid_np(z_low / 0.015)
    low_pointwise = float(np.sum(w * sp_low * sp_low) / wsum)
    d_low_pointwise = w / wsum * (-2.0 * sp_low * sig_low)

    tau = float(SMOOTH_MIN_TAU)
    logw = np.log(w + 1.0e-30)
    z = logw - B / tau
    zmax = float(np.max(z))
    expz = np.exp(z - zmax)
    sum_expz = float(np.sum(expz) + 1.0e-30)
    pi = expz / sum_expz

    smooth_min = float(-tau * ((np.log(sum_expz) + zmax) - np.log(wsum)))

    z_sm = float(TARGET_MIN_RADIOSITY) - smooth_min
    sp_sm = float(softplus_np(np.asarray(z_sm, dtype=np.float32), eps=0.015))
    sig_sm = float(sigmoid_np(np.asarray(z_sm / 0.015, dtype=np.float32)))
    low_smooth_min = float(sp_sm * sp_sm)
    d_low_smooth_min = -2.0 * sp_sm * sig_sm * pi

    loss = (
        float(UNIFORMITY_WEIGHT) * uniformity
        + float(POINTWISE_LOW_WEIGHT) * low_pointwise
        + float(SMOOTH_MIN_WEIGHT) * low_smooth_min
    )

    dJdB = (
        float(UNIFORMITY_WEIGHT) * d_uniformity
        + float(POINTWISE_LOW_WEIGHT) * d_low_pointwise
        + float(SMOOTH_MIN_WEIGHT) * d_low_smooth_min
    ).astype(np.float32)

    return loss, (mu, std, smooth_min, uniformity), dJdB


def analytic_regularization_and_grad_np(
    xy_params_np: np.ndarray,
    init_xy_params_np: np.ndarray,
) -> tuple[float, np.ndarray]:
    xy = xy_params_np.reshape((N_LAMPS, 2)).astype(np.float32)
    init_xy = init_xy_params_np.reshape((N_LAMPS, 2)).astype(np.float32)

    grad_xy = np.zeros_like(xy, dtype=np.float32)

    # Motion penalty.
    motion_diff = xy - init_xy
    motion_penalty = float(LAMP_MOTION_REG) * float(np.mean(motion_diff * motion_diff))
    grad_xy += (2.0 * float(LAMP_MOTION_REG) / motion_diff.size) * motion_diff

    # Pairwise separation. No gate weighting in this version.
    sep_penalty_sum = 0.0
    sep_grad_xy = np.zeros_like(xy, dtype=np.float32)
    count = 0

    for i in range(N_LAMPS):
        for j in range(i + 1, N_LAMPS):
            rij = xy[i] - xy[j]
            dij = float(np.sqrt(np.sum(rij * rij) + 1.0e-12))
            arg = float(MIN_LAMP_DISTANCE) - dij
            sp = float(softplus_np(np.asarray(arg, dtype=np.float32), eps=0.06))
            sig = float(sigmoid_np(np.asarray(arg / 0.06, dtype=np.float32)))

            phi = sp * sp
            sep_penalty_sum += phi

            dphi_dd_factor = -2.0 * sp * sig / (dij + 1.0e-12)
            gvec = dphi_dd_factor * rij

            sep_grad_xy[i] += gvec
            sep_grad_xy[j] -= gvec
            count += 1

    sep_scale = float(LAMP_SEPARATION_REG) / max(count, 1)
    sep_penalty = sep_scale * sep_penalty_sum
    grad_xy += sep_scale * sep_grad_xy

    # Soft wall penalty.
    x = xy[:, 0]
    y = xy[:, 1]
    x_low = -0.5 * float(FACTORY_LENGTH) + float(LAMP_X_MARGIN)
    x_high = 0.5 * float(FACTORY_LENGTH) - float(LAMP_X_MARGIN)
    y_low = -0.5 * float(FACTORY_WIDTH) + float(LAMP_Y_MARGIN)
    y_high = 0.5 * float(FACTORY_WIDTH) - float(LAMP_Y_MARGIN)

    wall_terms = [
        (x_low - x, -1.0, 0),
        (x - x_high, 1.0, 0),
        (y_low - y, -1.0, 1),
        (y - y_high, 1.0, 1),
    ]

    wall_raw_sum = 0.0
    for arg, sign, comp in wall_terms:
        sp = softplus_np(arg, eps=0.05)
        sig = sigmoid_np(arg / 0.05)
        wall_raw_sum += float(np.sum(sp * sp))
        grad_xy[:, comp] += (
            float(WALL_PENALTY_COEFF)
            / N_LAMPS
            * 2.0
            * sp
            * sig
            * sign
        ).astype(np.float32)

    wall_penalty = float(WALL_PENALTY_COEFF) * wall_raw_sum / N_LAMPS

    reg = motion_penalty + sep_penalty + wall_penalty
    return float(reg), grad_xy.reshape(-1).astype(np.float32)


# ============================================================
# 9. Optimisation
# ============================================================

def optimize_xy_manual_adjoint(
    A_np: np.ndarray,
    centers_np: np.ndarray,
    normals_np: np.ndarray,
    rho_np: np.ndarray,
    sphere_centers_np: np.ndarray,
    sphere_radii_np: np.ndarray,
    target_weights_np: np.ndarray,
    init_xy_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    xy = project_xy_to_factory(init_xy_np).astype(np.float32)

    m_adam = np.zeros_like(xy, dtype=np.float32)
    v_adam = np.zeros_like(xy, dtype=np.float32)
    beta1, beta2 = 0.9, 0.999
    eps_adam = 1.0e-8

    history = []

    print("Using analytic RHS J^T lambda.")
    print("Lamp activation has been removed.")
    print(f"Fixed lamp count: {N_LAMPS}")
    print(f"PATCH_CHUNK_SIZE={PATCH_CHUNK_SIZE}, SPHERE_CHUNK_SIZE={SPHERE_CHUNK_SIZE}")

    t_iter0 = time.perf_counter()

    for it in range(N_STEPS):
        b = analytic_rhs_np(
            xy,
            centers_np,
            normals_np,
            rho_np,
            sphere_centers_np,
            sphere_radii_np,
        )

        B = np.linalg.solve(A_np, b).astype(np.float32)

        loss_state, metrics, dJ_dB = objective_and_dJdB_np(B, target_weights_np)
        mean_B, std_B, smooth_min_B, uniformity = metrics

        lam = np.linalg.solve(A_np.T, dJ_dB).astype(np.float32)

        grad_rhs = analytic_rhs_jt_lambda_np(
            xy,
            lam,
            centers_np,
            normals_np,
            rho_np,
            sphere_centers_np,
            sphere_radii_np,
        )

        reg, grad_reg = analytic_regularization_and_grad_np(xy, init_xy_np)
        grad = grad_rhs + grad_reg
        loss_total = float(loss_state + reg)

        m_adam = beta1 * m_adam + (1.0 - beta1) * grad
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
        mhat = m_adam / (1.0 - beta1 ** (it + 1))
        vhat = v_adam / (1.0 - beta2 ** (it + 1))

        xy = xy - float(LEARNING_RATE) * mhat / (np.sqrt(vhat) + eps_adam)
        xy = project_xy_to_factory(xy)

        if it % PRINT_EVERY == 0 or it == N_STEPS - 1:
            print(
                f"iter={it:04d}, "
                f"loss={loss_total: .6e}, "
                f"mean={mean_B: .6e}, "
                f"std={std_B: .6e}, "
                f"smooth_min={smooth_min_B: .6e}"
            )

        history.append([
            it,
            float(loss_total),
            float(loss_state),
            float(reg),
            float(mean_B),
            float(std_B),
            float(smooth_min_B),
            float(uniformity),
            *xy.astype(np.float64),
        ])

    t_iter1 = time.perf_counter()
    print(f"Optimisation loop with analytic RHS J^T lambda: {t_iter1 - t_iter0:.3f} s")
    print(f"Average time per iteration: {(t_iter1 - t_iter0) / N_STEPS:.5f} s")

    return xy.astype(np.float32), np.asarray(history, dtype=np.float64)


# ============================================================
# 10. Saving utilities
# ============================================================

def save_patch_csv(path: Path, centers, normals, areas, tags, B, target_weights) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "patch_id", "tag",
            "center_x", "center_y", "center_z",
            "normal_x", "normal_y", "normal_z",
            "area", "B", "target_weight",
        ])
        for i in range(len(centers)):
            writer.writerow([
                i, tags[i],
                *centers[i].tolist(),
                *normals[i].tolist(),
                float(areas[i]),
                float(B[i]),
                float(target_weights[i]),
            ])


def save_history_csv(path: Path, history: np.ndarray) -> None:
    header = [
        "iter", "loss_total", "loss_state", "loss_regularization",
        "mean_floor_B", "std_floor_B", "smooth_min_floor_B", "uniformity",
    ]

    for m in range(N_LAMPS):
        header.extend([f"lamp{m + 1}_x", f"lamp{m + 1}_y"])

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in history:
            writer.writerow(row.tolist())


def save_lamps_csv(path: Path, init_xy: np.ndarray, opt_xy: np.ndarray) -> None:
    init_lamps, _ = xy_params_to_lamps_np(init_xy)
    opt_lamps, _ = xy_params_to_lamps_np(opt_xy)

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "lamp_id",
            "x_initial", "y_initial", "z_initial",
            "x_optimized", "y_optimized", "z_optimized",
            "intensity_fixed",
        ])
        for i in range(N_LAMPS):
            writer.writerow([
                i + 1,
                float(init_lamps[i, 0]),
                float(init_lamps[i, 1]),
                float(init_lamps[i, 2]),
                float(opt_lamps[i, 0]),
                float(opt_lamps[i, 1]),
                float(opt_lamps[i, 2]),
                float(LAMP_INTENSITY_FIXED),
            ])


def save_occluder_spheres_csv(path: Path, centers, radii, names) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sphere_id", "name", "center_x", "center_y", "center_z", "radius"])
        for i, (c, r, name) in enumerate(zip(centers, radii, names)):
            writer.writerow([i, name, float(c[0]), float(c[1]), float(c[2]), float(r)])


# ============================================================
# 11. Plotting utilities
# ============================================================

def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_convergence(path: Path, history: np.ndarray) -> None:
    configure_matplotlib()

    it = history[:, 0]
    loss = history[:, 1]
    mean_B = history[:, 4]
    std_B = history[:, 5]
    smooth_min = history[:, 6]

    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=600)
    ax.plot(it, loss, linewidth=1.5, label="total loss")
    ax.set_xlabel("Iteration", fontsize=10)
    ax.set_ylabel("Loss", fontsize=10)
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=600, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=600)
    ax.plot(it, mean_B, linewidth=1.4, label="mean floor radiosity")
    ax.plot(it, smooth_min, linewidth=1.4, label="smooth minimum")
    ax.plot(it, std_B, linewidth=1.4, label="standard deviation")
    ax.axhline(float(TARGET_MIN_RADIOSITY), linestyle="--", linewidth=1.0, label="minimum target")
    ax.set_xlabel("Iteration", fontsize=10)
    ax.set_ylabel("Radiosity metric", fontsize=10)
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(path.with_name("convergence_radiosity_metrics.png"), dpi=600, bbox_inches="tight")
    fig.savefig(path.with_name("convergence_radiosity_metrics.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_lamp_positions(
    path: Path,
    init_xy: np.ndarray,
    opt_xy: np.ndarray,
    sphere_centers: np.ndarray,
    sphere_radii: np.ndarray,
) -> None:
    init_lamps, _ = xy_params_to_lamps_np(init_xy)
    opt_lamps, _ = xy_params_to_lamps_np(opt_xy)

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=300)

    rect = plt.Rectangle(
        (-float(FACTORY_LENGTH) / 2.0, -float(FACTORY_WIDTH) / 2.0),
        float(FACTORY_LENGTH),
        float(FACTORY_WIDTH),
        fill=False,
        linewidth=1.5,
    )
    ax.add_patch(rect)

    max_draw = 450
    ids = np.linspace(0, len(sphere_centers) - 1, min(max_draw, len(sphere_centers))).astype(int)
    for idx in ids:
        c = sphere_centers[idx]
        r = sphere_radii[idx]
        circ = plt.Circle((float(c[0]), float(c[1])), float(r), fill=False, linewidth=0.25, alpha=0.22)
        ax.add_patch(circ)

    ax.scatter(init_lamps[:, 0], init_lamps[:, 1], marker="o", s=28,
               facecolors="none", edgecolors="0.35", label="initial lamps")
    ax.scatter(opt_lamps[:, 0], opt_lamps[:, 1], marker="*", s=85,
               label="optimized lamps")

    for p0, p1 in zip(init_lamps, opt_lamps):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], linewidth=0.5, alpha=0.55)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-float(FACTORY_LENGTH) / 2.0 - 0.3, float(FACTORY_LENGTH) / 2.0 + 0.3)
    ax.set_ylim(-float(FACTORY_WIDTH) / 2.0 - 0.3, float(FACTORY_WIDTH) / 2.0 + 0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_floor_radiosity(
    path: Path,
    vertices: np.ndarray,
    triangles: np.ndarray,
    tags: np.ndarray,
    B: np.ndarray,
    lamps: np.ndarray,
    sphere_centers: np.ndarray,
    sphere_radii: np.ndarray,
    vmin=None,
    vmax=None,
) -> None:
    floor_ids = np.where(tags == "floor")[0]
    floor_tris = triangles[floor_ids]
    xy_vertices = vertices[:, :2]
    vals = B[floor_ids]

    triang = Triangulation(xy_vertices[:, 0], xy_vertices[:, 1], floor_tris)

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=300)
    tpc = ax.tripcolor(triang, facecolors=vals, shading="flat", cmap="viridis", vmin=vmin, vmax=vmax)
    fig.colorbar(tpc, ax=ax, label="Floor radiosity B")

    rect = plt.Rectangle(
        (-float(FACTORY_LENGTH) / 2.0, -float(FACTORY_WIDTH) / 2.0),
        float(FACTORY_LENGTH),
        float(FACTORY_WIDTH),
        fill=False,
        linewidth=1.2,
        color="black",
    )
    ax.add_patch(rect)

    max_draw = 350
    ids = np.linspace(0, len(sphere_centers) - 1, min(max_draw, len(sphere_centers))).astype(int)
    for idx in ids:
        c = sphere_centers[idx]
        r = sphere_radii[idx]
        circ = plt.Circle((float(c[0]), float(c[1])), float(r), fill=False,
                          linewidth=0.22, alpha=0.25, color="white")
        ax.add_patch(circ)

    ax.scatter(lamps[:, 0], lamps[:, 1], marker="*", s=65, color="black")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-float(FACTORY_LENGTH) / 2.0, float(FACTORY_LENGTH) / 2.0)
    ax.set_ylim(-float(FACTORY_WIDTH) / 2.0, float(FACTORY_WIDTH) / 2.0)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 12. Main driver
# ============================================================

def main() -> None:
    print("JAX devices:", jax.devices())
    print("Default backend:", jax.default_backend())
    print("USE_PATCH_TO_PATCH_OCCLUSION:", USE_PATCH_TO_PATCH_OCCLUSION)
    print("Lamp activation: disabled")
    print(f"Fixed number of lamps: {N_LAMPS}")

    # -----------------------------
    # Mesh and occluders
    # -----------------------------
    t0 = time.perf_counter()
    vertices, triangles, tags = create_factory_mesh()
    reference_point = np.array([0.0, 0.0, 0.45 * float(SIDE_WALL_HEIGHT)], dtype=np.float32)
    centers_np, normals_np, areas_np = triangle_geometry(vertices, triangles, reference_point)
    t1 = time.perf_counter()

    sphere_centers_np, sphere_radii_np, sphere_names = build_factory_occluder_spheres()
    t2 = time.perf_counter()

    print(f"Number of triangular radiosity patches: {len(centers_np)}")
    print(f"Number of multiscale occluder spheres: {len(sphere_centers_np)}")
    print(f"Mesh construction time: {t1 - t0:.3f} s")
    print(f"Occluder sphere construction time: {t2 - t1:.3f} s")

    centers = jnp.asarray(centers_np, dtype=jnp.float32)
    normals = jnp.asarray(normals_np, dtype=jnp.float32)
    areas = jnp.asarray(areas_np, dtype=jnp.float32)

    # Reflectivity by surface type.
    rho_np = np.full(len(centers_np), 0.64, dtype=np.float32)
    rho_np[tags == "floor"] = 0.46
    rho_np[tags == "side_wall"] = 0.70
    rho_np[tags == "end_wall"] = 0.68
    rho_np[tags == "semi_cyl_roof"] = 0.74
    rho_np[tags == "roof_end_cap"] = 0.70

    # -----------------------------
    # Dense radiosity matrix
    # -----------------------------
    print("Building dense form-factor matrix A once...")
    tF0 = time.perf_counter()
    F = build_form_factor_matrix_no_visibility(centers, normals, areas)
    F.block_until_ready()
    A = jnp.eye(len(centers_np), dtype=jnp.float32) - jnp.diag(jnp.asarray(rho_np)) @ F
    A.block_until_ready()
    A_np = np.asarray(A, dtype=np.float32)
    tF1 = time.perf_counter()
    print(f"Form-factor/A construction time: {tF1 - tF0:.3f} s")

    # -----------------------------
    # Target floor weights
    # -----------------------------
    target_weights_np = make_target_weights(centers_np, tags)
    if not np.any(target_weights_np > 0.0):
        raise RuntimeError("No target floor patches found. Check target definition.")

    print("Target definition:")
    print("  target region: entire working floor with a small wall margin")
    print(f"  target floor patches = {int(np.sum(target_weights_np > 0.0))}")
    print(f"  prescribed smooth-min floor radiosity threshold = {float(TARGET_MIN_RADIOSITY):.6f}")
    print("  objective terms: uniformity + low-brightness penalties + position regularisation")
    print("  no lamp activation / no lamp-count penalty")

    # -----------------------------
    # Initial state
    # -----------------------------
    init_xy_np = make_initial_params()
    init_lamps, _ = xy_params_to_lamps_np(init_xy_np)

    print("Solving initial state...")
    tS0 = time.perf_counter()
    b_initial_np = analytic_rhs_np(
        init_xy_np,
        centers_np,
        normals_np,
        rho_np,
        sphere_centers_np,
        sphere_radii_np,
    )
    B_initial_np = np.linalg.solve(A_np, b_initial_np).astype(np.float32)
    tS1 = time.perf_counter()

    init_loss, init_metrics, _ = objective_and_dJdB_np(B_initial_np, target_weights_np)
    init_mean, init_std, init_smooth_min, init_uniformity = init_metrics

    print(f"Initial solve time: {tS1 - tS0:.3f} s")
    print(
        f"Initial floor metrics: mean={init_mean:.6e}, "
        f"std={init_std:.6e}, smooth_min={init_smooth_min:.6e}, "
        f"uniformity={init_uniformity:.6e}"
    )

    # -----------------------------
    # Optimisation
    # -----------------------------
    print("Optimising 30 fixed-count lamp x-y positions...")
    opt_xy_np, history = optimize_xy_manual_adjoint(
        A_np,
        centers_np,
        normals_np,
        rho_np,
        sphere_centers_np,
        sphere_radii_np,
        target_weights_np,
        init_xy_np,
    )

    opt_lamps, _ = xy_params_to_lamps_np(opt_xy_np)

    print("Solving optimized state...")
    b_opt_np = analytic_rhs_np(
        opt_xy_np,
        centers_np,
        normals_np,
        rho_np,
        sphere_centers_np,
        sphere_radii_np,
    )
    B_opt_np = np.linalg.solve(A_np, b_opt_np).astype(np.float32)

    opt_loss, opt_metrics, _ = objective_and_dJdB_np(B_opt_np, target_weights_np)
    opt_mean, opt_std, opt_smooth_min, opt_uniformity = opt_metrics

    print(
        f"Optimized floor metrics: mean={opt_mean:.6e}, "
        f"std={opt_std:.6e}, smooth_min={opt_smooth_min:.6e}, "
        f"uniformity={opt_uniformity:.6e}"
    )

    # -----------------------------
    # Save outputs
    # -----------------------------
    save_patch_csv(
        OUT_DIR / "patch_solution_initial.csv",
        centers_np,
        normals_np,
        areas_np,
        tags,
        B_initial_np,
        target_weights_np,
    )
    save_patch_csv(
        OUT_DIR / "patch_solution_optimized.csv",
        centers_np,
        normals_np,
        areas_np,
        tags,
        B_opt_np,
        target_weights_np,
    )
    save_history_csv(OUT_DIR / "convergence.csv", history)
    save_lamps_csv(OUT_DIR / "optimized_lamps.csv", init_xy_np, opt_xy_np)
    save_occluder_spheres_csv(
        OUT_DIR / "occluder_spheres.csv",
        sphere_centers_np,
        sphere_radii_np,
        sphere_names,
    )

    np.savez(
        OUT_DIR / "solution.npz",
        vertices=vertices,
        triangles=triangles,
        tags=tags,
        centers=centers_np,
        normals=normals_np,
        areas=areas_np,
        rho=rho_np,
        B_initial=B_initial_np,
        B_optimized=B_opt_np,
        target_weights=target_weights_np,
        initial_xy_params=init_xy_np,
        optimized_xy_params=opt_xy_np,
        initial_lamp_positions=init_lamps,
        optimized_lamp_positions=opt_lamps,
        sphere_centers=sphere_centers_np,
        sphere_radii=sphere_radii_np,
        sphere_names=sphere_names,
        history=history,
        factory_length=FACTORY_LENGTH,
        factory_width=FACTORY_WIDTH,
        side_wall_height=SIDE_WALL_HEIGHT,
        roof_radius=ROOF_RADIUS,
        target_min_radiosity=TARGET_MIN_RADIOSITY,
        fixed_lamp_count=N_LAMPS,
        fixed_lamp_intensity=LAMP_INTENSITY_FIXED,
        lamp_activation_enabled=False,
        use_patch_to_patch_occlusion=USE_PATCH_TO_PATCH_OCCLUSION,
    )

    # -----------------------------
    # Figures
    # -----------------------------
    plot_convergence(OUT_DIR / "convergence_metrics.png", history)
    plot_lamp_positions(
        OUT_DIR / "lamp_positions_initial_optimized.png",
        init_xy_np,
        opt_xy_np,
        sphere_centers_np,
        sphere_radii_np,
    )

    floor_vals = np.concatenate([
        B_initial_np[tags == "floor"],
        B_opt_np[tags == "floor"],
    ])
    vmin = float(np.percentile(floor_vals, 1.0))
    vmax = float(np.percentile(floor_vals, 99.5))

    plot_floor_radiosity(
        OUT_DIR / "floor_radiosity_initial.png",
        vertices,
        triangles,
        tags,
        B_initial_np,
        init_lamps,
        sphere_centers_np,
        sphere_radii_np,
        vmin=vmin,
        vmax=vmax,
    )
    plot_floor_radiosity(
        OUT_DIR / "floor_radiosity_optimized.png",
        vertices,
        triangles,
        tags,
        B_opt_np,
        opt_lamps,
        sphere_centers_np,
        sphere_radii_np,
        vmin=vmin,
        vmax=vmax,
    )

    print("Saved outputs to:", OUT_DIR.resolve())
    print("  - convergence.csv")
    print("  - optimized_lamps.csv")
    print("  - occluder_spheres.csv")
    print("  - patch_solution_initial.csv")
    print("  - patch_solution_optimized.csv")
    print("  - solution.npz")
    print("  - convergence_metrics.png/.pdf/.svg")
    print("  - convergence_radiosity_metrics.png/.pdf")
    print("  - lamp_positions_initial_optimized.png")
    print("  - floor_radiosity_initial.png")
    print("  - floor_radiosity_optimized.png")


if __name__ == "__main__":
    main()
