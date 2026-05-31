#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Factory radiosity optimisation, 30 fixed lamps, analytic RHS J^T lambda on GPU.

This version removes lamp activation and keeps a fixed number of lamps:

    N_LAMPS = 30

The optimisation uses a manual adjoint structure:

    A B = b(p)
    A^T lambda = dJ/dB
    grad_p = (db/dp)^T lambda + dR/dp

The RHS Jacobian-transpose-vector product is written analytically. It does not
use jax.grad or jax.vjp for the RHS visibility model.

Compared with the previous NumPy analytic version, the heavy computation is
moved to JAX:

    - RHS b(p)
    - analytic RHS J^T lambda
    - objective and dJ/dB
    - regularisation gradient
    - dense linear solves
    - Adam optimisation loop

Therefore, if JAX sees a CUDA GPU, the main optimisation loop should run on GPU.

CPU-side tasks remain:
    - geometry construction
    - file writing
    - Matplotlib plotting

Run
---
    python factory_gpu_analytic_jt_lambda_30lamps_no_activation.py
"""

from __future__ import annotations

import os

# These must be set before importing jax.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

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

OUT_DIR = Path("results_factory_gpu_analytic_30lamps_dense1000_spheres")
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
# Fixed lamps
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

# No activation/count regularisation.
LAMP_MOTION_REG = np.float32(7.0e-4)
LAMP_SEPARATION_REG = np.float32(3.0e-3)
MIN_LAMP_DISTANCE = np.float32(0.90)
WALL_PENALTY_COEFF = np.float32(5.0e-3)

# Optimisation.
N_STEPS = 360
LEARNING_RATE = np.float32(0.035)
PRINT_EVERY = 20

# Chunk sizes. These are compile-time constants.
PATCH_CHUNK_SIZE = 128
SPHERE_CHUNK_SIZE = 32

# Smooth functions.
EPS_COS = np.float32(1.0e-2)

# Soft visibility.
EPS_VISIBILITY = np.float32(0.065)
SOFTMIN_OCC_TAU = np.float32(0.060)

USE_PATCH_TO_PATCH_OCCLUSION = False


# ============================================================
# 1. Helper functions
# ============================================================

def softplus_np(x: np.ndarray, eps: float = 1.0e-2) -> np.ndarray:
    return eps * np.logaddexp(0.0, x / eps)


@jax.jit
def softplus_jax(x: jnp.ndarray, eps: float = 1.0e-2) -> jnp.ndarray:
    return eps * jnp.logaddexp(0.0, x / eps)


@jax.jit
def safe_norm_jax(x: jnp.ndarray, axis: int = -1, eps: float = 1.0e-12) -> jnp.ndarray:
    return jnp.sqrt(jnp.sum(x * x, axis=axis) + eps)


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

    # Long side walls.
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

    # End rectangular walls.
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
# 4. Dense equal-radius sphere occluders, approximately 1000 spheres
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
    """
    Build dense equal-radius sphere envelopes for the factory obstacles.

    This version intentionally ignores the previous <=100 sphere restriction.
    The goal is to represent each physical obstacle with many small spheres of
    the SAME radius.

    Strategy
    --------
    All visible occluder classes are converted to a dense sphere volume fill:

        - vertical cylindrical tanks      : full cylinder fill
        - round steel columns             : centre-line fill using same spheres
        - rectangular machine blocks      : full box fill
        - storage rack block              : full box fill
        - long rectangular conveyor       : full box fill
        - perforated table board          : full box fill, with circular holes skipped
        - table legs                      : centre-line fill using same spheres
        - overhead pipes                  : centre-line fill using same spheres

    The common sphere radius and spacing are chosen to give approximately
    O(1000) spheres. The exact count is printed at runtime.

    Notes
    -----
    This is intended for testing a high-resolution spherical envelope. It is
    more expensive than the 100-sphere multiscale model:

        cost ~ O(N_lamps * N_patch * N_spheres)

    The JAX implementation uses SPHERE_CHUNK_SIZE, so memory is controlled by
    chunk size rather than by N_spheres directly, but runtime and compilation
    cost will still increase.
    """
    centers: list = []
    radii: list = []
    names: list[str] = []

    # One radius for every sphere in the entire scene.
    # The spacing is slightly larger than 2R in some directions to keep the
    # total count near 1000 while still giving a dense visual/geometric fill.
    SPHERE_R = np.float32(0.18)
    SPACING = np.float32(0.48)

    def append_equal_sphere(center, name: str) -> None:
        append_sphere(centers, radii, names, center, float(SPHERE_R), name)

    def axis_values(a: float, b: float, spacing: float, include_ends: bool = True) -> np.ndarray:
        """
        Return regularly spaced coordinates inside [a,b]. The endpoints are not
        forced exactly; this avoids over-clustering near boundaries.
        """
        a = float(a)
        b = float(b)
        spacing = float(spacing)
        if b < a:
            a, b = b, a
        length = b - a
        n = max(1, int(np.floor(length / spacing)) + 1)
        if n == 1:
            return np.asarray([(a + b) * 0.5], dtype=np.float32)
        if include_ends:
            return np.linspace(a, b, n, dtype=np.float32)
        return np.linspace(a + 0.5 * spacing, b - 0.5 * spacing, n, dtype=np.float32)

    def add_box_fill(box_min, box_max, name: str) -> None:
        """
        Uniformly fill an axis-aligned box with equal-radius sphere centres.
        """
        bmin = np.asarray(box_min, dtype=np.float32)
        bmax = np.asarray(box_max, dtype=np.float32)

        xs = axis_values(bmin[0] + SPHERE_R, bmax[0] - SPHERE_R, SPACING)
        ys = axis_values(bmin[1] + SPHERE_R, bmax[1] - SPHERE_R, SPACING)
        zs = axis_values(bmin[2] + SPHERE_R, bmax[2] - SPHERE_R, SPACING)

        for x in xs:
            for y in ys:
                for z in zs:
                    append_equal_sphere((x, y, z), name)

    def add_vertical_cylinder_fill(xy, radius: float, z_min: float, z_max: float, name: str) -> None:
        """
        Fill a vertical cylinder using equal-radius sphere centres.
        """
        cx, cy = float(xy[0]), float(xy[1])
        r_eff = max(float(radius) - 0.35 * float(SPHERE_R), 0.0)

        xs = axis_values(cx - r_eff, cx + r_eff, SPACING)
        ys = axis_values(cy - r_eff, cy + r_eff, SPACING)
        zs = axis_values(z_min + SPHERE_R, z_max - SPHERE_R, SPACING)

        count_before = len(centers)
        for x in xs:
            for y in ys:
                if (x - cx) ** 2 + (y - cy) ** 2 <= r_eff ** 2:
                    for z in zs:
                        append_equal_sphere((x, y, z), name)

        # If the physical radius is too small relative to SPHERE_R/SPACING,
        # fall back to a centre-line chain using the same equal spheres.
        if len(centers) == count_before:
            add_line_fill((cx, cy, z_min + SPHERE_R), (cx, cy, z_max - SPHERE_R), name)

    def add_line_fill(start, end, name: str) -> None:
        """
        Fill a slender cylinder/pipe by an equal-sphere centreline.
        The sphere radius is still the same global SPHERE_R.
        """
        start_np = np.asarray(start, dtype=np.float32)
        end_np = np.asarray(end, dtype=np.float32)
        length = float(np.linalg.norm(end_np - start_np))
        n = max(1, int(np.floor(length / float(SPACING))) + 1)

        if n == 1:
            append_equal_sphere(0.5 * (start_np + end_np), name)
            return

        for s in np.linspace(0.0, 1.0, n, dtype=np.float32):
            p = (1.0 - s) * start_np + s * end_np
            append_equal_sphere(p, name)

    def add_perforated_table_board_fill(
        center=(4.4, 2.0, 1.05),
        size=(3.3, 1.65, 0.18),
        hole_centers_local=None,
        hole_radius: float = 0.23,
        name: str = "perforated_table_board_dense",
    ) -> None:
        """
        Dense fill of a thin perforated board. Spheres whose x-y centres fall
        inside circular holes are skipped.
        """
        if hole_centers_local is None:
            hole_centers_local = [
                (-0.95, -0.45), (0.00, -0.45), (0.95, -0.45),
                (-0.95,  0.45), (0.00,  0.45), (0.95,  0.45),
            ]

        center = np.asarray(center, dtype=np.float32)
        size = np.asarray(size, dtype=np.float32)
        half = 0.5 * size

        # For a very thin board, use one z layer at its mid-plane.
        xs = axis_values(-half[0] + SPHERE_R, half[0] - SPHERE_R, SPACING)
        ys = axis_values(-half[1] + SPHERE_R, half[1] - SPHERE_R, SPACING)
        zs = np.asarray([0.0], dtype=np.float32)

        for x in xs:
            for y in ys:
                inside_hole = False
                for hx, hy in hole_centers_local:
                    if (x - hx) ** 2 + (y - hy) ** 2 <= hole_radius ** 2:
                        inside_hole = True
                        break
                if inside_hole:
                    continue

                for z in zs:
                    append_equal_sphere(center + np.asarray([x, y, z], dtype=np.float32), name)

    # ========================================================
    # 1. Large cylindrical tanks: dense volume fill
    # ========================================================
    add_vertical_cylinder_fill(
        xy=(-5.7, -2.8),
        radius=0.70,
        z_min=0.15,
        z_max=4.20,
        name="vertical_cylindrical_tank_A_dense",
    )
    add_vertical_cylinder_fill(
        xy=(-5.7, 2.8),
        radius=0.70,
        z_min=0.15,
        z_max=4.20,
        name="vertical_cylindrical_tank_B_dense",
    )

    # ========================================================
    # 2. Round steel columns: same-radius centre-line fill
    # ========================================================
    for x in [-7.5, -2.5, 2.5, 7.5]:
        for y in [-4.15, 4.15]:
            add_line_fill(
                start=(x, y, 0.18),
                end=(x, y, 4.82),
                name="round_steel_column_dense",
            )

    # ========================================================
    # 3. Rectangular machines and storage rack: dense box fill
    # ========================================================
    add_box_fill(
        box_min=(-2.6, -4.1, 0.00),
        box_max=( 1.2, -2.65, 1.75),
        name="rectangular_machine_block_A_dense",
    )
    add_box_fill(
        box_min=(2.8, -4.0, 0.00),
        box_max=(6.4, -2.55, 1.55),
        name="rectangular_machine_block_B_dense",
    )
    add_box_fill(
        box_min=(-1.4, 2.45, 0.00),
        box_max=(2.5, 3.95, 2.10),
        name="storage_rack_box_dense",
    )

    # ========================================================
    # 4. Long conveyor: dense box fill
    # ========================================================
    add_box_fill(
        box_min=(-6.5, -0.45, 0.70),
        box_max=( 6.5,  0.45, 1.25),
        name="long_rectangular_conveyor_dense",
    )

    # ========================================================
    # 5. Perforated table: dense board fill with holes skipped,
    #    plus dense same-radius leg centre-lines.
    # ========================================================
    table_center = np.array([4.4, 2.0, 1.05], dtype=np.float32)

    add_perforated_table_board_fill(
        center=tuple(table_center),
        size=(3.3, 1.65, 0.18),
        hole_radius=0.23,
        name="perforated_table_board_dense",
    )

    for dx in [-1.45, 1.45]:
        for dy in [-0.72, 0.72]:
            add_line_fill(
                start=(table_center[0] + dx, table_center[1] + dy, 0.18),
                end=(table_center[0] + dx, table_center[1] + dy, 0.95),
                name="perforated_table_leg_dense",
            )

    # ========================================================
    # 6. Overhead pipes: same-radius centre-line fill
    # ========================================================
    add_line_fill(
        start=(-8.2, 0.0, 4.65),
        end=( 8.2, 0.0, 4.65),
        name="overhead_pipe_x_dense",
    )
    add_line_fill(
        start=(-3.0, -4.2, 4.35),
        end=(-3.0,  4.2, 4.35),
        name="overhead_pipe_y_dense",
    )

    sphere_centers = np.asarray(centers, dtype=np.float32)
    sphere_radii = np.asarray(radii, dtype=np.float32)
    sphere_names = np.asarray(names, dtype=object)

    print("Dense equal-radius occluder model:")
    print(f"  common sphere radius = {float(SPHERE_R):.4f}")
    print(f"  nominal spacing      = {float(SPACING):.4f}")
    print(f"  total spheres        = {len(sphere_centers)}")

    unique_names, counts = np.unique(sphere_names.astype(str), return_counts=True)
    for name, count in zip(unique_names, counts):
        print(f"  {name:42s}: {int(count):5d}")

    if len(sphere_centers) < 700:
        print("WARNING: sphere count is below 700; decrease SPACING for denser fill.")
    if len(sphere_centers) > 1800:
        print("WARNING: sphere count is above 1800; increase SPACING if runtime is too high.")

    return sphere_centers, sphere_radii, sphere_names


# ============================================================
# 5. Fixed 30-lamp layout and parameter transform
# ============================================================

def make_initial_lamp_grid() -> np.ndarray:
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
        z = roof_z_from_y_np(y) - float(LAMP_HANG_OFFSET)
        for x in xs:
            pts.append([x, y, z])
    return np.asarray(pts, dtype=np.float32)


INIT_LAMP_POSITIONS = make_initial_lamp_grid()


def project_xy_to_factory_np(xy_params_np: np.ndarray) -> np.ndarray:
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
    return project_xy_to_factory_np(INIT_LAMP_POSITIONS[:, :2].reshape(-1).astype(np.float32))


def xy_params_to_lamps_np(xy_params_np: np.ndarray) -> np.ndarray:
    xy = xy_params_np.reshape((N_LAMPS, 2)).astype(np.float32)
    y = np.clip(
        xy[:, 1],
        -0.5 * float(FACTORY_WIDTH) + float(LAMP_Y_MARGIN),
         0.5 * float(FACTORY_WIDTH) - float(LAMP_Y_MARGIN),
    )
    inside = np.maximum(float(ROOF_RADIUS) ** 2 - y * y, 1.0e-8)
    z = float(ROOF_CENTER_Z) + np.sqrt(inside) - float(LAMP_HANG_OFFSET)
    return np.column_stack([xy[:, 0], xy[:, 1], z]).astype(np.float32)


@jax.jit
def project_xy_to_factory_jax(xy_params: jnp.ndarray) -> jnp.ndarray:
    xy = xy_params.reshape((N_LAMPS, 2))
    x = jnp.clip(
        xy[:, 0],
        -0.5 * FACTORY_LENGTH + LAMP_X_MARGIN,
         0.5 * FACTORY_LENGTH - LAMP_X_MARGIN,
    )
    y = jnp.clip(
        xy[:, 1],
        -0.5 * FACTORY_WIDTH + LAMP_Y_MARGIN,
         0.5 * FACTORY_WIDTH - LAMP_Y_MARGIN,
    )
    return jnp.stack([x, y], axis=1).reshape(-1)


@jax.jit
def xy_params_to_lamps_and_dzdy_jax(xy_params: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    xy = xy_params.reshape((N_LAMPS, 2))
    x = xy[:, 0]
    y = jnp.clip(
        xy[:, 1],
        -0.5 * FACTORY_WIDTH + LAMP_Y_MARGIN,
         0.5 * FACTORY_WIDTH - LAMP_Y_MARGIN,
    )
    inside = jnp.maximum(ROOF_RADIUS * ROOF_RADIUS - y * y, 1.0e-8)
    root = jnp.sqrt(inside)
    z = ROOF_CENTER_Z + root - LAMP_HANG_OFFSET
    dzdy = -y / root
    lamps = jnp.stack([x, xy[:, 1], z], axis=1)
    return lamps, dzdy


# ============================================================
# 6. JAX analytic visibility, RHS and RHS J^T lambda
# ============================================================

def _visibility_and_dvdp0_one_lamp_chunk(
    lamp_pos: jnp.ndarray,
    patch_centers: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    JAX analytic soft-min visibility for one lamp and one patch chunk.

    Shapes:
        patch_centers: (P, 3)
        sphere_centers: (S, 3)

    Returns:
        V       : (P,)
        dV/dp0  : (P, 3)
    """
    tau = SOFTMIN_OCC_TAU
    eps_v = EPS_VISIBILITY

    p0 = lamp_pos
    p1 = patch_centers
    v_full = p1 - p0[None, :]
    denom_full = jnp.sum(v_full * v_full, axis=1) + 1.0e-12
    P = patch_centers.shape[0]

    def body(carry, start):
        max_z, sum_exp, sum_exp_grad = carry

        c = jax.lax.dynamic_slice(
            sphere_centers,
            (start, 0),
            (SPHERE_CHUNK_SIZE, 3),
        )
        rs = jax.lax.dynamic_slice(
            sphere_radii,
            (start,),
            (SPHERE_CHUNK_SIZE,),
        )

        v = v_full[:, None, :]
        a = c[None, :, :] - p0[None, None, :]
        denom = denom_full[:, None]

        numerator = jnp.sum(a * v, axis=2)
        t_raw = numerator / denom
        t = jnp.clip(t_raw, 0.0, 1.0)

        closest = p0[None, None, :] + t[:, :, None] * v
        u = closest - c[None, :, :]
        dist = jnp.sqrt(jnp.sum(u * u, axis=2) + 1.0e-12)
        d = dist - rs[None, :]

        uhat = u / dist[:, :, None]

        grad_numer = 2.0 * p0[None, None, :] - p1[:, None, :] - c[None, :, :]
        grad_denom = -2.0 * v
        dt_dp0 = (grad_numer * denom[:, :, None] - numerator[:, :, None] * grad_denom) / (
            denom[:, :, None] * denom[:, :, None] + 1.0e-12
        )

        uhat_dot_v = jnp.sum(uhat * v, axis=2)
        dd_dp0_inside = (1.0 - t)[:, :, None] * uhat + uhat_dot_v[:, :, None] * dt_dp0

        dd_dp0 = dd_dp0_inside
        dd_dp0 = jnp.where((t_raw <= 0.0)[:, :, None], uhat, dd_dp0)
        dd_dp0 = jnp.where((t_raw >= 1.0)[:, :, None], 0.0, dd_dp0)

        z = -d / tau
        chunk_max = jnp.max(z, axis=1)
        new_max = jnp.maximum(max_z, chunk_max)

        old_scale = jnp.exp(max_z - new_max)
        old_scale = jnp.where(jnp.isfinite(max_z), old_scale, 0.0)

        exp_scaled = jnp.exp(z - new_max[:, None])
        chunk_sum = jnp.sum(exp_scaled, axis=1)
        chunk_grad_sum = jnp.sum(exp_scaled[:, :, None] * dd_dp0, axis=1)

        sum_exp_new = sum_exp * old_scale + chunk_sum
        sum_exp_grad_new = sum_exp_grad * old_scale[:, None] + chunk_grad_sum

        return (new_max, sum_exp_new, sum_exp_grad_new), None

    starts = jnp.arange(0, sphere_centers.shape[0], SPHERE_CHUNK_SIZE, dtype=jnp.int32)
    init = (
        jnp.full((P,), -jnp.inf, dtype=jnp.float32),
        jnp.zeros((P,), dtype=jnp.float32),
        jnp.zeros((P, 3), dtype=jnp.float32),
    )
    (max_z, sum_exp, sum_exp_grad), _ = jax.lax.scan(body, init, starts)

    d_soft = -tau * (jnp.log(sum_exp + 1.0e-30) + max_z)
    ddsoft_dp0 = sum_exp_grad / (sum_exp[:, None] + 1.0e-30)

    V = jax.nn.sigmoid(d_soft / eps_v)
    dV_dp0 = (V * (1.0 - V) / eps_v)[:, None] * ddsoft_dp0

    return V, dV_dp0


def _rhs_one_lamp_chunk(
    lamp: jnp.ndarray,
    centers_chunk: jnp.ndarray,
    normals_chunk: jnp.ndarray,
    rho_chunk: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    s = lamp[None, :] - centers_chunk
    r2 = jnp.sum(s * s, axis=1) + 1.0e-12
    r = jnp.sqrt(r2)
    omega = s / r[:, None]

    q = jnp.sum(normals_chunk * omega, axis=1)
    C = EPS_COS * jnp.logaddexp(0.0, q / EPS_COS)

    V, _ = _visibility_and_dvdp0_one_lamp_chunk(
        lamp,
        centers_chunk,
        sphere_centers,
        sphere_radii,
    )

    return rho_chunk * LAMP_INTENSITY_FIXED * C * V / r2


def _rhs_jt_one_lamp_chunk(
    lamp: jnp.ndarray,
    centers_chunk: jnp.ndarray,
    normals_chunk: jnp.ndarray,
    rho_chunk: jnp.ndarray,
    lam_chunk: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    s = lamp[None, :] - centers_chunk
    r2 = jnp.sum(s * s, axis=1) + 1.0e-12
    r = jnp.sqrt(r2)
    inv_r2 = 1.0 / r2
    inv_r4 = inv_r2 * inv_r2
    omega = s / r[:, None]

    q = jnp.sum(normals_chunk * omega, axis=1)
    C = EPS_COS * jnp.logaddexp(0.0, q / EPS_COS)
    dC_dq = jax.nn.sigmoid(q / EPS_COS)

    dq_dlamp = (normals_chunk - q[:, None] * omega) / r[:, None]
    dC_dlamp = dC_dq[:, None] * dq_dlamp

    d_inv_r2_dlamp = -2.0 * s * inv_r4[:, None]

    V, dV_dlamp = _visibility_and_dvdp0_one_lamp_chunk(
        lamp,
        centers_chunk,
        sphere_centers,
        sphere_radii,
    )

    base = rho_chunk * LAMP_INTENSITY_FIXED

    db_dlamp = (
        base[:, None]
        * (
            dC_dlamp * V[:, None] * inv_r2[:, None]
            + C[:, None] * dV_dlamp * inv_r2[:, None]
            + C[:, None] * V[:, None] * d_inv_r2_dlamp
        )
    )

    return jnp.sum(lam_chunk[:, None] * db_dlamp, axis=0)


@jax.jit
def analytic_rhs_jax(
    xy_params: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    lamps, _ = xy_params_to_lamps_and_dzdy_jax(xy_params)

    N = centers.shape[0]
    n_chunks = N // PATCH_CHUNK_SIZE
    patch_starts = jnp.arange(n_chunks, dtype=jnp.int32) * PATCH_CHUNK_SIZE

    def patch_body(b, p_start):
        centers_chunk = jax.lax.dynamic_slice(centers, (p_start, 0), (PATCH_CHUNK_SIZE, 3))
        normals_chunk = jax.lax.dynamic_slice(normals, (p_start, 0), (PATCH_CHUNK_SIZE, 3))
        rho_chunk = jax.lax.dynamic_slice(rho, (p_start,), (PATCH_CHUNK_SIZE,))

        def lamp_body(rhs_chunk, m):
            lamp = lamps[m]
            rhs_chunk = rhs_chunk + _rhs_one_lamp_chunk(
                lamp,
                centers_chunk,
                normals_chunk,
                rho_chunk,
                sphere_centers,
                sphere_radii,
            )
            return rhs_chunk, None

        rhs0 = jnp.zeros((PATCH_CHUNK_SIZE,), dtype=jnp.float32)
        rhs_chunk, _ = jax.lax.scan(lamp_body, rhs0, jnp.arange(N_LAMPS, dtype=jnp.int32))
        b = jax.lax.dynamic_update_slice(b, rhs_chunk, (p_start,))
        return b, None

    b0 = jnp.zeros((N,), dtype=jnp.float32)
    b, _ = jax.lax.scan(patch_body, b0, patch_starts)
    return b


@jax.jit
def analytic_rhs_jt_lambda_jax(
    xy_params: jnp.ndarray,
    lam: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    lamps, dzdy = xy_params_to_lamps_and_dzdy_jax(xy_params)

    N = centers.shape[0]
    n_chunks = N // PATCH_CHUNK_SIZE
    patch_starts = jnp.arange(n_chunks, dtype=jnp.int32) * PATCH_CHUNK_SIZE

    def lamp_body(grad_xy_flat, m):
        lamp = lamps[m]

        def patch_body(grad_lamp_3d, p_start):
            centers_chunk = jax.lax.dynamic_slice(centers, (p_start, 0), (PATCH_CHUNK_SIZE, 3))
            normals_chunk = jax.lax.dynamic_slice(normals, (p_start, 0), (PATCH_CHUNK_SIZE, 3))
            rho_chunk = jax.lax.dynamic_slice(rho, (p_start,), (PATCH_CHUNK_SIZE,))
            lam_chunk = jax.lax.dynamic_slice(lam, (p_start,), (PATCH_CHUNK_SIZE,))

            grad_lamp_3d = grad_lamp_3d + _rhs_jt_one_lamp_chunk(
                lamp,
                centers_chunk,
                normals_chunk,
                rho_chunk,
                lam_chunk,
                sphere_centers,
                sphere_radii,
            )
            return grad_lamp_3d, None

        grad_lamp0 = jnp.zeros((3,), dtype=jnp.float32)
        grad_lamp_3d, _ = jax.lax.scan(patch_body, grad_lamp0, patch_starts)

        gx = grad_lamp_3d[0]
        gy = grad_lamp_3d[1] + grad_lamp_3d[2] * dzdy[m]

        grad_xy_flat = grad_xy_flat.at[2 * m].set(gx)
        grad_xy_flat = grad_xy_flat.at[2 * m + 1].set(gy)
        return grad_xy_flat, None

    grad0 = jnp.zeros_like(xy_params)
    grad_xy, _ = jax.lax.scan(lamp_body, grad0, jnp.arange(N_LAMPS, dtype=jnp.int32))
    return grad_xy


# ============================================================
# 7. Radiosity form factor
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
    r = jnp.sqrt(jnp.sum(rij * rij, axis=-1) + 1.0e-12)
    w = rij / r[..., None]

    cos_i = jnp.maximum(0.0, jnp.sum(ni * w, axis=-1))
    cos_j = jnp.maximum(0.0, jnp.sum(nj * (-w), axis=-1))

    F = areas[None, :] * cos_i * cos_j / (jnp.pi * r * r + 1.0e-12)
    F = F.at[jnp.diag_indices(F.shape[0])].set(0.0)

    row_sum = jnp.sum(F, axis=1, keepdims=True)
    scale = jnp.where(row_sum > 0.85, 0.85 / (row_sum + 1.0e-12), 1.0)
    return F * scale


# ============================================================
# 8. Objective and regularisation on GPU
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


@jax.jit
def objective_and_dJdB_jax(
    B: jnp.ndarray,
    target_weights: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    w = target_weights
    wsum = jnp.sum(w) + 1.0e-12

    mu = jnp.sum(w * B) / wsum
    diff = B - mu
    var = jnp.sum(w * diff * diff) / wsum
    std = jnp.sqrt(var + 1.0e-12)
    uniformity = var / (mu * mu + 1.0e-8)

    dmu = w / wsum
    dvar = 2.0 * w * diff / wsum
    d_uniformity = (
        dvar / (mu * mu + 1.0e-8)
        - 2.0 * var * mu / ((mu * mu + 1.0e-8) ** 2) * dmu
    )

    z_low = TARGET_MIN_RADIOSITY - B
    sp_low = 0.015 * jnp.logaddexp(0.0, z_low / 0.015)
    sig_low = jax.nn.sigmoid(z_low / 0.015)
    low_pointwise = jnp.sum(w * sp_low * sp_low) / wsum
    d_low_pointwise = w / wsum * (-2.0 * sp_low * sig_low)

    tau = SMOOTH_MIN_TAU
    logw = jnp.log(w + 1.0e-30)
    z = logw - B / tau
    lse = jax.nn.logsumexp(z)
    pi = jnp.exp(z - lse)
    smooth_min = -tau * (lse - jnp.log(wsum))

    z_sm = TARGET_MIN_RADIOSITY - smooth_min
    sp_sm = 0.015 * jnp.logaddexp(0.0, z_sm / 0.015)
    sig_sm = jax.nn.sigmoid(z_sm / 0.015)
    low_smooth_min = sp_sm * sp_sm
    d_low_smooth_min = -2.0 * sp_sm * sig_sm * pi

    loss = (
        UNIFORMITY_WEIGHT * uniformity
        + POINTWISE_LOW_WEIGHT * low_pointwise
        + SMOOTH_MIN_WEIGHT * low_smooth_min
    )

    dJdB = (
        UNIFORMITY_WEIGHT * d_uniformity
        + POINTWISE_LOW_WEIGHT * d_low_pointwise
        + SMOOTH_MIN_WEIGHT * d_low_smooth_min
    )

    return loss, mu, std, smooth_min, uniformity, dJdB


@jax.jit
def regularization_and_grad_jax(
    xy_params: jnp.ndarray,
    init_xy_params: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    xy = xy_params.reshape((N_LAMPS, 2))
    init_xy = init_xy_params.reshape((N_LAMPS, 2))

    grad_xy = jnp.zeros_like(xy)

    # Motion penalty.
    motion_diff = xy - init_xy
    motion_penalty = LAMP_MOTION_REG * jnp.mean(motion_diff * motion_diff)
    grad_xy = grad_xy + (2.0 * LAMP_MOTION_REG / motion_diff.size) * motion_diff

    # Separation penalty.
    # IMPORTANT:
    # Do not use jnp.arange(i + 1, N_LAMPS) inside lax.scan, because i is a
    # tracer during JIT compilation and arange requires concrete bounds.
    # Use a fixed-size vectorised upper-triangular mask instead.
    rij = xy[:, None, :] - xy[None, :, :]                         # (M, M, 2)
    dij = jnp.sqrt(jnp.sum(rij * rij, axis=-1) + 1.0e-12)         # (M, M)

    pair_mask = jnp.triu(
        jnp.ones((N_LAMPS, N_LAMPS), dtype=jnp.float32),
        k=1,
    )

    arg = MIN_LAMP_DISTANCE - dij
    sp = 0.06 * jnp.logaddexp(0.0, arg / 0.06)
    sig = jax.nn.sigmoid(arg / 0.06)
    phi = sp * sp

    sep_sum = jnp.sum(pair_mask * phi)
    count = 0.5 * N_LAMPS * (N_LAMPS - 1)

    dphi_dd_factor = -2.0 * sp * sig / (dij + 1.0e-12)
    g_pair = dphi_dd_factor[:, :, None] * rij                    # grad wrt first point

    # For pair (i, j), i<j:
    #   grad_i += g_pair[i,j]
    #   grad_j -= g_pair[i,j]
    sep_grad_xy = (
        jnp.sum(pair_mask[:, :, None] * g_pair, axis=1)
        - jnp.sum(pair_mask[:, :, None] * g_pair, axis=0)
    )

    sep_scale = LAMP_SEPARATION_REG / jnp.maximum(count, 1.0)
    sep_penalty = sep_scale * sep_sum
    grad_xy = grad_xy + sep_scale * sep_grad_xy

    # Wall penalty.
    x = xy[:, 0]
    y = xy[:, 1]
    x_low = -0.5 * FACTORY_LENGTH + LAMP_X_MARGIN
    x_high = 0.5 * FACTORY_LENGTH - LAMP_X_MARGIN
    y_low = -0.5 * FACTORY_WIDTH + LAMP_Y_MARGIN
    y_high = 0.5 * FACTORY_WIDTH - LAMP_Y_MARGIN

    wall_terms = (
        (x_low - x, -1.0, 0),
        (x - x_high, 1.0, 0),
        (y_low - y, -1.0, 1),
        (y - y_high, 1.0, 1),
    )

    wall_raw_sum = jnp.array(0.0, dtype=jnp.float32)
    for arg, sign, comp in wall_terms:
        sp = 0.05 * jnp.logaddexp(0.0, arg / 0.05)
        sig = jax.nn.sigmoid(arg / 0.05)
        wall_raw_sum = wall_raw_sum + jnp.sum(sp * sp)
        update = WALL_PENALTY_COEFF / N_LAMPS * 2.0 * sp * sig * sign
        grad_xy = grad_xy.at[:, comp].add(update)

    wall_penalty = WALL_PENALTY_COEFF * wall_raw_sum / N_LAMPS

    reg = motion_penalty + sep_penalty + wall_penalty
    return reg, grad_xy.reshape(-1)


# ============================================================
# 9. GPU optimisation step
# ============================================================

@jax.jit
def one_step_gpu(
    xy_params: jnp.ndarray,
    init_xy_params: jnp.ndarray,
    m_adam: jnp.ndarray,
    v_adam: jnp.ndarray,
    t_index: jnp.ndarray,
    A: jnp.ndarray,
    A_T: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
    target_weights: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, tuple[jnp.ndarray, ...]]:
    b = analytic_rhs_jax(
        xy_params,
        centers,
        normals,
        rho,
        sphere_centers,
        sphere_radii,
    )

    B = jnp.linalg.solve(A, b)

    loss_state, mean_B, std_B, smooth_min_B, uniformity, dJdB = objective_and_dJdB_jax(
        B,
        target_weights,
    )

    lam = jnp.linalg.solve(A_T, dJdB)

    grad_rhs = analytic_rhs_jt_lambda_jax(
        xy_params,
        lam,
        centers,
        normals,
        rho,
        sphere_centers,
        sphere_radii,
    )

    reg, grad_reg = regularization_and_grad_jax(xy_params, init_xy_params)

    grad = grad_rhs + grad_reg
    loss_total = loss_state + reg

    beta1 = jnp.array(0.9, dtype=jnp.float32)
    beta2 = jnp.array(0.999, dtype=jnp.float32)
    eps_adam = jnp.array(1.0e-8, dtype=jnp.float32)

    m_new = beta1 * m_adam + (1.0 - beta1) * grad
    v_new = beta2 * v_adam + (1.0 - beta2) * (grad * grad)

    t_float = t_index.astype(jnp.float32) + 1.0
    mhat = m_new / (1.0 - beta1 ** t_float)
    vhat = v_new / (1.0 - beta2 ** t_float)

    xy_new = xy_params - LEARNING_RATE * mhat / (jnp.sqrt(vhat) + eps_adam)
    xy_new = project_xy_to_factory_jax(xy_new)

    metrics = (
        loss_total,
        loss_state,
        reg,
        mean_B,
        std_B,
        smooth_min_B,
        uniformity,
    )
    return xy_new, m_new, v_new, metrics


def optimize_xy_gpu(
    A: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
    target_weights: jnp.ndarray,
    init_xy_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    xy = jnp.asarray(init_xy_np, dtype=jnp.float32)
    init_xy = jnp.asarray(init_xy_np, dtype=jnp.float32)

    m_adam = jnp.zeros_like(xy)
    v_adam = jnp.zeros_like(xy)
    A_T = A.T

    history = []

    print("Using GPU/JAX analytic RHS J^T lambda.")
    print("No jax.grad/jax.vjp is used for the RHS visibility model.")
    print(f"Fixed lamp count: {N_LAMPS}")
    print(f"PATCH_CHUNK_SIZE={PATCH_CHUNK_SIZE}, SPHERE_CHUNK_SIZE={SPHERE_CHUNK_SIZE}")

    print("Compiling first GPU optimisation step...")
    t_compile0 = time.perf_counter()
    xy, m_adam, v_adam, metrics = one_step_gpu(
        xy,
        init_xy,
        m_adam,
        v_adam,
        jnp.array(0, dtype=jnp.int32),
        A,
        A_T,
        centers,
        normals,
        rho,
        sphere_centers,
        sphere_radii,
        target_weights,
    )
    xy.block_until_ready()
    t_compile1 = time.perf_counter()
    print(f"First one_step call including JAX compile: {t_compile1 - t_compile0:.3f} s")

    metrics_np = [float(np.asarray(x)) for x in metrics]
    history.append([0, *metrics_np, *np.asarray(xy)])

    print(
        f"iter={0:04d}, "
        f"loss={metrics_np[0]: .6e}, "
        f"mean={metrics_np[3]: .6e}, "
        f"std={metrics_np[4]: .6e}, "
        f"smooth_min={metrics_np[5]: .6e}"
    )

    t_iter0 = time.perf_counter()

    for it in range(1, N_STEPS):
        xy, m_adam, v_adam, metrics = one_step_gpu(
            xy,
            init_xy,
            m_adam,
            v_adam,
            jnp.array(it, dtype=jnp.int32),
            A,
            A_T,
            centers,
            normals,
            rho,
            sphere_centers,
            sphere_radii,
            target_weights,
        )

        if it % PRINT_EVERY == 0 or it == N_STEPS - 1:
            xy.block_until_ready()
            metrics_np = [float(np.asarray(x)) for x in metrics]
            print(
                f"iter={it:04d}, "
                f"loss={metrics_np[0]: .6e}, "
                f"mean={metrics_np[3]: .6e}, "
                f"std={metrics_np[4]: .6e}, "
                f"smooth_min={metrics_np[5]: .6e}"
            )
        else:
            metrics_np = [float(np.asarray(x)) for x in metrics]

        history.append([it, *metrics_np, *np.asarray(xy)])

    xy.block_until_ready()
    t_iter1 = time.perf_counter()
    print(f"GPU optimisation loop excluding initial compilation: {t_iter1 - t_iter0:.3f} s")
    print(f"Average time per iteration after compilation: {(t_iter1 - t_iter0) / max(N_STEPS - 1, 1):.5f} s")

    return np.asarray(xy, dtype=np.float32), np.asarray(history, dtype=np.float64)


# ============================================================
# 10. CPU wrappers for post-processing values
# ============================================================

def compute_state_gpu(
    xy_np: np.ndarray,
    A: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> np.ndarray:
    b = analytic_rhs_jax(
        jnp.asarray(xy_np, dtype=jnp.float32),
        centers,
        normals,
        rho,
        sphere_centers,
        sphere_radii,
    )
    B = jnp.linalg.solve(A, b)
    B.block_until_ready()
    return np.asarray(B, dtype=np.float32)


# ============================================================
# 11. Saving utilities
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
    init_lamps = xy_params_to_lamps_np(init_xy)
    opt_lamps = xy_params_to_lamps_np(opt_xy)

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
# 12. Plotting utilities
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
    init_lamps = xy_params_to_lamps_np(init_xy)
    opt_lamps = xy_params_to_lamps_np(opt_xy)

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
# 13. Main driver
# ============================================================

def main() -> None:
    print("JAX devices:", jax.devices())
    print("Default backend:", jax.default_backend())
    print("Lamp activation: disabled")
    print(f"Fixed number of lamps: {N_LAMPS}")

    if jax.default_backend() != "gpu":
        print("WARNING: JAX default backend is not GPU. The script will run, but not on GPU.")

    # -----------------------------
    # CPU geometry preprocessing
    # -----------------------------
    t0 = time.perf_counter()
    vertices, triangles, tags = create_factory_mesh()
    reference_point = np.array([0.0, 0.0, 0.45 * float(SIDE_WALL_HEIGHT)], dtype=np.float32)
    centers_np, normals_np, areas_np = triangle_geometry(vertices, triangles, reference_point)
    t1 = time.perf_counter()

    sphere_centers_np, sphere_radii_np, sphere_names = build_factory_occluder_spheres()
    t2 = time.perf_counter()

    # Pad patch arrays so JAX chunking can use static chunk sizes.
    N_raw = len(centers_np)
    N_pad = int(np.ceil(N_raw / PATCH_CHUNK_SIZE) * PATCH_CHUNK_SIZE)
    pad_n = N_pad - N_raw

    if pad_n > 0:
        centers_pad = np.pad(centers_np, ((0, pad_n), (0, 0)), mode="edge")
        normals_pad = np.pad(normals_np, ((0, pad_n), (0, 0)), mode="edge")
        areas_pad = np.pad(areas_np, (0, pad_n), mode="constant", constant_values=0.0)
        tags_pad = np.concatenate([tags, np.array(["padding"] * pad_n, dtype=object)])
    else:
        centers_pad = centers_np
        normals_pad = normals_np
        areas_pad = areas_np
        tags_pad = tags

    # Pad sphere arrays so JAX sphere chunks are static.
    S_raw = len(sphere_centers_np)
    S_pad = int(np.ceil(S_raw / SPHERE_CHUNK_SIZE) * SPHERE_CHUNK_SIZE)
    sphere_pad_n = S_pad - S_raw
    if sphere_pad_n > 0:
        sphere_centers_pad = np.pad(sphere_centers_np, ((0, sphere_pad_n), (0, 0)), mode="edge")
        sphere_radii_pad = np.pad(sphere_radii_np, (0, sphere_pad_n), mode="constant", constant_values=-1.0e6)
    else:
        sphere_centers_pad = sphere_centers_np
        sphere_radii_pad = sphere_radii_np

    print(f"Number of triangular radiosity patches: {N_raw}")
    print(f"Padded patch count for GPU chunks: {N_pad}")
    print(f"Number of dense equal-radius occluder spheres: {S_raw}")
    print(f"Padded dense-sphere count for GPU chunks: {S_pad}")
    print(f"Mesh construction time: {t1 - t0:.3f} s")
    print(f"Occluder sphere construction time: {t2 - t1:.3f} s")

    # Reflectivity.
    rho_np = np.full(N_pad, 0.64, dtype=np.float32)
    rho_np[tags_pad == "floor"] = 0.46
    rho_np[tags_pad == "side_wall"] = 0.70
    rho_np[tags_pad == "end_wall"] = 0.68
    rho_np[tags_pad == "semi_cyl_roof"] = 0.74
    rho_np[tags_pad == "roof_end_cap"] = 0.70
    rho_np[tags_pad == "padding"] = 0.0

    target_weights_raw = make_target_weights(centers_np, tags)
    if not np.any(target_weights_raw > 0.0):
        raise RuntimeError("No target floor patches found.")

    if pad_n > 0:
        target_weights_np = np.pad(target_weights_raw, (0, pad_n), mode="constant", constant_values=0.0)
    else:
        target_weights_np = target_weights_raw

    # -----------------------------
    # Move arrays to GPU
    # -----------------------------
    centers = jnp.asarray(centers_pad, dtype=jnp.float32)
    normals = jnp.asarray(normals_pad, dtype=jnp.float32)
    areas = jnp.asarray(areas_pad, dtype=jnp.float32)
    rho = jnp.asarray(rho_np, dtype=jnp.float32)
    sphere_centers = jnp.asarray(sphere_centers_pad, dtype=jnp.float32)
    sphere_radii = jnp.asarray(sphere_radii_pad, dtype=jnp.float32)
    target_weights = jnp.asarray(target_weights_np, dtype=jnp.float32)

    print("Building dense form-factor matrix A on JAX backend...")
    tF0 = time.perf_counter()
    F = build_form_factor_matrix_no_visibility(centers, normals, areas)
    F.block_until_ready()
    A = jnp.eye(N_pad, dtype=jnp.float32) - jnp.diag(rho) @ F
    A.block_until_ready()
    tF1 = time.perf_counter()
    print(f"Form-factor/A construction time: {tF1 - tF0:.3f} s")

    print("Target definition:")
    print("  target region: entire working floor with a small wall margin")
    print(f"  target floor patches = {int(np.sum(target_weights_raw > 0.0))}")
    print(f"  prescribed smooth-min floor radiosity threshold = {float(TARGET_MIN_RADIOSITY):.6f}")
    print("  objective terms: uniformity + low-brightness penalties + position regularisation")
    print("  no lamp activation / no lamp-count penalty")

    init_xy_np = make_initial_params()
    init_lamps_np = xy_params_to_lamps_np(init_xy_np)

    print("Solving initial state on JAX backend...")
    tS0 = time.perf_counter()
    B_initial_pad = compute_state_gpu(
        init_xy_np,
        A,
        centers,
        normals,
        rho,
        sphere_centers,
        sphere_radii,
    )
    tS1 = time.perf_counter()
    B_initial_np = B_initial_pad[:N_raw]

    init_loss, init_mean, init_std, init_smooth_min, init_uniformity, _ = [
        np.asarray(x) for x in objective_and_dJdB_jax(
            jnp.asarray(B_initial_pad, dtype=jnp.float32),
            target_weights,
        )
    ]

    print(f"Initial solve time including possible JAX compile: {tS1 - tS0:.3f} s")
    print(
        f"Initial floor metrics: mean={float(init_mean):.6e}, "
        f"std={float(init_std):.6e}, smooth_min={float(init_smooth_min):.6e}, "
        f"uniformity={float(init_uniformity):.6e}"
    )

    print("Optimising 30 fixed-count lamp x-y positions on GPU...")
    opt_xy_np, history = optimize_xy_gpu(
        A,
        centers,
        normals,
        rho,
        sphere_centers,
        sphere_radii,
        target_weights,
        init_xy_np,
    )

    opt_lamps_np = xy_params_to_lamps_np(opt_xy_np)

    print("Solving optimized state on JAX backend...")
    B_opt_pad = compute_state_gpu(
        opt_xy_np,
        A,
        centers,
        normals,
        rho,
        sphere_centers,
        sphere_radii,
    )
    B_opt_np = B_opt_pad[:N_raw]

    opt_loss, opt_mean, opt_std, opt_smooth_min, opt_uniformity, _ = [
        np.asarray(x) for x in objective_and_dJdB_jax(
            jnp.asarray(B_opt_pad, dtype=jnp.float32),
            target_weights,
        )
    ]

    print(
        f"Optimized floor metrics: mean={float(opt_mean):.6e}, "
        f"std={float(opt_std):.6e}, smooth_min={float(opt_smooth_min):.6e}, "
        f"uniformity={float(opt_uniformity):.6e}"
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
        target_weights_raw,
    )
    save_patch_csv(
        OUT_DIR / "patch_solution_optimized.csv",
        centers_np,
        normals_np,
        areas_np,
        tags,
        B_opt_np,
        target_weights_raw,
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
        rho=rho_np[:N_raw],
        B_initial=B_initial_np,
        B_optimized=B_opt_np,
        target_weights=target_weights_raw,
        initial_xy_params=init_xy_np,
        optimized_xy_params=opt_xy_np,
        initial_lamp_positions=init_lamps_np,
        optimized_lamp_positions=opt_lamps_np,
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
        jax_backend=jax.default_backend(),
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
        init_lamps_np,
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
        opt_lamps_np,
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
