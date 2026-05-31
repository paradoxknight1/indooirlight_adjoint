#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Complex factory radiosity optimisation with multiscale spherical occluder envelopes.

Based on the previous pure-computation JAX radiosity script, but extended to:

1. Factory geometry:
   - rectangular floor
   - four rectangular side walls
   - semi-cylindrical roof, extruded along x
   - optional end-wall semi-disk closures

2. Complex industrial occluders:
   - cylindrical tanks / columns
   - rectangular machines / racks / conveyors
   - perforated table board with circular holes
   - all occluders are converted to many sphere envelopes for differentiable visibility

3. Lamp model:
   - 50 candidate lamps
   - each lamp has optimised x-y position
   - lamp z follows the semi-cylindrical roof underside
   - each lamp has a differentiable activation gate
       gate_m = sigmoid(alpha_m / ACTIVATION_TEMPERATURE)
   - redundant lamps can be suppressed by the activation penalty

4. Objective:
   - make floor radiosity as uniform as possible
   - enforce the minimum floor radiosity above a prescribed threshold
   - penalise the number of activated lamps

Outputs
-------
results_factory_many_spheres/
    convergence.csv
    optimized_lamps.csv
    occluder_spheres.csv
    patch_solution_initial.csv
    patch_solution_optimized.csv
    solution.npz
    convergence_metrics.png/.pdf/.svg
    lamp_activation.png
    lamp_positions_initial_optimized.png
    floor_radiosity_initial.png
    floor_radiosity_optimized.png

Run
---
    python factory_many_sphere_occluders_active_lamps.py

Notes
-----
The dense radiosity matrix construction is still O(N^2), and the dense solve is
still expensive. Start from the default resolution below. After validating the
case, increase NX_FLOOR / NY_FLOOR / N_THETA_ROOF / N_X_ROOF gradually.

By default, only direct lamp-to-patch visibility uses the spherical occluder
envelopes. Patch-to-patch occlusion is disabled because it would require
O(N_patch^2 * N_spheres) visibility evaluation.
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

OUT_DIR = Path("results_factory_analytic_jt_lambda")
OUT_DIR.mkdir(exist_ok=True)

jax.config.update("jax_enable_x64", False)

# -----------------------------
# Factory geometry
# -----------------------------
FACTORY_LENGTH = np.float32(18.0)       # x direction
FACTORY_WIDTH = np.float32(10.0)        # y direction
SIDE_WALL_HEIGHT = np.float32(5.0)
ROOF_RADIUS = np.float32(FACTORY_WIDTH / 2.0)
ROOF_CENTER_Z = SIDE_WALL_HEIGHT
ROOF_PEAK_Z = SIDE_WALL_HEIGHT + ROOF_RADIUS

# Mesh resolution. Keep moderate for dense radiosity.
NX_FLOOR = 22
NY_FLOOR = 12
NZ_SIDE = 8
N_THETA_ROOF = 12
N_X_ROOF = 22
N_END_RADIAL = 6
N_END_THETA = 12

# -----------------------------
# Candidate lamp settings
# -----------------------------
N_LAMPS = 50
LAMP_INTENSITY_FIXED = np.float32(1.0)
LAMP_HANG_OFFSET = np.float32(0.45)     # lamp z = roof underside - offset
LAMP_Y_MARGIN = np.float32(0.65)
LAMP_X_MARGIN = np.float32(0.85)

ACTIVATION_TEMPERATURE = np.float32(0.50)
INITIAL_GATE = np.float32(0.80)
ACTIVE_GATE_THRESHOLD = 0.50

# -----------------------------
# Objective
# -----------------------------
TARGET_MIN_RADIOSITY = np.float32(0.035)

UNIFORMITY_WEIGHT = np.float32(1.00)
POINTWISE_LOW_WEIGHT = np.float32(15.0)
SMOOTH_MIN_WEIGHT = np.float32(25.0)
SMOOTH_MIN_TAU = np.float32(0.020)

# Penalty used to reduce lamp count.
ACTIVE_COUNT_REG = np.float32(4.0e-3)
BINARY_GATE_REG = np.float32(2.0e-3)

# Position regularisation.
LAMP_MOTION_REG = np.float32(5.0e-4)
LAMP_SEPARATION_REG = np.float32(3.0e-3)
MIN_LAMP_DISTANCE = np.float32(0.75)
WALL_PENALTY_COEFF = np.float32(5.0e-3)

# Optimisation.
N_STEPS = 360
LEARNING_RATE = np.float32(0.035)
PRINT_EVERY = 20

# Chunk sizes for analytic RHS and analytic J^T lambda.
# Smaller chunks reduce memory; larger chunks are faster.
PATCH_CHUNK_SIZE = 128
SPHERE_CHUNK_SIZE = 32

# Smooth functions.
EPS_COS = np.float32(1.0e-2)

# Soft visibility.
# A large number of spheres should not use a product over all sphere visibilities,
# because many almost-one terms still attenuate the result. We therefore use a
# smooth minimum over the signed distances to all spheres.
EPS_VISIBILITY = np.float32(0.065)
SOFTMIN_OCC_TAU = np.float32(0.060)

# Patch-to-patch occlusion is intentionally disabled by default.
USE_PATCH_TO_PATCH_OCCLUSION = False


# ============================================================
# 1. Smooth helper functions
# ============================================================

def softplus(x: jnp.ndarray, eps: float = 1.0e-2) -> jnp.ndarray:
    return eps * jnp.logaddexp(0.0, x / eps)


def safe_norm(x: jnp.ndarray, axis: int = -1, eps: float = 1.0e-12) -> jnp.ndarray:
    return jnp.sqrt(jnp.sum(x * x, axis=axis) + eps)


def sigmoid_gate(alpha: jnp.ndarray) -> jnp.ndarray:
    return jax.nn.sigmoid(alpha / ACTIVATION_TEMPERATURE)


def inverse_initial_gate(g: float) -> float:
    g = float(np.clip(g, 1.0e-4, 1.0 - 1.0e-4))
    return float(ACTIVATION_TEMPERATURE) * np.log(g / (1.0 - g))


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
    """
    Compute triangle centres, inward-facing normals and areas.

    The orientation of triangle vertices is not trusted. Normals are flipped
    so that they point approximately toward reference_point, which is chosen
    inside the factory.
    """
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
# 3. Factory mesh: rectangle + semi-cylindrical roof
# ============================================================

def roof_z_from_y_np(y: np.ndarray | float) -> np.ndarray | float:
    y_arr = np.asarray(y, dtype=np.float32)
    inside = np.maximum(float(ROOF_RADIUS) ** 2 - y_arr * y_arr, 1.0e-8)
    return float(ROOF_CENTER_Z) + np.sqrt(inside)


def create_factory_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a closed-ish factory shell:
        floor
        four rectangular side walls up to SIDE_WALL_HEIGHT
        semi-cylindrical roof
        two semi-disk end roof caps
    """
    vertices: list = []
    triangles: list = []
    tags: list[str] = []

    L = float(FACTORY_LENGTH)
    W = float(FACTORY_WIDTH)
    Hs = float(SIDE_WALL_HEIGHT)
    Rr = float(ROOF_RADIUS)

    x_values = np.linspace(-L / 2.0, L / 2.0, NX_FLOOR + 1, dtype=np.float32)
    y_values = np.linspace(-W / 2.0, W / 2.0, NY_FLOOR + 1, dtype=np.float32)

    # -----------------------------
    # Floor
    # -----------------------------
    for i in range(NX_FLOOR):
        for j in range(NY_FLOOR):
            x0, x1 = x_values[i], x_values[i + 1]
            y0, y1 = y_values[j], y_values[j + 1]
            p00 = [x0, y0, 0.0]
            p10 = [x1, y0, 0.0]
            p11 = [x1, y1, 0.0]
            p01 = [x0, y1, 0.0]
            add_quad(vertices, triangles, tags, p00, p10, p11, p01, "floor")

    # -----------------------------
    # Long side walls y = +/- W/2
    # -----------------------------
    z_values = np.linspace(0.0, Hs, NZ_SIDE + 1, dtype=np.float32)
    for side_y in [-W / 2.0, W / 2.0]:
        for i in range(NX_FLOOR):
            for k in range(NZ_SIDE):
                x0, x1 = x_values[i], x_values[i + 1]
                z0, z1 = z_values[k], z_values[k + 1]
                p00 = [x0, side_y, z0]
                p10 = [x1, side_y, z0]
                p11 = [x1, side_y, z1]
                p01 = [x0, side_y, z1]
                add_quad(vertices, triangles, tags, p00, p10, p11, p01, "side_wall")

    # -----------------------------
    # End rectangular walls x = +/- L/2
    # -----------------------------
    for end_x in [-L / 2.0, L / 2.0]:
        for j in range(NY_FLOOR):
            for k in range(NZ_SIDE):
                y0, y1 = y_values[j], y_values[j + 1]
                z0, z1 = z_values[k], z_values[k + 1]
                p00 = [end_x, y0, z0]
                p10 = [end_x, y1, z0]
                p11 = [end_x, y1, z1]
                p01 = [end_x, y0, z1]
                add_quad(vertices, triangles, tags, p00, p10, p11, p01, "end_wall")

    # -----------------------------
    # Semi-cylindrical roof, extruded along x.
    # Parameter theta: pi -> 0 maps y=-R..R, z=Hs..Hs.
    # -----------------------------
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

            p00 = [x0, y0, z0]
            p10 = [x1, y0, z0]
            p11 = [x1, y1, z1]
            p01 = [x0, y1, z1]
            add_quad(vertices, triangles, tags, p00, p10, p11, p01, "semi_cyl_roof")

    # -----------------------------
    # Semi-disk roof caps at two x ends.
    # These close the roof cross-section above the end rectangular wall.
    # -----------------------------
    radial_values = np.linspace(0.0, Rr, N_END_RADIAL + 1, dtype=np.float32)
    for end_x in [-L / 2.0, L / 2.0]:
        for ir in range(N_END_RADIAL):
            r0, r1 = radial_values[ir], radial_values[ir + 1]
            for jt in range(N_END_THETA):
                th0 = np.pi - jt * np.pi / N_END_THETA
                th1 = np.pi - (jt + 1) * np.pi / N_END_THETA

                if ir == 0:
                    center = [end_x, 0.0, Hs]
                    p1 = [end_x, r1 * np.cos(th0), Hs + r1 * np.sin(th0)]
                    p2 = [end_x, r1 * np.cos(th1), Hs + r1 * np.sin(th1)]
                    add_triangle(vertices, triangles, tags, center, p1, p2, "roof_end_cap")
                else:
                    p00 = [end_x, r0 * np.cos(th0), Hs + r0 * np.sin(th0)]
                    p10 = [end_x, r1 * np.cos(th0), Hs + r1 * np.sin(th0)]
                    p11 = [end_x, r1 * np.cos(th1), Hs + r1 * np.sin(th1)]
                    p01 = [end_x, r0 * np.cos(th1), Hs + r0 * np.sin(th1)]
                    add_quad(vertices, triangles, tags, p00, p10, p11, p01, "roof_end_cap")

    return (
        np.asarray(vertices, dtype=np.float32),
        np.asarray(triangles, dtype=np.int32),
        np.asarray(tags, dtype=object),
    )


# ============================================================
# 4. Occluder-to-sphere-envelope construction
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


def add_box_sphere_envelope(
    centers: list,
    radii: list,
    names: list,
    box_min,
    box_max,
    spacing: float,
    name: str,
) -> None:
    """
    Convert an axis-aligned rectangular solid into a dense sphere envelope.
    """
    box_min = np.asarray(box_min, dtype=np.float32)
    box_max = np.asarray(box_max, dtype=np.float32)

    xs = np.arange(box_min[0], box_max[0] + 0.5 * spacing, spacing, dtype=np.float32)
    ys = np.arange(box_min[1], box_max[1] + 0.5 * spacing, spacing, dtype=np.float32)
    zs = np.arange(box_min[2], box_max[2] + 0.5 * spacing, spacing, dtype=np.float32)

    # Radius large enough to overlap neighbouring spheres and cover cell corners.
    r = 0.88 * np.sqrt(3.0) * spacing / 2.0

    for x in xs:
        for y in ys:
            for z in zs:
                append_sphere(centers, radii, names, [x, y, z], r, name)


def add_vertical_cylinder_sphere_envelope(
    centers: list,
    radii: list,
    names: list,
    xy_center,
    radius: float,
    z_min: float,
    z_max: float,
    spacing_z: float,
    name: str,
) -> None:
    """
    Approximate a vertical cylinder by a chain of overlapping spheres.
    """
    xy_center = np.asarray(xy_center, dtype=np.float32)
    z_values = np.arange(z_min + 0.5 * spacing_z, z_max, spacing_z, dtype=np.float32)
    if len(z_values) == 0:
        z_values = np.asarray([(z_min + z_max) * 0.5], dtype=np.float32)

    for z in z_values:
        append_sphere(centers, radii, names, [xy_center[0], xy_center[1], z], radius, name)


def add_horizontal_cylinder_sphere_envelope(
    centers: list,
    radii: list,
    names: list,
    start,
    end,
    radius: float,
    spacing: float,
    name: str,
) -> None:
    """
    Approximate a pipe or beam by a chain of overlapping spheres.
    """
    start = np.asarray(start, dtype=np.float32)
    end = np.asarray(end, dtype=np.float32)
    length = np.linalg.norm(end - start)
    n = max(2, int(np.ceil(length / spacing)) + 1)

    for s in np.linspace(0.0, 1.0, n, dtype=np.float32):
        p = (1.0 - s) * start + s * end
        append_sphere(centers, radii, names, p, radius, name)


def add_perforated_table_sphere_envelope(
    centers: list,
    radii: list,
    names: list,
    center,
    size,
    hole_centers_local,
    hole_radius: float,
    spacing: float,
    name: str,
) -> None:
    """
    Convert a perforated rectangular table board into spheres, skipping
    spherical samples inside circular holes in the local x-y plane.
    """
    center = np.asarray(center, dtype=np.float32)
    size = np.asarray(size, dtype=np.float32)
    half = size / 2.0

    xs = np.arange(-half[0], half[0] + 0.5 * spacing, spacing, dtype=np.float32)
    ys = np.arange(-half[1], half[1] + 0.5 * spacing, spacing, dtype=np.float32)
    zs = np.arange(-half[2], half[2] + 0.5 * spacing, spacing, dtype=np.float32)

    hole_centers_local = [np.asarray(h, dtype=np.float32) for h in hole_centers_local]
    r_sphere = 0.88 * np.sqrt(3.0) * spacing / 2.0

    for x in xs:
        for y in ys:
            inside_hole = False
            for hc in hole_centers_local:
                if (x - hc[0]) ** 2 + (y - hc[1]) ** 2 <= hole_radius ** 2:
                    inside_hole = True
                    break

            if inside_hole:
                continue

            for z in zs:
                append_sphere(centers, radii, names, center + np.array([x, y, z], dtype=np.float32), r_sphere, name)


def build_factory_occluder_spheres() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a reduced multiscale sphere envelope for a complex factory.

    Design principle
    ----------------
    Do NOT densely fill every obstacle with small spheres. Instead use:

        1. large spheres for the global blocking volume;
        2. medium spheres for elongated parts;
        3. small spheres only where local shape detail matters:
           - table legs
           - perforated-board hole rims
           - thin overhead pipes

    The total number of spheres is intentionally kept below 100.

    This is more suitable for differentiable visibility because the cost of
    direct visibility is approximately:

        O(N_lamps * N_patches * N_spheres)

    A reduced sphere set also avoids excessive attenuation in the soft-min
    visibility model.
    """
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

    def add_box_multiscale(box_min, box_max, name, n_long=3, corner=False):
        """
        Approximate an axis-aligned rectangular machine by a small number of
        overlapping spheres along its major axis.

        For the purpose of lighting occlusion, this is usually better than
        trying to geometrically reconstruct all sharp edges, because the
        visibility function is already a smooth envelope model.
        """
        bmin = np.asarray(box_min, dtype=np.float32)
        bmax = np.asarray(box_max, dtype=np.float32)
        center = 0.5 * (bmin + bmax)
        size = bmax - bmin

        major_axis = int(np.argmax(size))
        half_minor = 0.5 * np.delete(size, major_axis)
        radius = 0.62 * float(np.linalg.norm(half_minor))

        if n_long <= 1:
            append_sphere(centers, radii, names, center, radius, name)
        else:
            start = center.copy()
            end = center.copy()
            start[major_axis] = bmin[major_axis] + radius * 0.50
            end[major_axis] = bmax[major_axis] - radius * 0.50
            add_chain(start, end, radius, n_long, name)

        # Optional small corner correction. Use sparingly.
        if corner:
            small_r = 0.28 * float(np.linalg.norm(size))
            z = bmax[2] - 0.20 * size[2]
            for x in [bmin[0], bmax[0]]:
                for y in [bmin[1], bmax[1]]:
                    append_sphere(
                        centers, radii, names,
                        (x, y, z),
                        small_r,
                        name + "_corner_correction",
                    )

    # ========================================================
    # 1. Large cylindrical tanks: 2 x 4 = 8 spheres
    # ========================================================
    add_vertical_chain(-5.7, -2.8, 0.55, 3.95, 0.78, 4, "vertical_cylindrical_tank_A")
    add_vertical_chain(-5.7,  2.8, 0.55, 3.95, 0.78, 4, "vertical_cylindrical_tank_B")

    # ========================================================
    # 2. Structural round columns: 8 x 3 = 24 spheres
    # ========================================================
    for x in [-7.5, -2.5, 2.5, 7.5]:
        for y in [-4.15, 4.15]:
            add_vertical_chain(x, y, 0.65, 4.35, 0.27, 3, "round_steel_column")

    # ========================================================
    # 3. Rectangular machines/racks: 3 + 3 + 3 = 9 spheres
    # ========================================================
    add_box_multiscale(
        box_min=(-2.6, -4.1, 0.00),
        box_max=( 1.2, -2.65, 1.75),
        name="rectangular_machine_block_A",
        n_long=3,
        corner=False,
    )
    add_box_multiscale(
        box_min=(2.8, -4.0, 0.00),
        box_max=(6.4, -2.55, 1.55),
        name="rectangular_machine_block_B",
        n_long=3,
        corner=False,
    )
    add_box_multiscale(
        box_min=(-1.4, 2.45, 0.00),
        box_max=(2.5, 3.95, 2.10),
        name="storage_rack_box",
        n_long=3,
        corner=False,
    )

    # ========================================================
    # 4. Long conveyor: 7 spheres
    # ========================================================
    add_chain(
        start=(-6.1, 0.0, 1.00),
        end=( 6.1, 0.0, 1.00),
        radius=0.58,
        n=7,
        name="long_rectangular_conveyor",
    )

    # ========================================================
    # 5. Perforated table: 4 board-corner spheres + 12 hole-rim
    #    spheres + 8 leg spheres = 24 spheres
    #
    #    The board itself is represented by four broad corner/edge spheres.
    #    The holes are represented by small rim spheres rather than being
    #    filled. This preserves the idea that there are open paths through
    #    the table, while still creating local obstruction around the plate.
    # ========================================================
    table_center = np.array([4.4, 2.0, 1.05], dtype=np.float32)
    table_size = np.array([3.3, 1.65, 0.18], dtype=np.float32)
    hx, hy, hz = 0.5 * table_size

    # Four board support/envelope spheres, not a dense filled plate.
    for sx in [-1.0, 1.0]:
        for sy in [-1.0, 1.0]:
            append_sphere(
                centers, radii, names,
                table_center + np.array([sx * 0.62 * hx, sy * 0.55 * hy, 0.0], dtype=np.float32),
                0.48,
                "perforated_table_board_coarse",
            )

    # Six holes, each with two small rim spheres.
    hole_centers = [
        (-0.95, -0.45),
        ( 0.00, -0.45),
        ( 0.95, -0.45),
        (-0.95,  0.45),
        ( 0.00,  0.45),
        ( 0.95,  0.45),
    ]
    for hx_local, hy_local in hole_centers:
        for sx in [-1.0, 1.0]:
            append_sphere(
                centers, radii, names,
                table_center + np.array(
                    [hx_local + sx * 0.25, hy_local, 0.02],
                    dtype=np.float32,
                ),
                0.13,
                "perforated_table_hole_rim",
            )

    # Four legs, each represented by two small spheres.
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

    # ========================================================
    # 6. Overhead pipes/ducts: 14 + 8 = 22 spheres
    # ========================================================
    add_chain(
        start=(-8.2, 0.0, 4.65),
        end=( 8.2, 0.0, 4.65),
        radius=0.20,
        n=14,
        name="overhead_pipe_x",
    )
    add_chain(
        start=(-3.0, -4.2, 4.35),
        end=(-3.0,  4.2, 4.35),
        radius=0.17,
        n=8,
        name="overhead_pipe_y",
    )

    sphere_centers = np.asarray(centers, dtype=np.float32)
    sphere_radii = np.asarray(radii, dtype=np.float32)
    sphere_names = np.asarray(names, dtype=object)

    # Hard safety check. If this fails, reduce n in the definitions above.
    if len(sphere_centers) > 100:
        raise RuntimeError(
            f"Too many occluder spheres: {len(sphere_centers)}. "
            "Reduce the multiscale envelope counts to keep <= 100."
        )

    print("Reduced multiscale occluder model:")
    print(f"  total spheres = {len(sphere_centers)} / 100")
    unique_names, counts = np.unique(sphere_names.astype(str), return_counts=True)
    for name, count in zip(unique_names, counts):
        print(f"  {name:36s}: {int(count):3d}")

    return sphere_centers, sphere_radii, sphere_names



# ============================================================
# 5. Initial lamp distribution and parameter transform
# ============================================================

def make_initial_lamp_grid() -> np.ndarray:
    """
    50 candidate lamps arranged as a 10 x 5 grid.
    Their z-coordinate is determined by the semi-cylindrical roof underside.
    """
    nx, ny = 10, 5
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


def xy_alpha_to_lamp_positions_and_gates(params: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    xy = params[: 2 * N_LAMPS].reshape((N_LAMPS, 2))
    alpha = params[2 * N_LAMPS : 3 * N_LAMPS]

    x = xy[:, 0]
    y = xy[:, 1]

    # Differentiable roof-following z position.
    y_safe = jnp.clip(
        y,
        -0.5 * FACTORY_WIDTH + LAMP_Y_MARGIN,
         0.5 * FACTORY_WIDTH - LAMP_Y_MARGIN,
    )
    roof_inside = jnp.maximum(ROOF_RADIUS * ROOF_RADIUS - y_safe * y_safe, 1.0e-8)
    z = ROOF_CENTER_Z + jnp.sqrt(roof_inside) - LAMP_HANG_OFFSET

    lamp_positions = jnp.stack([x, y, z], axis=1)
    gates = sigmoid_gate(alpha)
    return lamp_positions, gates


def project_params_to_factory(params_np: np.ndarray) -> np.ndarray:
    params_np = params_np.copy().astype(np.float32)

    xy = params_np[: 2 * N_LAMPS].reshape((N_LAMPS, 2))
    alpha = params_np[2 * N_LAMPS : 3 * N_LAMPS]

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

    # Avoid excessive logits. This prevents numerical saturation too early.
    alpha[:] = np.clip(alpha, -8.0, 8.0)

    params_np[: 2 * N_LAMPS] = xy.reshape(-1)
    params_np[2 * N_LAMPS : 3 * N_LAMPS] = alpha
    return params_np.astype(np.float32)


def make_initial_params() -> np.ndarray:
    xy0 = INIT_LAMP_POSITIONS[:, :2].reshape(-1).astype(np.float32)
    alpha0 = np.full(N_LAMPS, inverse_initial_gate(float(INITIAL_GATE)), dtype=np.float32)
    params0 = np.concatenate([xy0, alpha0], axis=0)
    return project_params_to_factory(params0)


# ============================================================
# 6. Differentiable visibility using many spheres
# ============================================================

def soft_visibility_lamp_to_patches_many_spheres(
    lamp_pos: jnp.ndarray,
    patch_centers: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    """
    Differentiable segment visibility from one lamp to all patches.

    For each segment lamp -> patch, compute the signed distance to every
    occluder sphere, then use a smooth minimum distance:
        d_min_soft = -tau log sum_k exp(-d_k/tau)

    The visibility is:
        V = sigmoid(d_min_soft / EPS_VISIBILITY)

    This is much more stable than multiplying hundreds of sphere visibilities.
    """
    p0 = lamp_pos
    p1 = patch_centers

    v = p1[:, None, :] - p0[None, None, :]
    c = sphere_centers[None, :, :]
    r_s = sphere_radii[None, :]

    denom = jnp.sum(v * v, axis=-1) + 1.0e-12
    t = jnp.sum((c - p0[None, None, :]) * v, axis=-1) / denom
    t = jnp.clip(t, 0.0, 1.0)

    closest = p0[None, None, :] + t[:, :, None] * v
    d = safe_norm(closest - c, axis=-1) - r_s

    d_soft_min = -SOFTMIN_OCC_TAU * jax.nn.logsumexp(-d / SOFTMIN_OCC_TAU, axis=1)
    return jax.nn.sigmoid(d_soft_min / EPS_VISIBILITY)


def soft_visibility_patch_to_patch_many_spheres(
    centers: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    """
    Expensive O(N_patch^2 * N_spheres) visibility matrix. Use only for small tests.
    """
    def one_row(xi):
        def one_col(xj):
            v = xj - xi
            c = sphere_centers
            denom = jnp.dot(v, v) + 1.0e-12
            t = jnp.sum((c - xi[None, :]) * v[None, :], axis=1) / denom
            t = jnp.clip(t, 0.0, 1.0)
            closest = xi[None, :] + t[:, None] * v[None, :]
            d = safe_norm(closest - c, axis=1) - sphere_radii
            d_soft_min = -SOFTMIN_OCC_TAU * jax.nn.logsumexp(-d / SOFTMIN_OCC_TAU)
            return jax.nn.sigmoid(d_soft_min / EPS_VISIBILITY)

        return jax.vmap(one_col)(centers)

    return jax.vmap(one_row)(centers)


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

    # Conservative row scaling to keep the linear system well-conditioned.
    row_sum = jnp.sum(F, axis=1, keepdims=True)
    scale = jnp.where(row_sum > 0.85, 0.85 / (row_sum + 1.0e-12), 1.0)
    return F * scale


def build_form_factor_matrix_with_sphere_visibility(
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    areas: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    F = build_form_factor_matrix_no_visibility(centers, normals, areas)
    V = soft_visibility_patch_to_patch_many_spheres(centers, sphere_centers, sphere_radii)
    F = F * V
    F = F.at[jnp.diag_indices(F.shape[0])].set(0.0)
    return F


def build_rhs_single_lamp(
    lamp_pos: jnp.ndarray,
    gate: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    s = lamp_pos[None, :] - centers
    r = safe_norm(s, axis=1)
    omega = s / r[:, None]

    cos_raw = jnp.sum(normals * omega, axis=1)
    cos_smooth = softplus(cos_raw, EPS_COS)

    visibility = soft_visibility_lamp_to_patches_many_spheres(
        lamp_pos, centers, sphere_centers, sphere_radii
    )

    direct = LAMP_INTENSITY_FIXED * gate * cos_smooth * visibility / (r * r + 1.0e-12)
    return rho * direct


def build_rhs_lamps_with_activation(
    params: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    lamp_positions, gates = xy_alpha_to_lamp_positions_and_gates(params)

    def one_lamp(pos, gate):
        return build_rhs_single_lamp(
            pos, gate, centers, normals, rho, sphere_centers, sphere_radii
        )

    rhs_each = jax.vmap(one_lamp)(lamp_positions, gates)
    return jnp.sum(rhs_each, axis=0)


@jax.jit
def solve_radiosity(A: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    return jnp.linalg.solve(A, b)



# ============================================================
# 8A. Fully analytic RHS and analytic J^T lambda
# ============================================================

def softplus_np(x: np.ndarray, eps: float = 1.0e-2) -> np.ndarray:
    return eps * np.logaddexp(0.0, x / eps)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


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


def params_to_numpy_lamps_analytic(params_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xy = params_np[: 2 * N_LAMPS].reshape((N_LAMPS, 2)).astype(np.float32)
    alpha = params_np[2 * N_LAMPS : 3 * N_LAMPS].astype(np.float32)

    z, dzdy = roof_z_and_dzdy_np(xy[:, 1])
    lamps = np.column_stack([xy[:, 0], xy[:, 1], z]).astype(np.float32)

    gates = sigmoid_np(alpha / float(ACTIVATION_TEMPERATURE)).astype(np.float32)
    dg_dalpha = (gates * (1.0 - gates) / float(ACTIVATION_TEMPERATURE)).astype(np.float32)

    return lamps, gates, dg_dalpha


def visibility_and_dvdp0_chunked_np(
    lamp_pos: np.ndarray,
    patch_centers: np.ndarray,
    sphere_centers: np.ndarray,
    sphere_radii: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Analytic soft-min sphere visibility and derivative with respect to lamp_pos.

    For each lamp-to-patch segment, compute

        d_soft = -tau log sum_k exp(-d_k/tau)
        V      = sigmoid(d_soft / eps_v)

    and

        dV / d lamp_pos.

    The derivative of the segment-to-sphere distance uses the exact derivative
    for the unclipped projection 0 < t < 1, and endpoint subgradients for
    clipped t = 0 or t = 1.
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
    params_np: np.ndarray,
    centers_np: np.ndarray,
    normals_np: np.ndarray,
    rho_np: np.ndarray,
    sphere_centers_np: np.ndarray,
    sphere_radii_np: np.ndarray,
) -> np.ndarray:
    lamps, gates, _ = params_to_numpy_lamps_analytic(params_np)

    N = centers_np.shape[0]
    b = np.zeros(N, dtype=np.float32)

    for m in range(N_LAMPS):
        lamp = lamps[m]
        gate = gates[m]

        if gate < 1.0e-5:
            continue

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
                * gate
                * C
                * V
                / r2
            ).astype(np.float32)

    return b


def analytic_rhs_jt_lambda_np(
    params_np: np.ndarray,
    lam_np: np.ndarray,
    centers_np: np.ndarray,
    normals_np: np.ndarray,
    rho_np: np.ndarray,
    sphere_centers_np: np.ndarray,
    sphere_radii_np: np.ndarray,
) -> np.ndarray:
    """
    Compute (db/dp)^T lambda analytically.

    This is the direct replacement for:

        b, pullback = jax.vjp(rhs_from_params, params)
        grad_params = pullback(lambda)[0]
    """
    lamps, gates, dg_dalpha = params_to_numpy_lamps_analytic(params_np)
    xy = params_np[: 2 * N_LAMPS].reshape((N_LAMPS, 2)).astype(np.float32)
    _, dzdy = roof_z_and_dzdy_np(xy[:, 1])

    N = centers_np.shape[0]
    grad_xy = np.zeros((N_LAMPS, 2), dtype=np.float32)
    grad_alpha = np.zeros(N_LAMPS, dtype=np.float32)

    for m in range(N_LAMPS):
        lamp = lamps[m]
        gate = gates[m]
        dgda = dg_dalpha[m]

        if gate < 1.0e-7 and dgda < 1.0e-7:
            continue

        grad_lamp_3d = np.zeros(3, dtype=np.float32)
        grad_alpha_m = np.float32(0.0)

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
                * gate
                * (
                    dC_dlamp * V[:, None] * inv_r2[:, None]
                    + C[:, None] * dV_dlamp * inv_r2[:, None]
                    + C[:, None] * V[:, None] * d_inv_r2_dlamp
                )
            )

            grad_lamp_3d += np.sum(lam_c[:, None] * db_dlamp, axis=0).astype(np.float32)

            db_dalpha = base * dgda * C * V * inv_r2
            grad_alpha_m += np.sum(lam_c * db_dalpha).astype(np.float32)

        grad_xy[m, 0] += grad_lamp_3d[0]
        grad_xy[m, 1] += grad_lamp_3d[1] + grad_lamp_3d[2] * dzdy[m]
        grad_alpha[m] += grad_alpha_m

    return np.concatenate([grad_xy.reshape(-1), grad_alpha], axis=0).astype(np.float32)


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
    params_np: np.ndarray,
    init_params_np: np.ndarray,
) -> tuple[float, np.ndarray]:
    params = params_np.astype(np.float32)
    init_params = init_params_np.astype(np.float32)

    xy = params[: 2 * N_LAMPS].reshape((N_LAMPS, 2))
    init_xy = init_params[: 2 * N_LAMPS].reshape((N_LAMPS, 2))
    alpha = params[2 * N_LAMPS : 3 * N_LAMPS]

    gates = sigmoid_np(alpha / float(ACTIVATION_TEMPERATURE)).astype(np.float32)
    dgda = (gates * (1.0 - gates) / float(ACTIVATION_TEMPERATURE)).astype(np.float32)

    grad_xy = np.zeros_like(xy, dtype=np.float32)
    grad_alpha = np.zeros_like(alpha, dtype=np.float32)

    motion_diff = xy - init_xy
    motion_penalty = float(LAMP_MOTION_REG) * float(np.mean(motion_diff * motion_diff))
    grad_xy += (2.0 * float(LAMP_MOTION_REG) / motion_diff.size) * motion_diff

    sep_penalty_sum = 0.0
    sep_grad_xy = np.zeros_like(xy, dtype=np.float32)
    sep_grad_alpha = np.zeros_like(alpha, dtype=np.float32)
    count = 0

    for i in range(N_LAMPS):
        for j in range(i + 1, N_LAMPS):
            rij = xy[i] - xy[j]
            dij = float(np.sqrt(np.sum(rij * rij) + 1.0e-12))
            arg = float(MIN_LAMP_DISTANCE) - dij
            sp = float(softplus_np(np.asarray(arg, dtype=np.float32), eps=0.06))
            sig = float(sigmoid_np(np.asarray(arg / 0.06, dtype=np.float32)))
            active_pair = float(gates[i] * gates[j])

            phi = sp * sp
            sep_penalty_sum += active_pair * phi

            dphi_dd_factor = -2.0 * sp * sig / (dij + 1.0e-12)
            gvec = dphi_dd_factor * rij

            sep_grad_xy[i] += active_pair * gvec
            sep_grad_xy[j] -= active_pair * gvec

            sep_grad_alpha[i] += float(dgda[i] * gates[j]) * phi
            sep_grad_alpha[j] += float(gates[i] * dgda[j]) * phi

            count += 1

    sep_scale = float(LAMP_SEPARATION_REG) / max(count, 1)
    sep_penalty = sep_scale * sep_penalty_sum
    grad_xy += sep_scale * sep_grad_xy
    grad_alpha += sep_scale * sep_grad_alpha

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

    active_count_penalty = float(ACTIVE_COUNT_REG) * float(np.sum(gates))
    grad_alpha += float(ACTIVE_COUNT_REG) * dgda

    binary_vals = gates * (1.0 - gates)
    binary_penalty = float(BINARY_GATE_REG) * float(np.mean(binary_vals))
    grad_alpha += float(BINARY_GATE_REG) / N_LAMPS * (1.0 - 2.0 * gates) * dgda

    reg = motion_penalty + sep_penalty + wall_penalty + active_count_penalty + binary_penalty

    grad = np.concatenate([grad_xy.reshape(-1), grad_alpha], axis=0).astype(np.float32)
    return float(reg), grad



# ============================================================
# 8. Objective and manual adjoint optimiser
# ============================================================

def make_target_weights(centers_np: np.ndarray, tags: np.ndarray) -> np.ndarray:
    """
    Target region: entire factory floor, excluding only a small wall-adjacent margin.
    This makes the objective a floor-uniformity objective rather than a local target.
    """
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


def floor_uniformity_objective(
    B: jnp.ndarray,
    target_weights: jnp.ndarray,
) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """
    State-dependent objective:
        J_B =
          uniformity_weight * variance(B_floor) / mean(B_floor)^2
        + pointwise_low_weight * mean(softplus(B_min - B_i)^2)
        + smooth_min_weight * softplus(B_min - smooth_min(B_floor))^2
    """
    w = target_weights
    wsum = jnp.sum(w) + 1.0e-12

    mean_B = jnp.sum(w * B) / wsum
    var_B = jnp.sum(w * (B - mean_B) ** 2) / wsum
    std_B = jnp.sqrt(var_B + 1.0e-12)

    uniformity = var_B / (mean_B * mean_B + 1.0e-8)

    low_pointwise = jnp.sum(
        w * softplus(TARGET_MIN_RADIOSITY - B, eps=0.015) ** 2
    ) / wsum

    # Weighted smooth minimum over target floor patches.
    # Non-target patches receive effectively zero contribution.
    log_w = jnp.log(w + 1.0e-30)
    smooth_min = -SMOOTH_MIN_TAU * (
        jax.nn.logsumexp(log_w - B / SMOOTH_MIN_TAU)
        - jnp.log(wsum)
    )
    low_smooth_min = softplus(TARGET_MIN_RADIOSITY - smooth_min, eps=0.015) ** 2

    loss = (
        UNIFORMITY_WEIGHT * uniformity
        + POINTWISE_LOW_WEIGHT * low_pointwise
        + SMOOTH_MIN_WEIGHT * low_smooth_min
    )

    return loss, (mean_B, std_B, smooth_min, uniformity)


def optimize_params_manual_adjoint(
    A: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
    target_weights: jnp.ndarray,
    init_params_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Manual adjoint optimisation with fully analytic RHS J^T lambda.

    This removes the high-memory step:

        b, pullback = jax.vjp(rhs_from_params, params)

    and replaces it with:

        grad_rhs = analytic_rhs_jt_lambda_np(..., lambda, ...)

    Therefore automatic differentiation is no longer used for the RHS
    visibility model.
    """
    A_np = np.asarray(A, dtype=np.float32)
    centers_np = np.asarray(centers, dtype=np.float32)
    normals_np = np.asarray(normals, dtype=np.float32)
    rho_np = np.asarray(rho, dtype=np.float32)
    sphere_centers_np = np.asarray(sphere_centers, dtype=np.float32)
    sphere_radii_np = np.asarray(sphere_radii, dtype=np.float32)
    target_weights_np = np.asarray(target_weights, dtype=np.float32)

    params = project_params_to_factory(init_params_np).astype(np.float32)

    m_adam = np.zeros_like(params, dtype=np.float32)
    v_adam = np.zeros_like(params, dtype=np.float32)
    beta1, beta2 = 0.9, 0.999
    eps_adam = 1.0e-8

    history = []

    print("Using analytic RHS J^T lambda: no jax.vjp(rhs_from_params, params).")
    print(f"PATCH_CHUNK_SIZE={PATCH_CHUNK_SIZE}, SPHERE_CHUNK_SIZE={SPHERE_CHUNK_SIZE}")

    t_iter0 = time.perf_counter()

    for it in range(N_STEPS):
        b = analytic_rhs_np(
            params,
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
            params,
            lam,
            centers_np,
            normals_np,
            rho_np,
            sphere_centers_np,
            sphere_radii_np,
        )

        reg, grad_reg = analytic_regularization_and_grad_np(params, init_params_np)

        grad = grad_rhs + grad_reg
        loss_total = float(loss_state + reg)

        m_adam = beta1 * m_adam + (1.0 - beta1) * grad
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
        mhat = m_adam / (1.0 - beta1 ** (it + 1))
        vhat = v_adam / (1.0 - beta2 ** (it + 1))

        params = params - float(LEARNING_RATE) * mhat / (np.sqrt(vhat) + eps_adam)
        params = project_params_to_factory(params)

        lamps, gates, _ = params_to_numpy_lamps_analytic(params)
        active_sum = float(np.sum(gates))
        active_count_soft = float(np.sum(sigmoid_np((gates - ACTIVE_GATE_THRESHOLD) / 0.08)))

        if it % PRINT_EVERY == 0 or it == N_STEPS - 1:
            print(
                f"iter={it:04d}, "
                f"loss={loss_total: .6e}, "
                f"mean={mean_B: .6e}, "
                f"std={std_B: .6e}, "
                f"smooth_min={smooth_min_B: .6e}, "
                f"active_sum={active_sum: .3f}, "
                f"active_count≈{active_count_soft: .2f}"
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
            float(active_sum),
            float(active_count_soft),
            *params.astype(np.float64),
        ])

    t_iter1 = time.perf_counter()
    print(f"Optimisation loop with analytic RHS J^T lambda: {t_iter1 - t_iter0:.3f} s")
    print(f"Average time per iteration: {(t_iter1 - t_iter0) / N_STEPS:.5f} s")

    return params.astype(np.float32), np.asarray(history, dtype=np.float64)


# ============================================================
# 9. Saving utilities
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
        "mean_floor_B", "std_floor_B", "smooth_min_floor_B",
        "uniformity", "active_sum", "active_count_soft",
    ]

    for m in range(N_LAMPS):
        header.extend([f"lamp{m + 1}_x", f"lamp{m + 1}_y"])
    for m in range(N_LAMPS):
        header.append(f"lamp{m + 1}_alpha")

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in history:
            writer.writerow(row.tolist())


def params_to_numpy_lamps(params_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    params = jnp.asarray(params_np, dtype=jnp.float32)
    lamps, gates = xy_alpha_to_lamp_positions_and_gates(params)
    return np.asarray(lamps), np.asarray(gates)


def save_lamps_csv(path: Path, init_params: np.ndarray, opt_params: np.ndarray) -> None:
    init_lamps, init_gates = params_to_numpy_lamps(init_params)
    opt_lamps, opt_gates = params_to_numpy_lamps(opt_params)

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "lamp_id",
            "x_initial", "y_initial", "z_initial",
            "gate_initial",
            "x_optimized", "y_optimized", "z_optimized",
            "gate_optimized",
            "active_optimized",
            "intensity_base",
        ])
        for i in range(N_LAMPS):
            writer.writerow([
                i + 1,
                float(init_lamps[i, 0]),
                float(init_lamps[i, 1]),
                float(init_lamps[i, 2]),
                float(init_gates[i]),
                float(opt_lamps[i, 0]),
                float(opt_lamps[i, 1]),
                float(opt_lamps[i, 2]),
                float(opt_gates[i]),
                int(opt_gates[i] >= ACTIVE_GATE_THRESHOLD),
                float(LAMP_INTENSITY_FIXED),
            ])


def save_occluder_spheres_csv(path: Path, centers, radii, names) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sphere_id", "name", "center_x", "center_y", "center_z", "radius"])
        for i, (c, r, name) in enumerate(zip(centers, radii, names)):
            writer.writerow([i, name, float(c[0]), float(c[1]), float(c[2]), float(r)])


# ============================================================
# 10. Plotting utilities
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
    active_sum = history[:, 8]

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

    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=600)
    ax.plot(it, active_sum, linewidth=1.5)
    ax.set_xlabel("Iteration", fontsize=10)
    ax.set_ylabel("Sum of lamp gates", fontsize=10)
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True)
    fig.tight_layout(pad=0.4)
    fig.savefig(path.with_name("convergence_active_sum.png"), dpi=600, bbox_inches="tight")
    fig.savefig(path.with_name("convergence_active_sum.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_lamp_activation(path: Path, opt_params: np.ndarray) -> None:
    _, gates = params_to_numpy_lamps(opt_params)
    order = np.argsort(gates)[::-1]

    fig, ax = plt.subplots(figsize=(6.0, 2.8), dpi=300)
    ax.bar(np.arange(N_LAMPS), gates[order], width=0.85)
    ax.axhline(ACTIVE_GATE_THRESHOLD, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Lamp index sorted by gate")
    ax.set_ylabel("Optimized activation gate")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lamp_positions(
    path: Path,
    init_params: np.ndarray,
    opt_params: np.ndarray,
    sphere_centers: np.ndarray,
    sphere_radii: np.ndarray,
) -> None:
    init_lamps, init_gates = params_to_numpy_lamps(init_params)
    opt_lamps, opt_gates = params_to_numpy_lamps(opt_params)

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=300)

    # Factory boundary.
    rect = plt.Rectangle(
        (-float(FACTORY_LENGTH) / 2.0, -float(FACTORY_WIDTH) / 2.0),
        float(FACTORY_LENGTH),
        float(FACTORY_WIDTH),
        fill=False,
        linewidth=1.5,
    )
    ax.add_patch(rect)

    # Occluder projected sphere envelopes.
    # Plot only a subset if too dense.
    max_draw = 450
    ids = np.linspace(0, len(sphere_centers) - 1, min(max_draw, len(sphere_centers))).astype(int)
    for idx in ids:
        c = sphere_centers[idx]
        r = sphere_radii[idx]
        circ = plt.Circle((float(c[0]), float(c[1])), float(r), fill=False, linewidth=0.25, alpha=0.22)
        ax.add_patch(circ)

    ax.scatter(init_lamps[:, 0], init_lamps[:, 1], marker="o", s=28,
               facecolors="none", edgecolors="0.35", label="initial candidates")

    active = opt_gates >= ACTIVE_GATE_THRESHOLD
    ax.scatter(opt_lamps[~active, 0], opt_lamps[~active, 1], marker="x", s=35,
               label="closed lamps")
    ax.scatter(opt_lamps[active, 0], opt_lamps[active, 1], marker="*", s=85,
               label="active lamps")

    for p0, p1, g in zip(init_lamps, opt_lamps, opt_gates):
        if g >= ACTIVE_GATE_THRESHOLD:
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], linewidth=0.5, alpha=0.55)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-float(FACTORY_LENGTH) / 2.0 - 0.3, float(FACTORY_LENGTH) / 2.0 + 0.3)
    ax.set_ylim(-float(FACTORY_WIDTH) / 2.0 - 0.3, float(FACTORY_WIDTH) / 2.0 + 0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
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
    gates: np.ndarray,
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

    # Occluder projected envelopes.
    max_draw = 350
    ids = np.linspace(0, len(sphere_centers) - 1, min(max_draw, len(sphere_centers))).astype(int)
    for idx in ids:
        c = sphere_centers[idx]
        r = sphere_radii[idx]
        circ = plt.Circle((float(c[0]), float(c[1])), float(r), fill=False,
                          linewidth=0.22, alpha=0.25, color="white")
        ax.add_patch(circ)

    active = gates >= ACTIVE_GATE_THRESHOLD
    ax.scatter(lamps[active, 0], lamps[active, 1], marker="*", s=65, color="black")
    ax.scatter(lamps[~active, 0], lamps[~active, 1], marker="x", s=28, color="0.3")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-float(FACTORY_LENGTH) / 2.0, float(FACTORY_LENGTH) / 2.0)
    ax.set_ylim(-float(FACTORY_WIDTH) / 2.0, float(FACTORY_WIDTH) / 2.0)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 11. Main driver
# ============================================================

def main() -> None:
    print("JAX devices:", jax.devices())
    print("Default backend:", jax.default_backend())
    print("USE_PATCH_TO_PATCH_OCCLUSION:", USE_PATCH_TO_PATCH_OCCLUSION)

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

    sphere_centers = jnp.asarray(sphere_centers_np, dtype=jnp.float32)
    sphere_radii = jnp.asarray(sphere_radii_np, dtype=jnp.float32)

    # Reflectivity by surface type.
    rho_np = np.full(len(centers_np), 0.64, dtype=np.float32)
    rho_np[tags == "floor"] = 0.46
    rho_np[tags == "side_wall"] = 0.70
    rho_np[tags == "end_wall"] = 0.68
    rho_np[tags == "semi_cyl_roof"] = 0.74
    rho_np[tags == "roof_end_cap"] = 0.70
    rho = jnp.asarray(rho_np, dtype=jnp.float32)

    # -----------------------------
    # Dense radiosity matrix
    # -----------------------------
    print("Building dense form-factor matrix A once...")
    tF0 = time.perf_counter()
    if USE_PATCH_TO_PATCH_OCCLUSION:
        F = build_form_factor_matrix_with_sphere_visibility(
            centers, normals, areas, sphere_centers, sphere_radii
        )
    else:
        F = build_form_factor_matrix_no_visibility(centers, normals, areas)

    F.block_until_ready()
    A = jnp.eye(len(centers_np), dtype=jnp.float32) - jnp.diag(rho) @ F
    A.block_until_ready()
    tF1 = time.perf_counter()
    print(f"Form-factor/A construction time: {tF1 - tF0:.3f} s")

    # -----------------------------
    # Target floor weights
    # -----------------------------
    target_weights_np = make_target_weights(centers_np, tags)
    if not np.any(target_weights_np > 0.0):
        raise RuntimeError("No target floor patches found. Check factory mesh and target definition.")

    target_weights = jnp.asarray(target_weights_np, dtype=jnp.float32)
    print("Target definition:")
    print("  target region: entire working floor with a small wall margin")
    print(f"  target floor patches = {int(np.sum(target_weights_np > 0.0))}")
    print(f"  prescribed smooth-min floor radiosity threshold = {float(TARGET_MIN_RADIOSITY):.6f}")

    # -----------------------------
    # Initial state
    # -----------------------------
    init_params_np = make_initial_params()
    init_lamps, init_gates = params_to_numpy_lamps(init_params_np)

    print("Solving initial state...")
    tS0 = time.perf_counter()
    b_initial_np = analytic_rhs_np(
        init_params_np,
        centers_np,
        normals_np,
        rho_np,
        sphere_centers_np,
        sphere_radii_np,
    )
    B_initial_np = np.linalg.solve(np.asarray(A, dtype=np.float32), b_initial_np).astype(np.float32)
    tS1 = time.perf_counter()

    init_loss, init_metrics, _ = objective_and_dJdB_np(B_initial_np, target_weights_np)
    init_mean, init_std, init_smooth_min, init_uniformity = init_metrics
    print(f"Initial solve time including possible JAX compile: {tS1 - tS0:.3f} s")
    print(
        f"Initial floor metrics: mean={init_mean:.6e}, "
        f"std={init_std:.6e}, smooth_min={init_smooth_min:.6e}, "
        f"uniformity={init_uniformity:.6e}, gate_sum={float(np.sum(init_gates)):.3f}"
    )

    # -----------------------------
    # Optimisation
    # -----------------------------
    print("Optimising lamp x-y positions and activation gates...")
    opt_params_np, history = optimize_params_manual_adjoint(
        A,
        centers,
        normals,
        rho,
        sphere_centers,
        sphere_radii,
        target_weights,
        init_params_np,
    )

    opt_lamps, opt_gates = params_to_numpy_lamps(opt_params_np)

    print("Solving optimized state...")
    b_opt_np = analytic_rhs_np(
        opt_params_np,
        centers_np,
        normals_np,
        rho_np,
        sphere_centers_np,
        sphere_radii_np,
    )
    B_opt_np = np.linalg.solve(np.asarray(A, dtype=np.float32), b_opt_np).astype(np.float32)

    opt_loss, opt_metrics, _ = objective_and_dJdB_np(B_opt_np, target_weights_np)
    opt_mean, opt_std, opt_smooth_min, opt_uniformity = opt_metrics

    print(
        f"Optimized floor metrics: mean={opt_mean:.6e}, "
        f"std={opt_std:.6e}, smooth_min={opt_smooth_min:.6e}, "
        f"uniformity={opt_uniformity:.6e}, gate_sum={float(np.sum(opt_gates)):.3f}"
    )
    print(
        f"Active lamps with gate >= {ACTIVE_GATE_THRESHOLD:.2f}: "
        f"{int(np.sum(opt_gates >= ACTIVE_GATE_THRESHOLD))} / {N_LAMPS}"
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
    save_lamps_csv(OUT_DIR / "optimized_lamps.csv", init_params_np, opt_params_np)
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
        initial_params=init_params_np,
        optimized_params=opt_params_np,
        initial_lamp_positions=init_lamps,
        optimized_lamp_positions=opt_lamps,
        initial_lamp_gates=init_gates,
        optimized_lamp_gates=opt_gates,
        sphere_centers=sphere_centers_np,
        sphere_radii=sphere_radii_np,
        sphere_names=sphere_names,
        history=history,
        factory_length=FACTORY_LENGTH,
        factory_width=FACTORY_WIDTH,
        side_wall_height=SIDE_WALL_HEIGHT,
        roof_radius=ROOF_RADIUS,
        target_min_radiosity=TARGET_MIN_RADIOSITY,
        use_patch_to_patch_occlusion=USE_PATCH_TO_PATCH_OCCLUSION,
    )

    # -----------------------------
    # Figures
    # -----------------------------
    plot_convergence(OUT_DIR / "convergence_metrics.png", history)
    plot_lamp_activation(OUT_DIR / "lamp_activation.png", opt_params_np)
    plot_lamp_positions(
        OUT_DIR / "lamp_positions_initial_optimized.png",
        init_params_np,
        opt_params_np,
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
        init_gates,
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
        opt_gates,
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
    print("  - convergence_active_sum.png/.pdf")
    print("  - lamp_activation.png")
    print("  - lamp_positions_initial_optimized.png")
    print("  - floor_radiosity_initial.png")
    print("  - floor_radiosity_optimized.png")


if __name__ == "__main__":
    main()
