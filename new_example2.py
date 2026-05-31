#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pure-computation Case 2:
Cylindrical room + four tangent spherical occluders + 20 fixed-height lamps.

This version removes all PyVista rendering code.
It keeps only:
    - cylindrical-room radiosity mesh
    - multi-sphere differentiable soft visibility
    - fixed-height x-y lamp optimization
    - manual adjoint gradient
    - CSV / NPZ outputs
    - simple Matplotlib diagnostic figures

Important change relative to the previous version
-------------------------------------------------
The target objective is now the mean radiosity on a circular floor region:

    center:   (0, 0, 0)
    diameter: R
    radius:   R/2

where R is the obstacle-sphere radius, R = 0.78 m.

Why the first step can be slow
-----------------------------
The first optimization step includes JAX compilation of the jitted functions.
This is a one-time cost. The real per-iteration time should be measured only
after the first compiled call.

The dense radiosity matrix construction is also expensive:
    F_ij ~ O(N^2)
    solve(A,b) ~ O(N^3) in principle

Therefore, this script avoids unnecessary repeated work:
    - mesh is built once
    - form-factor matrix F is built once
    - radiosity matrix A is built once
    - target weights are built once
    - rhs_from_xy and one_step are jitted once
    - no rendering is performed during optimization

Outputs
-------
results_case2_pure_compute/
    convergence.csv
    optimized_lamps.csv
    patch_solution_initial.csv
    patch_solution_optimized.csv
    solution.npz
    convergence_mean_target.png
    lamp_positions_initial_optimized.png
    floor_radiosity_initial.png
    floor_radiosity_optimized.png

Run
---
    python case2_pure_compute_no_pyvista.py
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

OUT_DIR = Path("results_case2_pure_compute")
OUT_DIR.mkdir(exist_ok=True)

# Room geometry.
H = 4.0
ROOM_DIAMETER = 8.0
ROOM_RADIUS = ROOM_DIAMETER / 2.0

# Four tangent spherical occluders.
R = np.float32(0.78)
SPHERE_Z = np.float32(1.75)
SPHERE_CENTERS = np.array(
    [
        [-R, -R, SPHERE_Z],
        [ R, -R, SPHERE_Z],
        [-R,  R, SPHERE_Z],
        [ R,  R, SPHERE_Z],
    ],
    dtype=np.float32,
)
SPHERE_RADII = np.full(4, R, dtype=np.float32)

# Target floor circle.
# User request: ground circle with diameter R.
TARGET_CENTER = np.array([0.0, 0.0], dtype=np.float32)
TARGET_DIAMETER = float(R)
TARGET_RADIUS = TARGET_DIAMETER / 2.0
TARGET_WEIGHT = 1.0

# Lamps.
N_LAMPS = 20
LAMP_Z_FIXED = np.float32(3.50)
LAMP_INTENSITY_FIXED = np.float32(1.0)
LAMP_LAYOUT_RADIUS = np.float32(0.82 * ROOM_RADIUS)
LAMP_MAX_RADIUS = np.float32(ROOM_RADIUS - 0.25)

# Mesh resolution.
# For debugging speed, start here. Increase after validation.
N_R_FLOOR = 16
N_THETA_FLOOR = 72
N_THETA_WALL = 72
N_Z_WALL = 16

# Optimization.
N_STEPS = 260
LEARNING_RATE = 0.030
PRINT_EVERY = 20

# Soft visibility.
EPS_VISIBILITY = 0.065
EPS_COS = 1.0e-2

# Regularization.
LAMP_MOTION_REG = 1.0e-3
LAMP_SEPARATION_REG = 2.0e-3
MIN_LAMP_DISTANCE = 0.42
WALL_PENALTY_COEFF = 4.0e-3

# This should remain False for the 20-lamp debug case unless you explicitly
# need second-bounce visibility through obstacles.
# True is much slower because patch-to-patch visibility is O(N^2 * N_spheres).
USE_PATCH_TO_PATCH_OCCLUSION = False

# JAX precision. float32 is enough here and faster on most GPUs.
jax.config.update("jax_enable_x64", False)


# ============================================================
# 1. Smooth helper functions
# ============================================================

def softplus(x: jnp.ndarray, eps: float = 1.0e-2) -> jnp.ndarray:
    return eps * jnp.logaddexp(0.0, x / eps)


def safe_norm(x: jnp.ndarray, axis: int = -1, eps: float = 1.0e-12) -> jnp.ndarray:
    return jnp.sqrt(jnp.sum(x * x, axis=axis) + eps)


# ============================================================
# 2. Initial lamp distribution
# ============================================================

def fibonacci_disk_points(n: int, radius: float, z: float) -> np.ndarray:
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    pts = []
    for k in range(n):
        r = radius * np.sqrt((k + 0.5) / n)
        th = k * golden_angle
        pts.append([r * np.cos(th), r * np.sin(th), z])
    return np.asarray(pts, dtype=np.float32)


INIT_LAMP_POSITIONS = fibonacci_disk_points(
    n=N_LAMPS,
    radius=float(LAMP_LAYOUT_RADIUS),
    z=float(LAMP_Z_FIXED),
)


# ============================================================
# 3. Cylindrical room triangular mesh
# ============================================================

def add_triangle(vertices: list, triangles: list, tags: list, p0, p1, p2, tag: str) -> None:
    base = len(vertices)
    vertices.extend([p0, p1, p2])
    triangles.append([base, base + 1, base + 2])
    tags.append(tag)


def add_quad(vertices: list, triangles: list, tags: list, p00, p10, p11, p01, tag: str, flip=False) -> None:
    if not flip:
        add_triangle(vertices, triangles, tags, p00, p10, p11, tag)
        add_triangle(vertices, triangles, tags, p00, p11, p01, tag)
    else:
        add_triangle(vertices, triangles, tags, p00, p11, p10, tag)
        add_triangle(vertices, triangles, tags, p00, p01, p11, tag)


def create_cylindrical_room_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build floor disk plus cylindrical wall. No ceiling."""
    vertices: list = []
    triangles: list = []
    tags: list[str] = []

    # -----------------------------
    # Floor disk
    # -----------------------------
    r_values = np.linspace(0.0, ROOM_RADIUS, N_R_FLOOR + 1, dtype=np.float32)
    theta_values = np.linspace(0.0, 2.0 * np.pi, N_THETA_FLOOR, endpoint=False, dtype=np.float32)

    center = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    r1 = r_values[1]
    for j in range(N_THETA_FLOOR):
        th0 = theta_values[j]
        th1 = theta_values[(j + 1) % N_THETA_FLOOR]
        p1 = np.array([r1 * np.cos(th0), r1 * np.sin(th0), 0.0], dtype=np.float32)
        p2 = np.array([r1 * np.cos(th1), r1 * np.sin(th1), 0.0], dtype=np.float32)
        add_triangle(vertices, triangles, tags, center, p1, p2, "floor")

    for i in range(1, N_R_FLOOR):
        r0 = r_values[i]
        r1 = r_values[i + 1]
        for j in range(N_THETA_FLOOR):
            th0 = theta_values[j]
            th1 = theta_values[(j + 1) % N_THETA_FLOOR]

            p00 = np.array([r0 * np.cos(th0), r0 * np.sin(th0), 0.0], dtype=np.float32)
            p10 = np.array([r1 * np.cos(th0), r1 * np.sin(th0), 0.0], dtype=np.float32)
            p11 = np.array([r1 * np.cos(th1), r1 * np.sin(th1), 0.0], dtype=np.float32)
            p01 = np.array([r0 * np.cos(th1), r0 * np.sin(th1), 0.0], dtype=np.float32)
            add_quad(vertices, triangles, tags, p00, p10, p11, p01, "floor", flip=False)

    # -----------------------------
    # Cylindrical wall
    # -----------------------------
    theta_values_wall = np.linspace(0.0, 2.0 * np.pi, N_THETA_WALL + 1, dtype=np.float32)
    z_values = np.linspace(0.0, H, N_Z_WALL + 1, dtype=np.float32)

    for i in range(N_THETA_WALL):
        th0 = theta_values_wall[i]
        th1 = theta_values_wall[i + 1]
        for k in range(N_Z_WALL):
            z0 = z_values[k]
            z1 = z_values[k + 1]

            p00 = np.array([ROOM_RADIUS * np.cos(th0), ROOM_RADIUS * np.sin(th0), z0], dtype=np.float32)
            p10 = np.array([ROOM_RADIUS * np.cos(th1), ROOM_RADIUS * np.sin(th1), z0], dtype=np.float32)
            p11 = np.array([ROOM_RADIUS * np.cos(th1), ROOM_RADIUS * np.sin(th1), z1], dtype=np.float32)
            p01 = np.array([ROOM_RADIUS * np.cos(th0), ROOM_RADIUS * np.sin(th0), z1], dtype=np.float32)

            # Inward-facing wall normals.
            add_quad(vertices, triangles, tags, p00, p10, p11, p01, "wall", flip=True)

    return (
        np.asarray(vertices, dtype=np.float32),
        np.asarray(triangles, dtype=np.int32),
        np.asarray(tags, dtype=object),
    )


def triangle_geometry(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]

    cross = np.cross(v1 - v0, v2 - v0)
    double_area = np.linalg.norm(cross, axis=1)
    area = 0.5 * double_area
    normals = cross / (double_area[:, None] + 1.0e-12)
    centers = (v0 + v1 + v2) / 3.0

    return centers.astype(np.float32), normals.astype(np.float32), area.astype(np.float32)


# ============================================================
# 4. Differentiable multi-sphere visibility
# ============================================================

@jax.jit
def segment_to_sphere_signed_distance(p0: jnp.ndarray, p1: jnp.ndarray, c: jnp.ndarray, radius: float) -> jnp.ndarray:
    v = p1 - p0
    denom = jnp.dot(v, v) + 1.0e-12
    t = jnp.dot(c - p0, v) / denom
    t = jnp.clip(t, 0.0, 1.0)
    closest = p0 + t * v
    return safe_norm(closest - c) - radius


def soft_visibility_segment_to_spheres(
    p0: jnp.ndarray,
    p1: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    """Product-form soft visibility through all spheres."""
    def one_sphere(c, radius):
        d = segment_to_sphere_signed_distance(p0, p1, c, radius)
        return jax.nn.sigmoid(d / EPS_VISIBILITY)

    vals = jax.vmap(one_sphere)(sphere_centers, sphere_radii)
    return jnp.prod(vals)


def soft_visibility_lamp_to_patches(
    lamp_pos: jnp.ndarray,
    centers: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    def one_patch(x):
        return soft_visibility_segment_to_spheres(lamp_pos, x, sphere_centers, sphere_radii)

    return jax.vmap(one_patch)(centers)


def soft_visibility_patch_to_patch(
    centers: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    def one_pair(xi, xj):
        return soft_visibility_segment_to_spheres(xi, xj, sphere_centers, sphere_radii)

    return jax.vmap(lambda xi: jax.vmap(lambda xj: one_pair(xi, xj))(centers))(centers)


# ============================================================
# 5. Radiosity model
# ============================================================

@jax.jit
def build_form_factor_matrix_no_visibility(centers: jnp.ndarray, normals: jnp.ndarray, areas: jnp.ndarray) -> jnp.ndarray:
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


def build_form_factor_matrix_with_sphere_visibility(
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    areas: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    F = build_form_factor_matrix_no_visibility(centers, normals, areas)
    V = soft_visibility_patch_to_patch(centers, sphere_centers, sphere_radii)
    F = F * V
    F = F.at[jnp.diag_indices(F.shape[0])].set(0.0)
    return F


def build_rhs_single_lamp(
    lamp_pos: jnp.ndarray,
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

    visibility = soft_visibility_lamp_to_patches(lamp_pos, centers, sphere_centers, sphere_radii)
    direct = LAMP_INTENSITY_FIXED * cos_smooth * visibility / (r * r + 1.0e-12)
    return rho * direct


def xy_params_to_lamp_positions(xy_params: jnp.ndarray) -> jnp.ndarray:
    xy = xy_params.reshape((N_LAMPS, 2))
    z = jnp.full((N_LAMPS, 1), LAMP_Z_FIXED, dtype=jnp.float32)
    return jnp.concatenate([xy, z], axis=1)


def build_rhs_lamps_xy_only(
    xy_params: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
) -> jnp.ndarray:
    lamp_positions = xy_params_to_lamp_positions(xy_params)
    b = jnp.zeros(centers.shape[0], dtype=jnp.float32)

    # This loop is static because N_LAMPS is a Python constant.
    # JAX will unroll it when compiling rhs_from_xy.
    for m in range(N_LAMPS):
        b = b + build_rhs_single_lamp(
            lamp_positions[m], centers, normals, rho, sphere_centers, sphere_radii
        )
    return b


@jax.jit
def solve_radiosity(A: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    return jnp.linalg.solve(A, b)


# ============================================================
# 6. Objective and optimizer
# ============================================================

def make_target_mask(centers_np: np.ndarray, tags: np.ndarray) -> np.ndarray:
    """
    Select floor patches inside a ground circle with diameter R.

    center: (0, 0)
    diameter: R
    radius: R/2
    """
    floor = tags == "floor"
    dx = centers_np[:, 0] - TARGET_CENTER[0]
    dy = centers_np[:, 1] - TARGET_CENTER[1]
    r_xy = np.sqrt(dx * dx + dy * dy)
    return floor & (r_xy <= TARGET_RADIUS)


def project_xy_to_circular_room(xy_params: np.ndarray) -> np.ndarray:
    xy = xy_params.reshape((N_LAMPS, 2)).copy()
    for i in range(N_LAMPS):
        r = np.linalg.norm(xy[i])
        if r > float(LAMP_MAX_RADIUS):
            xy[i] *= float(LAMP_MAX_RADIUS) / (r + 1.0e-12)
    return xy.reshape(-1).astype(np.float32)


def optimize_xy_manual_adjoint(
    A: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_centers: jnp.ndarray,
    sphere_radii: jnp.ndarray,
    target_weights: jnp.ndarray,
    init_xy_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    init_xy = jnp.asarray(init_xy_np, dtype=jnp.float32)

    def rhs_from_xy(xy_params: jnp.ndarray) -> jnp.ndarray:
        return build_rhs_lamps_xy_only(
            xy_params, centers, normals, rho, sphere_centers, sphere_radii
        )

    def direct_param_regularization(xy_params: jnp.ndarray) -> jnp.ndarray:
        xy = xy_params.reshape((N_LAMPS, 2))

        motion_penalty = LAMP_MOTION_REG * jnp.mean((xy_params - init_xy) ** 2)

        sep_penalty = 0.0
        count = 0
        for i in range(N_LAMPS):
            for j in range(i + 1, N_LAMPS):
                dij = safe_norm(xy[i] - xy[j])
                sep_penalty = sep_penalty + softplus(MIN_LAMP_DISTANCE - dij, eps=0.05) ** 2
                count += 1
        sep_penalty = LAMP_SEPARATION_REG * sep_penalty / max(count, 1)

        radial_distance = safe_norm(xy, axis=1)
        wall_penalty = WALL_PENALTY_COEFF * jnp.mean(
            softplus(radial_distance - LAMP_MAX_RADIUS, eps=0.05) ** 2
        )

        return motion_penalty + sep_penalty + wall_penalty

    rhs_from_xy = jax.jit(rhs_from_xy)
    reg_grad_fn = jax.jit(jax.grad(direct_param_regularization))

    @jax.jit
    def one_step(xy_params: jnp.ndarray):
        # b and its VJP are computed once per step.
        b, pullback = jax.vjp(rhs_from_xy, xy_params)

        # State solve.
        B = jnp.linalg.solve(A, b)

        target_area = jnp.sum(target_weights) + 1.0e-12
        mean_target_B = jnp.sum(target_weights * B) / target_area

        # Minimize negative mean brightness.
        loss_state = -mean_target_B
        dJ_dB = -target_weights / target_area

        # Adjoint solve.
        lam = jnp.linalg.solve(A.T, dJ_dB)

        # Parameter gradient.
        grad_xy = pullback(lam)[0] + reg_grad_fn(xy_params)

        loss = loss_state + direct_param_regularization(xy_params)
        return loss, mean_target_B, grad_xy

    xy = jnp.asarray(init_xy_np, dtype=jnp.float32)

    m = jnp.zeros_like(xy)
    v = jnp.zeros_like(xy)
    beta1, beta2 = 0.9, 0.999
    eps = 1.0e-8

    history = []

    # Explicit first-call compilation timing.
    print("Compiling first JAX optimization step...")
    t_compile0 = time.perf_counter()
    loss, mean_target_B, grad = one_step(xy)
    loss.block_until_ready()
    t_compile1 = time.perf_counter()
    print(f"First one_step call including JAX compile: {t_compile1 - t_compile0:.3f} s")

    # Apply the first update after compilation, then continue normal timing.
    t_iter0 = time.perf_counter()

    for it in range(N_STEPS):
        if it == 0:
            # Reuse the already compiled result from above; do not call one_step twice.
            pass
        else:
            loss, mean_target_B, grad = one_step(xy)
            loss.block_until_ready()

        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        mhat = m / (1.0 - beta1 ** (it + 1))
        vhat = v / (1.0 - beta2 ** (it + 1))

        xy = xy - LEARNING_RATE * mhat / (jnp.sqrt(vhat) + eps)
        xy_np = project_xy_to_circular_room(np.asarray(xy))
        xy = jnp.asarray(xy_np, dtype=jnp.float32)

        if it % PRINT_EVERY == 0 or it == N_STEPS - 1:
            print(
                f"iter={it:04d}, "
                f"loss={float(loss): .6e}, "
                f"mean_target_B={float(mean_target_B): .6e}"
            )

        history.append([it, float(loss), float(mean_target_B), *np.asarray(xy)])

    t_iter1 = time.perf_counter()
    print(f"Optimization loop excluding initial compilation: {t_iter1 - t_iter0:.3f} s")
    print(f"Average time per iteration after compilation: {(t_iter1 - t_iter0) / N_STEPS:.5f} s")

    return np.asarray(xy), np.asarray(history, dtype=np.float64)


# ============================================================
# 7. Saving utilities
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
    header = ["iter", "loss", "mean_target_B"]
    for m in range(N_LAMPS):
        header.extend([f"lamp{m + 1}_x", f"lamp{m + 1}_y"])

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in history:
            writer.writerow(row.tolist())


def save_lamps_csv(path: Path, lamp_initial: np.ndarray, lamp_optimized: np.ndarray) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "lamp_id",
            "x_initial", "y_initial", "z_initial_fixed",
            "x_optimized", "y_optimized", "z_optimized_fixed",
            "intensity_fixed",
        ])
        for i in range(N_LAMPS):
            writer.writerow([
                i + 1,
                float(lamp_initial[i, 0]),
                float(lamp_initial[i, 1]),
                float(lamp_initial[i, 2]),
                float(lamp_optimized[i, 0]),
                float(lamp_optimized[i, 1]),
                float(lamp_optimized[i, 2]),
                float(LAMP_INTENSITY_FIXED),
            ])


# ============================================================
# 8. Simple result figures, no PyVista
# ============================================================

def plot_convergence(path: Path, history: np.ndarray) -> None:
    x = history[:, 0]
    y = history[:, 2]

    plt.rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(3.45, 2.55), dpi=600)
    ax.plot(x, y, color="black", linewidth=1.8)

    for side in ["left", "right", "bottom", "top"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.1)
        ax.spines[side].set_color("black")

    ax.tick_params(axis="both", which="major", direction="in", length=4.0, width=1.0,
                   labelsize=10, top=True, right=True)
    ax.tick_params(axis="both", which="minor", direction="in", length=2.2, width=1.0,
                   top=True, right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(False)

    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("Mean target radiosity", fontsize=11)

    # No title, no annotation.
    fig.tight_layout(pad=0.35)
    fig.savefig(path, dpi=600, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_lamp_positions(path: Path, init_lamps: np.ndarray, opt_lamps: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=300)

    room = plt.Circle((0.0, 0.0), ROOM_RADIUS, fill=False, linewidth=1.5, color="black")
    target = plt.Circle((0.0, 0.0), TARGET_RADIUS, fill=False, linewidth=1.5,
                        linestyle="--", color="black")
    ax.add_patch(room)
    ax.add_patch(target)

    for c in SPHERE_CENTERS:
        sph = plt.Circle((float(c[0]), float(c[1])), float(R), fill=False,
                         linewidth=1.0, linestyle=":", color="0.35")
        ax.add_patch(sph)

    ax.scatter(init_lamps[:, 0], init_lamps[:, 1], marker="o", s=30,
               facecolors="none", edgecolors="0.35", label="Initial")
    ax.scatter(opt_lamps[:, 0], opt_lamps[:, 1], marker="*", s=60,
               color="black", label="Optimized")

    for p0, p1 in zip(init_lamps, opt_lamps):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="0.45", linewidth=0.8)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-ROOM_RADIUS - 0.2, ROOM_RADIUS + 0.2)
    ax.set_ylim(-ROOM_RADIUS - 0.2, ROOM_RADIUS + 0.2)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_floor_radiosity(path: Path, vertices: np.ndarray, triangles: np.ndarray, tags: np.ndarray,
                         B: np.ndarray, lamps: np.ndarray, vmin=None, vmax=None) -> None:
    floor_ids = np.where(tags == "floor")[0]
    floor_tris = triangles[floor_ids]
    floor_vertices = vertices[:, :2]
    vals = B[floor_ids]

    triang = Triangulation(floor_vertices[:, 0], floor_vertices[:, 1], floor_tris)

    fig, ax = plt.subplots(figsize=(5.4, 5.0), dpi=300)
    tpc = ax.tripcolor(triang, facecolors=vals, shading="flat", cmap="viridis", vmin=vmin, vmax=vmax)
    fig.colorbar(tpc, ax=ax, label="Radiosity B")

    room = plt.Circle((0.0, 0.0), ROOM_RADIUS, fill=False, linewidth=1.2, color="black")
    target = plt.Circle((0.0, 0.0), TARGET_RADIUS, fill=False, linewidth=1.4,
                        linestyle="--", color="black")
    ax.add_patch(room)
    ax.add_patch(target)

    for c in SPHERE_CENTERS:
        sph = plt.Circle((float(c[0]), float(c[1])), float(R), fill=False,
                         linewidth=0.9, linestyle=":", color="white")
        ax.add_patch(sph)

    ax.scatter(lamps[:, 0], lamps[:, 1], marker="*", s=40, color="black")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-ROOM_RADIUS, ROOM_RADIUS)
    ax.set_ylim(-ROOM_RADIUS, ROOM_RADIUS)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 9. Main driver
# ============================================================

def main() -> None:
    print("JAX devices:", jax.devices())
    print("Default backend:", jax.default_backend())
    print("USE_PATCH_TO_PATCH_OCCLUSION:", USE_PATCH_TO_PATCH_OCCLUSION)

    t0 = time.perf_counter()
    vertices, triangles, tags = create_cylindrical_room_mesh()
    centers_np, normals_np, areas_np = triangle_geometry(vertices, triangles)
    t1 = time.perf_counter()

    N = len(centers_np)
    print(f"Number of triangular patches: {N}")
    print(f"Mesh construction time: {t1 - t0:.3f} s")

    centers = jnp.asarray(centers_np, dtype=jnp.float32)
    normals = jnp.asarray(normals_np, dtype=jnp.float32)
    areas = jnp.asarray(areas_np, dtype=jnp.float32)

    rho_np = np.full(N, 0.72, dtype=np.float32)
    rho_np[tags == "floor"] = 0.50
    rho = jnp.asarray(rho_np, dtype=jnp.float32)

    sphere_centers = jnp.asarray(SPHERE_CENTERS, dtype=jnp.float32)
    sphere_radii = jnp.asarray(SPHERE_RADII, dtype=jnp.float32)

    print("Building dense form-factor matrix A once...")
    tF0 = time.perf_counter()
    if USE_PATCH_TO_PATCH_OCCLUSION:
        F = build_form_factor_matrix_with_sphere_visibility(
            centers, normals, areas, sphere_centers, sphere_radii
        )
    else:
        F = build_form_factor_matrix_no_visibility(centers, normals, areas)

    # Force synchronization so timing is meaningful.
    F.block_until_ready()
    A = jnp.eye(N, dtype=jnp.float32) - jnp.diag(rho) @ F
    A.block_until_ready()
    tF1 = time.perf_counter()
    print(f"Form-factor/A construction time: {tF1 - tF0:.3f} s")

    target_mask = make_target_mask(centers_np, tags)
    if not np.any(target_mask):
        raise RuntimeError(
            "No target floor patches found. Increase N_R_FLOOR/N_THETA_FLOOR or TARGET_RADIUS."
        )

    target_weights_np = np.zeros(N, dtype=np.float32)
    target_weights_np[target_mask] = TARGET_WEIGHT
    target_weights = jnp.asarray(target_weights_np, dtype=jnp.float32)

    print("Target definition:")
    print(f"  circle center   = {TARGET_CENTER.tolist()}")
    print(f"  circle diameter = {TARGET_DIAMETER:.6f}")
    print(f"  circle radius   = {TARGET_RADIUS:.6f}")
    print(f"  target patches  = {int(np.sum(target_mask))}")

    init_xy_np = INIT_LAMP_POSITIONS[:, :2].reshape(-1).astype(np.float32)
    init_xy_np = project_xy_to_circular_room(init_xy_np)

    init_lamp_positions = INIT_LAMP_POSITIONS.copy()
    init_lamp_positions[:, :2] = init_xy_np.reshape((N_LAMPS, 2))

    print("Solving initial state...")
    tS0 = time.perf_counter()
    b_initial = build_rhs_lamps_xy_only(
        jnp.asarray(init_xy_np), centers, normals, rho, sphere_centers, sphere_radii
    )
    B_initial = solve_radiosity(A, b_initial)
    B_initial.block_until_ready()
    tS1 = time.perf_counter()
    print(f"Initial solve time including possible JAX compile: {tS1 - tS0:.3f} s")

    B_initial_np = np.asarray(B_initial)
    initial_mean = float(np.sum(B_initial_np * target_weights_np) / (np.sum(target_weights_np) + 1.0e-12))
    print(f"Initial mean target radiosity: {initial_mean:.6e}")

    print("Optimizing lamp x-y positions...")
    opt_xy_np, history = optimize_xy_manual_adjoint(
        A, centers, normals, rho, sphere_centers, sphere_radii, target_weights, init_xy_np
    )

    opt_lamp_positions = init_lamp_positions.copy()
    opt_lamp_positions[:, :2] = opt_xy_np.reshape((N_LAMPS, 2))

    print("Solving optimized state...")
    b_opt = build_rhs_lamps_xy_only(
        jnp.asarray(opt_xy_np), centers, normals, rho, sphere_centers, sphere_radii
    )
    B_opt = solve_radiosity(A, b_opt)
    B_opt.block_until_ready()
    B_opt_np = np.asarray(B_opt)

    optimized_mean = float(np.sum(B_opt_np * target_weights_np) / (np.sum(target_weights_np) + 1.0e-12))
    print(f"Optimized mean target radiosity: {optimized_mean:.6e}")
    print(f"Radiosity gain: {optimized_mean / (initial_mean + 1.0e-12):.4f} x")

    # Save outputs.
    save_patch_csv(OUT_DIR / "patch_solution_initial.csv", centers_np, normals_np, areas_np, tags, B_initial_np, target_weights_np)
    save_patch_csv(OUT_DIR / "patch_solution_optimized.csv", centers_np, normals_np, areas_np, tags, B_opt_np, target_weights_np)
    save_history_csv(OUT_DIR / "convergence.csv", history)
    save_lamps_csv(OUT_DIR / "optimized_lamps.csv", init_lamp_positions, opt_lamp_positions)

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
        target_mask=target_mask,
        initial_lamp_positions=init_lamp_positions,
        optimized_lamp_positions=opt_lamp_positions,
        sphere_centers=SPHERE_CENTERS,
        sphere_radii=SPHERE_RADII,
        target_center=TARGET_CENTER,
        target_diameter=TARGET_DIAMETER,
        target_radius=TARGET_RADIUS,
        fixed_lamp_z=LAMP_Z_FIXED,
        fixed_lamp_intensity=LAMP_INTENSITY_FIXED,
        history=history,
        use_patch_to_patch_occlusion=USE_PATCH_TO_PATCH_OCCLUSION,
    )

    # Simple figures.
    plot_convergence(OUT_DIR / "convergence_mean_target.png", history)
    plot_lamp_positions(OUT_DIR / "lamp_positions_initial_optimized.png", init_lamp_positions, opt_lamp_positions)

    floor_vals = np.concatenate([
        B_initial_np[tags == "floor"],
        B_opt_np[tags == "floor"],
    ])
    vmin = float(np.percentile(floor_vals, 1.0))
    vmax = float(np.percentile(floor_vals, 99.5))

    plot_floor_radiosity(OUT_DIR / "floor_radiosity_initial.png", vertices, triangles, tags,
                         B_initial_np, init_lamp_positions, vmin=vmin, vmax=vmax)
    plot_floor_radiosity(OUT_DIR / "floor_radiosity_optimized.png", vertices, triangles, tags,
                         B_opt_np, opt_lamp_positions, vmin=vmin, vmax=vmax)

    print("Saved outputs to:", OUT_DIR.resolve())
    print("  - convergence.csv")
    print("  - optimized_lamps.csv")
    print("  - patch_solution_initial.csv")
    print("  - patch_solution_optimized.csv")
    print("  - solution.npz")
    print("  - convergence_mean_target.png/.pdf/.svg")
    print("  - lamp_positions_initial_optimized.png")
    print("  - floor_radiosity_initial.png")
    print("  - floor_radiosity_optimized.png")


if __name__ == "__main__":
    main()

