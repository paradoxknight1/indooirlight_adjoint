#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Room lighting optimization with a spherical occluder.

Based on the PyVista room-rendering script provided in the prompt.

Main features
-------------
1. Room geometry matches the visualization script:
   - floor: z = 0
   - back wall: y = W/2
   - left wall: x = -L/2
   - right wall: x =  L/2
   - open front, no ceiling patch in the radiosity mesh

2. A real spherical occluder is used in computation:
   - center = (0, 0, 1.75)
   - radius = 0.78

3. Differentiable soft visibility is used:
   V = sigmoid(d_segment_to_sphere / eps_visibility)
   where d < 0 means the lamp-to-patch segment intersects the sphere.

4. Optimization objective:
   maximize the mean radiosity/brightness of the floor patches directly below the sphere.

5. Constraint:
   lamp height is fixed. Only x-y coordinates move.
   Lamp intensities are fixed by default.

Outputs
-------
results_sphere_room/
    convergence.csv
    optimized_lamps.csv
    patch_solution_initial.csv
    patch_solution_optimized.csv
    solution.npz
    convergence.png
    floor_target_initial.png
    floor_target_optimized.png
    room_initial.png
    room_optimized.png

Run
---
    python room_sphere_occlusion_xy_lamp_optimization.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pyvista as pv


# ============================================================
# 0. Global configuration
# ============================================================

pv.global_theme.background = "white"
pv.global_theme.window_size = [1800, 1200]

OUT_DIR = Path("results_sphere_room")
OUT_DIR.mkdir(exist_ok=True)

# Room geometry: exactly the same coordinate convention as your PyVista script.
L, W, H = 8.0, 5.0, 4.0

# Spherical occluder: exactly the same as your PyVista script.
SPHERE_CENTER = np.array([0.0, 0.0, 1.75], dtype=np.float32)
SPHERE_RADIUS = np.float32(0.78)

# Four lamps: initial x-y-z copied from your PyVista script.
# z will be held fixed during optimization.
LAMP_Z_FIXED = 3.50
LAMP_INTENSITY_FIXED = 1

INIT_LAMP_POSITIONS = np.array(
    [
        [-1.55,  1.00, LAMP_Z_FIXED],
        [ 1.55,  1.00, LAMP_Z_FIXED],
        [-0.80, -0.50, LAMP_Z_FIXED],
        [ 1.65, -0.50, LAMP_Z_FIXED],
    ],
    dtype=np.float32,
)

N_LAMPS = INIT_LAMP_POSITIONS.shape[0]

# Lamp x-y bounds. Keep lamps inside the room footprint.
XY_LOWER = np.array([-L / 2 + 0.35, -W / 2 + 0.35], dtype=np.float32)
XY_UPPER = np.array([ L / 2 - 0.35,  W / 2 - 0.35], dtype=np.float32)

# Mesh resolution. Increase these values after confirming the workflow.
# Dense radiosity matrix cost scales approximately as O(N^2) memory and O(N^3) solve.
NX_FLOOR = 21
NY_FLOOR = 14
NZ_WALL = 8

# Target region below the sphere on the floor.
# A smaller radius focuses the objective on the shadowed region.
TARGET_RADIUS = 0.65
TARGET_WEIGHT = 1.0

# Soft visibility thickness. Smaller = closer to hard shadow but harder optimization.
EPS_VISIBILITY = 0.06
EPS_COS = 1.0e-2

# Optimization settings.
N_STEPS = 240
LEARNING_RATE = 0.035

# Weak regularization, used only to keep the optimization numerically well-conditioned.
# It does not override the main objective.
LAMP_MOTION_REG = 2.0e-3
LAMP_SEPARATION_REG = 2.0e-3
MIN_LAMP_DISTANCE = 0.55


# ============================================================
# 1. Smooth helper functions
# ============================================================

def softplus(x: jnp.ndarray, eps: float = 1.0e-2) -> jnp.ndarray:
    """Smooth approximation of max(0, x)."""
    return eps * jnp.logaddexp(0.0, x / eps)


def safe_norm(x: jnp.ndarray, axis: int = -1, eps: float = 1.0e-12) -> jnp.ndarray:
    """Safe Euclidean norm."""
    return jnp.sqrt(jnp.sum(x * x, axis=axis) + eps)


# ============================================================
# 2. Triangular mesh for the open-front room
# ============================================================

def add_quad_as_two_triangles(vertices: list, triangles: list, p00, p10, p11, p01) -> None:
    base = len(vertices)
    vertices.extend([p00, p10, p11, p01])
    triangles.append([base + 0, base + 1, base + 2])
    triangles.append([base + 0, base + 2, base + 3])


def make_rect_surface(
    vertices: list,
    triangles: list,
    origin,
    u_vec,
    v_vec,
    nu: int,
    nv: int,
    flip: bool = False,
) -> None:
    """
    Create a triangulated rectangular surface.

    x(a,b) = origin + a*u_vec + b*v_vec, a,b in [0,1]
    """
    origin = np.asarray(origin, dtype=np.float32)
    u_vec = np.asarray(u_vec, dtype=np.float32)
    v_vec = np.asarray(v_vec, dtype=np.float32)

    for i in range(nu):
        for j in range(nv):
            a0, a1 = i / nu, (i + 1) / nu
            b0, b1 = j / nv, (j + 1) / nv

            p00 = origin + a0 * u_vec + b0 * v_vec
            p10 = origin + a1 * u_vec + b0 * v_vec
            p11 = origin + a1 * u_vec + b1 * v_vec
            p01 = origin + a0 * u_vec + b1 * v_vec

            if not flip:
                add_quad_as_two_triangles(vertices, triangles, p00, p10, p11, p01)
            else:
                add_quad_as_two_triangles(vertices, triangles, p00, p01, p11, p10)


def create_open_front_room_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create the same open-front room used by the PyVista renderer.

    Surfaces included in radiosity computation:
    - floor, z=0
    - back wall, y= W/2
    - left wall, x=-L/2
    - right wall, x= L/2

    No ceiling is included because your visual room has only wall/floor boxes and open top/front.
    """
    vertices: list = []
    triangles: list = []
    tags: list[str] = []

    def before_after_add(tag: str, fn) -> None:
        n0 = len(triangles)
        fn()
        n1 = len(triangles)
        tags.extend([tag] * (n1 - n0))

    # Floor z=0. Normal should be +z.
    before_after_add(
        "floor",
        lambda: make_rect_surface(
            vertices,
            triangles,
            origin=(-L / 2, -W / 2, 0.0),
            u_vec=(L, 0.0, 0.0),
            v_vec=(0.0, W, 0.0),
            nu=NX_FLOOR,
            nv=NY_FLOOR,
            flip=False,
        ),
    )

    # Back wall y=W/2. Normal should point inward, roughly -y.
    before_after_add(
        "back_wall",
        lambda: make_rect_surface(
            vertices,
            triangles,
            origin=(-L / 2, W / 2, 0.0),
            u_vec=(L, 0.0, 0.0),
            v_vec=(0.0, 0.0, H),
            nu=NX_FLOOR,
            nv=NZ_WALL,
            flip=False,
        ),
    )

    # Left wall x=-L/2. Normal should point inward, roughly +x.
    before_after_add(
        "left_wall",
        lambda: make_rect_surface(
            vertices,
            triangles,
            origin=(-L / 2, -W / 2, 0.0),
            u_vec=(0.0, W, 0.0),
            v_vec=(0.0, 0.0, H),
            nu=NY_FLOOR,
            nv=NZ_WALL,
            flip=False,
        ),
    )

    # Right wall x=L/2. Normal should point inward, roughly -x.
    before_after_add(
        "right_wall",
        lambda: make_rect_surface(
            vertices,
            triangles,
            origin=(L / 2, -W / 2, 0.0),
            u_vec=(0.0, W, 0.0),
            v_vec=(0.0, 0.0, H),
            nu=NY_FLOOR,
            nv=NZ_WALL,
            flip=True,
        ),
    )

    return (
        np.asarray(vertices, dtype=np.float32),
        np.asarray(triangles, dtype=np.int32),
        np.asarray(tags, dtype=object),
    )


def triangle_geometry(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute triangle centers, unit normals, and areas."""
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
# 3. Differentiable sphere visibility
# ============================================================

@jax.jit
def segment_to_sphere_signed_distance(
    p0: jnp.ndarray,
    p1: jnp.ndarray,
    c: jnp.ndarray,
    R: float,
) -> jnp.ndarray:
    """
    Signed distance between a line segment p0->p1 and a sphere.

    d > 0: segment does not hit sphere.
    d = 0: tangent.
    d < 0: segment intersects sphere.
    """
    v = p1 - p0
    denom = jnp.dot(v, v) + 1.0e-12
    t = jnp.dot(c - p0, v) / denom
    t = jnp.clip(t, 0.0, 1.0)
    closest = p0 + t * v
    return safe_norm(closest - c) - R


def soft_visibility_lamp_to_patches(
    lamp_pos: jnp.ndarray,
    centers: jnp.ndarray,
    sphere_center: jnp.ndarray,
    sphere_radius: float,
    eps_visibility: float = EPS_VISIBILITY,
) -> jnp.ndarray:
    """
    Soft visibility from one lamp to all patches.

    V_i = sigmoid(d_i / eps_visibility)

    When the ray intersects the sphere, d_i < 0 and V_i tends to 0.
    When the ray is far from the sphere, d_i > 0 and V_i tends to 1.
    """
    def one_patch(x: jnp.ndarray) -> jnp.ndarray:
        d = segment_to_sphere_signed_distance(lamp_pos, x, sphere_center, sphere_radius)
        return jax.nn.sigmoid(d / eps_visibility)

    return jax.vmap(one_patch)(centers)


def soft_visibility_patch_to_patch(
    centers: jnp.ndarray,
    sphere_center: jnp.ndarray,
    sphere_radius: float,
    eps_visibility: float = EPS_VISIBILITY,
) -> jnp.ndarray:
    """Dense patch-to-patch soft visibility through the same sphere."""
    def one_pair(xi: jnp.ndarray, xj: jnp.ndarray) -> jnp.ndarray:
        d = segment_to_sphere_signed_distance(xi, xj, sphere_center, sphere_radius)
        return jax.nn.sigmoid(d / eps_visibility)

    return jax.vmap(lambda xi: jax.vmap(lambda xj: one_pair(xi, xj))(centers))(centers)


# ============================================================
# 4. Radiosity model
# ============================================================

@jax.jit
def build_form_factor_matrix_no_visibility(
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    areas: jnp.ndarray,
) -> jnp.ndarray:
    """
    Patch-center diffuse form-factor matrix.

        F_ij = A_j cos_i cos_j / (pi r_ij^2)

    This is a compact engineering approximation. It is enough for this demo and keeps
    the optimization fully differentiable.
    """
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

    # Numerical stability: prevent unphysical row sums from breaking the solve.
    row_sum = jnp.sum(F, axis=1, keepdims=True)
    scale = jnp.where(row_sum > 0.85, 0.85 / (row_sum + 1.0e-12), 1.0)
    return F * scale


def build_form_factor_matrix_with_sphere_visibility(
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    areas: jnp.ndarray,
    sphere_center: jnp.ndarray,
    sphere_radius: float,
) -> jnp.ndarray:
    """
    Optional patch-to-patch occlusion by the same sphere.

    This is more physically consistent than lamp-to-patch visibility alone, but it is
    denser and more expensive. For the current mesh size it is still acceptable.
    """
    F = build_form_factor_matrix_no_visibility(centers, normals, areas)
    V = soft_visibility_patch_to_patch(centers, sphere_center, sphere_radius)
    F = F * V
    F = F.at[jnp.diag_indices(F.shape[0])].set(0.0)
    return F


def build_rhs_single_lamp(
    lamp_pos: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_center: jnp.ndarray,
    sphere_radius: float,
    intensity: float = LAMP_INTENSITY_FIXED,
) -> jnp.ndarray:
    """
    Direct source term for one point-like lamp.

        b_i = rho_i * I * max(n_i dot omega_i, 0) * V_i / r_i^2

    The sphere enters through V_i.
    """
    s = lamp_pos[None, :] - centers
    r = safe_norm(s, axis=1)
    omega = s / r[:, None]

    cos_raw = jnp.sum(normals * omega, axis=1)
    cos_smooth = softplus(cos_raw, EPS_COS)

    V = soft_visibility_lamp_to_patches(
        lamp_pos,
        centers,
        sphere_center,
        sphere_radius,
        EPS_VISIBILITY,
    )

    H_direct = intensity * cos_smooth * V / (r * r + 1.0e-12)
    return rho * H_direct


def xy_params_to_lamp_positions(xy_params: jnp.ndarray) -> jnp.ndarray:
    """Convert flat x-y variables to full x-y-z lamp positions with fixed z."""
    xy = xy_params.reshape((N_LAMPS, 2))
    z = jnp.full((N_LAMPS, 1), LAMP_Z_FIXED, dtype=jnp.float32)
    return jnp.concatenate([xy, z], axis=1)


def build_rhs_lamps_xy_only(
    xy_params: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_center: jnp.ndarray,
    sphere_radius: float,
) -> jnp.ndarray:
    """Total RHS from all fixed-height, fixed-intensity lamps."""
    lamp_positions = xy_params_to_lamp_positions(xy_params)
    b = jnp.zeros(centers.shape[0], dtype=jnp.float32)

    for m in range(N_LAMPS):
        b = b + build_rhs_single_lamp(
            lamp_positions[m],
            centers,
            normals,
            rho,
            sphere_center,
            sphere_radius,
            intensity=LAMP_INTENSITY_FIXED,
        )
    return b


@jax.jit
def solve_radiosity(A: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Solve A B = b."""
    return jnp.linalg.solve(A, b)


# ============================================================
# 5. Objective: maximize brightness under the sphere
# ============================================================

def make_target_mask(centers_np: np.ndarray, tags: np.ndarray) -> np.ndarray:
    """Select floor patches directly below the spherical occluder."""
    floor = tags == "floor"
    dx = centers_np[:, 0] - SPHERE_CENTER[0]
    dy = centers_np[:, 1] - SPHERE_CENTER[1]
    r_xy = np.sqrt(dx * dx + dy * dy)
    return floor & (r_xy <= TARGET_RADIUS)


def make_loss_fn(
    A: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_center: jnp.ndarray,
    sphere_radius: float,
    target_weights: jnp.ndarray,
    init_xy: jnp.ndarray,
):
    """
    Return loss function for minimization.

    Main term:
        loss_main = -mean(B on target patches)

    Auxiliary terms:
        lamp_motion_reg: prevents lamps from flying to boundaries unless useful.
        lamp_separation_reg: prevents all lamps from collapsing to one position.
    """
    def loss_fn(xy_params: jnp.ndarray) -> jnp.ndarray:
        b = build_rhs_lamps_xy_only(
            xy_params,
            centers,
            normals,
            rho,
            sphere_center,
            sphere_radius,
        )
        B = solve_radiosity(A, b)

        target_sum = jnp.sum(target_weights * B)
        target_area = jnp.sum(target_weights) + 1.0e-12
        mean_target_B = target_sum / target_area

        # Maximize target brightness by minimizing its negative.
        loss_main = -mean_target_B

        # Mild regularization relative to initial positions.
        motion_penalty = LAMP_MOTION_REG * jnp.mean((xy_params - init_xy) ** 2)

        # Mild separation penalty.
        xy = xy_params.reshape((N_LAMPS, 2))
        sep_penalty = 0.0
        count = 0
        for i in range(N_LAMPS):
            for j in range(i + 1, N_LAMPS):
                dij = safe_norm(xy[i] - xy[j])
                sep_penalty = sep_penalty + softplus(MIN_LAMP_DISTANCE - dij, eps=0.05) ** 2
                count += 1
        sep_penalty = LAMP_SEPARATION_REG * sep_penalty / max(count, 1)

        return loss_main + motion_penalty + sep_penalty

    return loss_fn


def project_xy_to_room(xy_params: np.ndarray) -> np.ndarray:
    """Hard projection after each optimizer step. z is not part of the parameter vector."""
    xy = xy_params.reshape((N_LAMPS, 2)).copy()
    xy = np.minimum(np.maximum(xy, XY_LOWER[None, :]), XY_UPPER[None, :])
    return xy.reshape(-1).astype(np.float32)


def optimize_xy_manual_adjoint(
    A: jnp.ndarray,
    centers: jnp.ndarray,
    normals: jnp.ndarray,
    rho: jnp.ndarray,
    sphere_center: jnp.ndarray,
    sphere_radius: float,
    target_weights: jnp.ndarray,
    init_xy_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Manual-adjoint optimization with x-y lamp variables only.

    State equation:
        A B = b(p)

    Objective:
        J(B,p) = -mean_target(B) + regularization(p)

    Adjoint equation:
        A^T lambda = dJ/dB

    Gradient:
        dJ/dp = (db/dp)^T lambda + direct regularization terms

    This implementation uses JAX VJP for b(p) and for the small direct p terms.
    """
    init_xy = jnp.asarray(init_xy_np, dtype=jnp.float32)
    target_weights = jnp.asarray(target_weights, dtype=jnp.float32)

    def rhs_from_xy(xy_params: jnp.ndarray) -> jnp.ndarray:
        return build_rhs_lamps_xy_only(
            xy_params,
            centers,
            normals,
            rho,
            sphere_center,
            sphere_radius,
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
        return motion_penalty + sep_penalty

    rhs_from_xy = jax.jit(rhs_from_xy)
    reg_grad_fn = jax.jit(jax.grad(direct_param_regularization))

    @jax.jit
    def one_step(xy_params: jnp.ndarray):
        b, pullback = jax.vjp(rhs_from_xy, xy_params)
        B = jnp.linalg.solve(A, b)

        target_area = jnp.sum(target_weights) + 1.0e-12
        mean_target_B = jnp.sum(target_weights * B) / target_area

        # J_B = -mean_target_B
        loss_state = -mean_target_B
        dJ_dB = -target_weights / target_area

        # A^T lambda = dJ/dB
        lam = jnp.linalg.solve(A.T, dJ_dB)

        grad_xy_from_state = pullback(lam)[0]
        grad_xy_from_reg = reg_grad_fn(xy_params)
        grad_xy = grad_xy_from_state + grad_xy_from_reg

        loss = loss_state + direct_param_regularization(xy_params)
        return loss, mean_target_B, grad_xy

    xy = jnp.asarray(init_xy_np, dtype=jnp.float32)

    # Adam optimizer.
    m = jnp.zeros_like(xy)
    v = jnp.zeros_like(xy)
    beta1, beta2 = 0.9, 0.999
    eps = 1.0e-8

    history = []
    for it in range(N_STEPS):
        loss, mean_target_B, grad = one_step(xy)

        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        mhat = m / (1.0 - beta1 ** (it + 1))
        vhat = v / (1.0 - beta2 ** (it + 1))

        xy = xy - LEARNING_RATE * mhat / (jnp.sqrt(vhat) + eps)
        xy_np = project_xy_to_room(np.asarray(xy))
        xy = jnp.asarray(xy_np, dtype=jnp.float32)

        if it % 20 == 0 or it == N_STEPS - 1:
            print(
                f"iter={it:04d}, "
                f"loss={float(loss): .6e}, "
                f"mean_target_B={float(mean_target_B): .6e}"
            )

        history.append([it, float(loss), float(mean_target_B), *np.asarray(xy)])

    return np.asarray(xy), np.asarray(history, dtype=np.float64)


# ============================================================
# 6. Saving utilities
# ============================================================

def save_patch_csv(path: Path, centers, normals, areas, tags, B, target_weights) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "patch_id",
                "tag",
                "center_x",
                "center_y",
                "center_z",
                "normal_x",
                "normal_y",
                "normal_z",
                "area",
                "B",
                "target_weight",
            ]
        )
        for i in range(len(centers)):
            writer.writerow(
                [
                    i,
                    tags[i],
                    *centers[i].tolist(),
                    *normals[i].tolist(),
                    float(areas[i]),
                    float(B[i]),
                    float(target_weights[i]),
                ]
            )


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
        writer.writerow(
            [
                "lamp_id",
                "x_initial",
                "y_initial",
                "z_initial_fixed",
                "x_optimized",
                "y_optimized",
                "z_optimized_fixed",
                "intensity_fixed",
            ]
        )
        for i in range(N_LAMPS):
            writer.writerow(
                [
                    i + 1,
                    float(lamp_initial[i, 0]),
                    float(lamp_initial[i, 1]),
                    float(lamp_initial[i, 2]),
                    float(lamp_optimized[i, 0]),
                    float(lamp_optimized[i, 1]),
                    float(lamp_optimized[i, 2]),
                    float(LAMP_INTENSITY_FIXED),
                ]
            )


# ============================================================
# 7. Matplotlib diagnostics
# ============================================================

def plot_convergence(path: Path, history: np.ndarray) -> None:
    plt.figure(figsize=(6.0, 4.0))
    plt.plot(history[:, 0], history[:, 2])
    plt.xlabel("Iteration")
    plt.ylabel("Mean target patch brightness")
    plt.title("Objective: brightness under the sphere")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_floor_target_map(
    path: Path,
    centers: np.ndarray,
    tags: np.ndarray,
    B: np.ndarray,
    target_weights: np.ndarray,
    lamp_positions: np.ndarray,
    title: str,
) -> None:
    floor = tags == "floor"
    pts = centers[floor]
    vals = B[floor]
    tw = target_weights[floor]

    plt.figure(figsize=(7.2, 5.0))
    sc = plt.scatter(pts[:, 0], pts[:, 1], c=vals, s=18, marker="s", cmap="viridis")
    plt.colorbar(sc, label="Radiosity / brightness B")

    # target disk below the sphere
    circle = plt.Circle(
        (SPHERE_CENTER[0], SPHERE_CENTER[1]),
        TARGET_RADIUS,
        fill=False,
        linewidth=2.0,
        linestyle="--",
    )
    plt.gca().add_patch(circle)

    # sphere footprint
    footprint = plt.Circle(
        (SPHERE_CENTER[0], SPHERE_CENTER[1]),
        float(SPHERE_RADIUS),
        fill=False,
        linewidth=1.5,
    )
    plt.gca().add_patch(footprint)

    for i, lp in enumerate(lamp_positions):
        plt.scatter([lp[0]], [lp[1]], marker="*", s=180, edgecolors="k")
        plt.text(lp[0], lp[1], f" L{i + 1}", fontsize=9)

    mean_target = float(np.sum(vals * tw) / (np.sum(tw) + 1.0e-12))
    plt.title(f"{title}\nmean target B = {mean_target:.4e}")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(path, dpi=240)
    plt.close()


# ============================================================
# 8. PyVista rendering based on the user's original script
# ============================================================

def add_box(plotter: pv.Plotter, center, size, color=(0.90, 0.88, 0.82), opacity=1.0):
    box = pv.Cube(
        center=center,
        x_length=size[0],
        y_length=size[1],
        z_length=size[2],
    )
    plotter.add_mesh(
        box,
        color=color,
        opacity=opacity,
        smooth_shading=True,
        show_edges=False,
        ambient=0.42,
        diffuse=0.78,
        specular=0.04,
    )
    return box


def make_floor_polydata(vertices: np.ndarray, triangles: np.ndarray, tags: np.ndarray, B: np.ndarray) -> pv.PolyData:
    floor_ids = np.where(tags == "floor")[0]
    tri = triangles[floor_ids]
    faces = np.hstack([np.full((len(tri), 1), 3, dtype=np.int64), tri.astype(np.int64)]).ravel()
    mesh = pv.PolyData(vertices, faces)
    cell_vals = np.asarray(B[floor_ids], dtype=np.float32)
    mesh.cell_data["B"] = cell_vals
    return mesh


def render_room_pyvista(
    path: Path,
    lamp_positions: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    tags: np.ndarray,
    B: np.ndarray,
    title: str,
) -> None:
    """Render the room using the same visual style as the prompt script."""
    plotter = pv.Plotter(off_screen=True, window_size=(1800, 1200))
    plotter.set_background("white")

    wall_color = (0.90, 0.88, 0.82)
    edge_color = (0.55, 0.58, 0.60)

    # Room: same open-front box as the prompt.
    add_box(plotter, (0, 0, 0), (L, W, 0.06), wall_color, 1.0)
    add_box(plotter, (0, W / 2, H / 2), (L, 0.06, H), wall_color, 1.0)
    add_box(plotter, (-L / 2, 0, H / 2), (0.06, W, H), wall_color, 1.0)
    add_box(plotter, (L / 2, 0, H / 2), (0.06, W, H), wall_color, 1.0)

    room_outline = pv.Cube(center=(0, 0, H / 2), x_length=L, y_length=W, z_length=H)
    plotter.add_mesh(room_outline.extract_all_edges(), color=edge_color, line_width=3.0)

    # Floor brightness as actual triangular patch field.
    floor_mesh = make_floor_polydata(vertices, triangles, tags, B)
    plotter.add_mesh(
        floor_mesh,
        scalars="B",
        cmap="turbo",
        opacity=0.70,
        show_scalar_bar=True,
        scalar_bar_args={"title": "B", "vertical": True},
        smooth_shading=False,
    )

    # Target disk below the sphere.
    target_disk = pv.Cylinder(
        center=(SPHERE_CENTER[0], SPHERE_CENTER[1], 0.085),
        direction=(0.0, 0.0, 1.0),
        radius=TARGET_RADIUS,
        height=0.012,
        resolution=128,
    )
    plotter.add_mesh(target_disk, color=(0.15, 0.15, 0.15), opacity=0.22, smooth_shading=True)

    # Transparent spherical obstacle.
    sphere = pv.Sphere(
        radius=float(SPHERE_RADIUS),
        center=tuple(SPHERE_CENTER.tolist()),
        theta_resolution=128,
        phi_resolution=64,
    )
    plotter.add_mesh(
        sphere,
        color=(0.72, 0.66, 0.55),
        opacity=0.84,
        smooth_shading=True,
        ambient=0.28,
        diffuse=0.42,
        specular=0.75,
        specular_power=55,
    )

    # Lamps: fixed-height bulbs. Positions differ before/after optimization.
    for p in lamp_positions:
        bulb = pv.Sphere(radius=0.13, center=tuple(p), theta_resolution=64, phi_resolution=32)
        plotter.add_mesh(
            bulb,
            color=(1.0, 0.82, 0.42),
            opacity=1.0,
            smooth_shading=True,
            ambient=1.0,
            diffuse=0.65,
            specular=0.55,
            specular_power=35,
        )

        halo = pv.Sphere(radius=0.32, center=tuple(p), theta_resolution=48, phi_resolution=24)
        plotter.add_mesh(
            halo,
            color=(1.0, 0.72, 0.25),
            opacity=0.16,
            smooth_shading=True,
            ambient=1.0,
            diffuse=0.25,
            specular=0.0,
        )

        light = pv.Light(
            position=tuple(p),
            focal_point=(0.0, 0.0, 1.2),
            color=(1.0, 0.80, 0.45),
            intensity=0.42,
            positional=True,
            cone_angle=120,
        )
        plotter.add_light(light)

    # Text annotation is optional; kept minimal.
    plotter.add_text(title, position="upper_left", font_size=13, color="black")

    # A sane 45-degree scientific view.
    # Your original camera z=52580.7 was almost orthographic due to extreme distance.
    plotter.camera_position = [
        (-5.8, -8.8, 5.6),
        (0.0, 0.0, 1.65),
        (0.0, 0.0, 1.0),
    ]
    plotter.camera.SetViewAngle(25)
    plotter.camera.zoom(0.92)

    plotter.screenshot(str(path))
    plotter.close()


# ============================================================
# 9. Main driver
# ============================================================

def main() -> None:
    print("JAX devices:", jax.devices())
    print("Default backend:", jax.default_backend())

    vertices, triangles, tags = create_open_front_room_mesh()
    centers_np, normals_np, areas_np = triangle_geometry(vertices, triangles)
    N = centers_np.shape[0]
    print(f"Number of triangular patches: {N}")

    centers = jnp.asarray(centers_np, dtype=jnp.float32)
    normals = jnp.asarray(normals_np, dtype=jnp.float32)
    areas = jnp.asarray(areas_np, dtype=jnp.float32)

    # Reflectivity: floor slightly darker, walls brighter.
    rho_np = np.full(N, 0.68, dtype=np.float32)
    rho_np[tags == "floor"] = 0.46
    rho = jnp.asarray(rho_np, dtype=jnp.float32)

    sphere_center = jnp.asarray(SPHERE_CENTER, dtype=jnp.float32)
    sphere_radius = float(SPHERE_RADIUS)

    # Dense radiosity matrix with sphere patch-to-patch visibility.
    # If this is too slow on your machine, replace this call with
    # build_form_factor_matrix_no_visibility(centers, normals, areas).
    print("Building dense form factor matrix with sphere patch-to-patch visibility...")
    F = build_form_factor_matrix_with_sphere_visibility(
        centers,
        normals,
        areas,
        sphere_center,
        sphere_radius,
    )
    A = jnp.eye(N, dtype=jnp.float32) - jnp.diag(rho) @ F

    # Target patches under the sphere.
    target_mask = make_target_mask(centers_np, tags)
    if not np.any(target_mask):
        raise RuntimeError("No target floor patches found. Increase mesh resolution or target radius.")

    target_weights_np = np.zeros(N, dtype=np.float32)
    target_weights_np[target_mask] = TARGET_WEIGHT
    target_weights = jnp.asarray(target_weights_np, dtype=jnp.float32)

    print("Number of target patches under the sphere:", int(np.sum(target_mask)))

    # Initial solution.
    init_xy_np = INIT_LAMP_POSITIONS[:, :2].reshape(-1).astype(np.float32)
    b_initial = build_rhs_lamps_xy_only(
        jnp.asarray(init_xy_np),
        centers,
        normals,
        rho,
        sphere_center,
        sphere_radius,
    )
    B_initial = solve_radiosity(A, b_initial)
    B_initial_np = np.asarray(B_initial)

    initial_mean_target = float(
        np.sum(B_initial_np * target_weights_np) / (np.sum(target_weights_np) + 1.0e-12)
    )
    print(f"Initial mean target brightness: {initial_mean_target:.6e}")

    # Optimize x-y only.
    print("Optimizing lamp x-y positions. Lamp z and intensity are fixed.")
    opt_xy_np, history = optimize_xy_manual_adjoint(
        A,
        centers,
        normals,
        rho,
        sphere_center,
        sphere_radius,
        target_weights,
        init_xy_np,
    )

    opt_lamp_positions = INIT_LAMP_POSITIONS.copy()
    opt_lamp_positions[:, :2] = opt_xy_np.reshape((N_LAMPS, 2))

    # Optimized solution.
    b_opt = build_rhs_lamps_xy_only(
        jnp.asarray(opt_xy_np),
        centers,
        normals,
        rho,
        sphere_center,
        sphere_radius,
    )
    B_opt = solve_radiosity(A, b_opt)
    B_opt_np = np.asarray(B_opt)

    optimized_mean_target = float(
        np.sum(B_opt_np * target_weights_np) / (np.sum(target_weights_np) + 1.0e-12)
    )

    print("Initial lamp positions:")
    print(INIT_LAMP_POSITIONS)
    print("Optimized lamp positions:")
    print(opt_lamp_positions)
    print(f"Optimized mean target brightness: {optimized_mean_target:.6e}")
    print(f"Brightness gain: {optimized_mean_target / (initial_mean_target + 1.0e-12):.4f} x")

    # Save numerical data.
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
    save_lamps_csv(OUT_DIR / "optimized_lamps.csv", INIT_LAMP_POSITIONS, opt_lamp_positions)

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
        initial_lamp_positions=INIT_LAMP_POSITIONS,
        optimized_lamp_positions=opt_lamp_positions,
        sphere_center=SPHERE_CENTER,
        sphere_radius=SPHERE_RADIUS,
        fixed_lamp_z=LAMP_Z_FIXED,
        fixed_lamp_intensity=LAMP_INTENSITY_FIXED,
        history=history,
    )

    # Save diagnostic plots.
    plot_convergence(OUT_DIR / "convergence.png", history)
    plot_floor_target_map(
        OUT_DIR / "floor_target_initial.png",
        centers_np,
        tags,
        B_initial_np,
        target_weights_np,
        INIT_LAMP_POSITIONS,
        "Before optimization",
    )
    plot_floor_target_map(
        OUT_DIR / "floor_target_optimized.png",
        centers_np,
        tags,
        B_opt_np,
        target_weights_np,
        opt_lamp_positions,
        "After optimization",
    )

    # Save PyVista renders based on your original visualization script.
    render_room_pyvista(
        OUT_DIR / "room_initial.png",
        INIT_LAMP_POSITIONS,
        vertices,
        triangles,
        tags,
        B_initial_np,
        "Before optimization",
    )
    render_room_pyvista(
        OUT_DIR / "room_optimized.png",
        opt_lamp_positions,
        vertices,
        triangles,
        tags,
        B_opt_np,
        "After optimization",
    )

    print("Saved outputs to:", OUT_DIR.resolve())
    print("  - convergence.csv")
    print("  - optimized_lamps.csv")
    print("  - patch_solution_initial.csv")
    print("  - patch_solution_optimized.csv")
    print("  - solution.npz")
    print("  - convergence.png")
    print("  - floor_target_initial.png")
    print("  - floor_target_optimized.png")
    print("  - room_initial.png")
    print("  - room_optimized.png")


if __name__ == "__main__":
    main()

