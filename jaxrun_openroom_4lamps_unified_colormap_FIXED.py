#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Differentiable radiosity lighting optimization with JAX.

Modified version:
- Computation still uses sphere-based differentiable soft visibility.
- Visualization draws occluders as circumscribed rectangular boxes.
- Supports four optimized lamps.
- Outputs:
    results/patch_solution_initial.csv
    results/patch_solution_optimized.csv
    results/convergence.csv
    results/solution.npz
    results/top_view_initial.png
    results/top_view_optimized.png
    results/comparison_3d_45deg.png
    results/convergence.png

Run:
    python differentiable_radiosity_jax_demo_4lamps.py
"""

import os
import csv
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import Normalize
from matplotlib.collections import PolyCollection


# ============================================================
# 1. Basic smooth functions
# ============================================================

def softplus(x, eps=1e-2):
    """Smooth approximation of max(0, x)."""
    return eps * jnp.logaddexp(0.0, x / eps)


def safe_norm(x, axis=-1, eps=1e-12):
    """Safe Euclidean norm."""
    return jnp.sqrt(jnp.sum(x * x, axis=axis) + eps)


# ============================================================
# 2. Unstructured triangular room mesh
# ============================================================

def add_quad_as_two_triangles(vertices, triangles, p00, p10, p11, p01):
    """Add a quad as two triangles."""
    base = len(vertices)
    vertices.extend([p00, p10, p11, p01])
    triangles.append([base + 0, base + 1, base + 2])
    triangles.append([base + 0, base + 2, base + 3])


def make_rect_surface(vertices, triangles, origin, u_vec, v_vec, nu, nv, flip=False):
    """
    Create a triangulated rectangular surface.

    x(a,b) = origin + a*u_vec + b*v_vec, a,b in [0,1].
    """
    for i in range(nu):
        for j in range(nv):
            a0, a1 = i / nu, (i + 1) / nu
            b0, b1 = j / nv, (j + 1) / nv

            p00 = np.asarray(origin) + a0 * np.asarray(u_vec) + b0 * np.asarray(v_vec)
            p10 = np.asarray(origin) + a1 * np.asarray(u_vec) + b0 * np.asarray(v_vec)
            p11 = np.asarray(origin) + a1 * np.asarray(u_vec) + b1 * np.asarray(v_vec)
            p01 = np.asarray(origin) + a0 * np.asarray(u_vec) + b1 * np.asarray(v_vec)

            if not flip:
                add_quad_as_two_triangles(vertices, triangles, p00, p10, p11, p01)
            else:
                add_quad_as_two_triangles(vertices, triangles, p00, p01, p11, p10)


def create_room_mesh(nx=8, ny=8, nz=4, Lx=6.0, Ly=4.0, Lz=3.0):
    """
    Create a simple room as unstructured triangles:
    floor, ceiling, and four walls.
    """
    vertices = []
    triangles = []

    # Floor z=0, normal should point upward.
    make_rect_surface(
        vertices, triangles,
        origin=(0.0, 0.0, 0.0),
        u_vec=(Lx, 0.0, 0.0),
        v_vec=(0.0, Ly, 0.0),
        nu=nx, nv=ny, flip=False
    )

    # Ceiling z=Lz, normal should point downward.
    make_rect_surface(
        vertices, triangles,
        origin=(0.0, 0.0, Lz),
        u_vec=(Lx, 0.0, 0.0),
        v_vec=(0.0, Ly, 0.0),
        nu=nx, nv=ny, flip=True
    )

    # Wall y=0, normal roughly +y.
    make_rect_surface(
        vertices, triangles,
        origin=(0.0, 0.0, 0.0),
        u_vec=(Lx, 0.0, 0.0),
        v_vec=(0.0, 0.0, Lz),
        nu=nx, nv=nz, flip=True
    )

    # Wall y=Ly, normal roughly -y.
    make_rect_surface(
        vertices, triangles,
        origin=(0.0, Ly, 0.0),
        u_vec=(Lx, 0.0, 0.0),
        v_vec=(0.0, 0.0, Lz),
        nu=nx, nv=nz, flip=False
    )

    # Wall x=0, normal roughly +x.
    make_rect_surface(
        vertices, triangles,
        origin=(0.0, 0.0, 0.0),
        u_vec=(0.0, Ly, 0.0),
        v_vec=(0.0, 0.0, Lz),
        nu=ny, nv=nz, flip=False
    )

    # Wall x=Lx, normal roughly -x.
    make_rect_surface(
        vertices, triangles,
        origin=(Lx, 0.0, 0.0),
        u_vec=(0.0, Ly, 0.0),
        v_vec=(0.0, 0.0, Lz),
        nu=ny, nv=nz, flip=True
    )

    vertices = np.asarray(vertices, dtype=np.float32)
    triangles = np.asarray(triangles, dtype=np.int32)
    return vertices, triangles


def triangle_geometry(vertices, triangles):
    """Compute centers, normals, and areas for triangles."""
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]

    cross = np.cross(v1 - v0, v2 - v0)
    double_area = np.linalg.norm(cross, axis=1)
    area = 0.5 * double_area
    normals = cross / (double_area[:, None] + 1e-12)
    centers = (v0 + v1 + v2) / 3.0

    return centers.astype(np.float32), normals.astype(np.float32), area.astype(np.float32)


# ============================================================
# 3. Sphere soft visibility
# ============================================================

@jax.jit
def segment_to_sphere_signed_distance(p0, p1, c, R):
    """
    Signed distance between a line segment p0->p1 and a sphere.

    Positive: segment outside sphere.
    Zero: tangent.
    Negative: segment intersects sphere.
    """
    v = p1 - p0
    denom = jnp.dot(v, v) + 1e-12
    t = jnp.dot(c - p0, v) / denom
    t = jnp.clip(t, 0.0, 1.0)
    closest = p0 + t * v
    q = safe_norm(closest - c)
    return q - R


def soft_visibility_lamp_to_patches(
    lamp_pos,
    centers,
    sphere_centers,
    sphere_radii,
    eps_visibility=0.05
):
    """
    Product-form soft visibility:

        V_i = prod_k sigmoid(d_ik / eps_visibility)

    Computation uses spheres.
    """
    def one_patch(x):
        def one_sphere(c, R):
            d = segment_to_sphere_signed_distance(lamp_pos, x, c, R)
            return jax.nn.sigmoid(d / eps_visibility)

        vals = jax.vmap(one_sphere)(sphere_centers, sphere_radii)
        return jnp.prod(vals)

    return jax.vmap(one_patch)(centers)


def soft_visibility_patch_to_patch(
    centers,
    sphere_centers,
    sphere_radii,
    eps_visibility=0.05
):
    """
    Optional dense patch-to-patch soft visibility through the same sphere set.
    Returns V_ij.
    """
    def one_pair(xi, xj):
        def one_sphere(c, R):
            d = segment_to_sphere_signed_distance(xi, xj, c, R)
            return jax.nn.sigmoid(d / eps_visibility)

        vals = jax.vmap(one_sphere)(sphere_centers, sphere_radii)
        return jnp.prod(vals)

    return jax.vmap(lambda xi: jax.vmap(lambda xj: one_pair(xi, xj))(centers))(centers)


# ============================================================
# 4. Radiosity model
# ============================================================

@jax.jit
def build_form_factor_matrix_no_visibility(centers, normals, areas):
    """
    Dense patch-center form factor matrix F_ij.

        F_ij = A_j cos_i cos_j / (pi r_ij^2)

    Visibility between patches is not considered in this default function.
    """
    xi = centers[:, None, :]        # (N,1,3)
    xj = centers[None, :, :]        # (1,N,3)
    ni = normals[:, None, :]
    nj = normals[None, :, :]

    rij = xj - xi
    r = safe_norm(rij, axis=-1)
    w = rij / r[..., None]

    cos_i = jnp.maximum(0.0, jnp.sum(ni * w, axis=-1))
    cos_j = jnp.maximum(0.0, jnp.sum(nj * (-w), axis=-1))

    F = areas[None, :] * cos_i * cos_j / (jnp.pi * r**2 + 1e-12)

    # No self transfer.
    F = F.at[jnp.diag_indices(F.shape[0])].set(0.0)

    # Numerical safety: avoid row sums > 0.95.
    row_sum = jnp.sum(F, axis=1, keepdims=True)
    scale = jnp.where(row_sum > 0.95, 0.95 / (row_sum + 1e-12), 1.0)
    F = F * scale

    return F


def build_form_factor_matrix_with_sphere_visibility(
    centers,
    normals,
    areas,
    sphere_centers,
    sphere_radii,
    eps_visibility=0.05
):
    """
    Optional version with sphere-based patch-to-patch visibility.
    """
    F = build_form_factor_matrix_no_visibility(centers, normals, areas)
    Vij = soft_visibility_patch_to_patch(
        centers, sphere_centers, sphere_radii, eps_visibility
    )
    F = F * Vij
    F = F.at[jnp.diag_indices(F.shape[0])].set(0.0)
    return F


def build_rhs_lamp(
    lamp_pos,
    centers,
    normals,
    rho,
    sphere_centers,
    sphere_radii,
    intensity=5.0,
    eps_visibility=0.05,
    eps_cos=1e-2
):
    """
    Single-lamp direct source term:

        b_i = rho_i I smooth_max(n_i dot omega_i, 0) V_i / r_i^2

    where:
        omega_i = (p_lamp - x_i) / |p_lamp - x_i|

    Visibility computation uses spheres.
    """
    s = lamp_pos[None, :] - centers
    r = safe_norm(s, axis=1)
    omega = s / r[:, None]

    cos_raw = jnp.sum(normals * omega, axis=1)
    cos_smooth = softplus(cos_raw, eps_cos)

    V = soft_visibility_lamp_to_patches(
        lamp_pos, centers, sphere_centers, sphere_radii, eps_visibility
    )

    H = intensity * cos_smooth * V / (r**2 + 1e-12)
    b = rho * H
    return b


def build_rhs_lamps(
    params,
    centers,
    normals,
    rho,
    sphere_centers,
    sphere_radii,
    n_lamps=4,
    eps_visibility=0.05,
    eps_cos=1e-2,
):
    """
    Multi-lamp RHS.

    params = [
        x1, y1, z1, raw_I1,
        x2, y2, z2, raw_I2,
        ...
    ]

    Actual intensity:
        I_m = softplus(raw_I_m) + 1e-6

    Total source:
        b_i = sum_m b_i^(m)

    Visibility computation still uses spheres.
    """
    params = params.reshape((n_lamps, 4))
    b_total = jnp.zeros(centers.shape[0], dtype=jnp.float32)

    for m in range(n_lamps):
        lamp_pos = params[m, :3]
        intensity = softplus(params[m, 3], eps=1e-2) + 1e-6

        b_m = build_rhs_lamp(
            lamp_pos,
            centers,
            normals,
            rho,
            sphere_centers,
            sphere_radii,
            intensity=intensity,
            eps_visibility=eps_visibility,
            eps_cos=eps_cos,
        )

        b_total = b_total + b_m

    return b_total


@jax.jit
def solve_radiosity(A, b):
    """Solve A B = b."""
    return jnp.linalg.solve(A, b)


def objective(B, target, weights):
    """Weighted least-squares objective."""
    diff = B - target
    return 0.5 * jnp.sum(weights * diff * diff)


# ============================================================
# 5. Optimization
# ============================================================

def make_loss_fn(
    A,
    centers,
    normals,
    rho,
    sphere_centers,
    sphere_radii,
    target,
    weights,
    n_lamps=4,
):
    def loss_fn(params):
        b = build_rhs_lamps(
            params,
            centers,
            normals,
            rho,
            sphere_centers,
            sphere_radii,
            n_lamps=n_lamps,
        )
        B = solve_radiosity(A, b)
        return objective(B, target, weights)
    return loss_fn


def project_lamps_to_room(params, room_bounds, n_lamps=4):
    """Keep all lamp xyz coordinates inside the room. Raw intensity is not clipped."""
    p = np.asarray(params).copy()
    lower, upper = room_bounds

    for m in range(n_lamps):
        i0 = 4 * m
        p[i0:i0 + 3] = np.minimum(np.maximum(p[i0:i0 + 3], lower), upper)

    return p


def optimize_autodiff(
    A,
    centers,
    normals,
    rho,
    sphere_centers,
    sphere_radii,
    target,
    weights,
    init_params,
    room_bounds,
    n_lamps=4,
    lr=0.05,
    n_steps=200,
):
    """
    Direct autodiff optimization:

        p -> b(p) -> B(p) = A^{-1} b(p) -> J(B(p))
    """
    loss_fn = make_loss_fn(
        A, centers, normals, rho, sphere_centers, sphere_radii,
        target, weights, n_lamps=n_lamps
    )
    value_and_grad = jax.jit(jax.value_and_grad(loss_fn))

    params = jnp.asarray(init_params, dtype=jnp.float32)
    history = []

    # Manual Adam optimizer.
    m = jnp.zeros_like(params)
    v = jnp.zeros_like(params)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    for it in range(n_steps):
        loss, grad = value_and_grad(params)

        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        mhat = m / (1.0 - beta1 ** (it + 1))
        vhat = v / (1.0 - beta2 ** (it + 1))

        params = params - lr * mhat / (jnp.sqrt(vhat) + eps)

        params_np = project_lamps_to_room(np.asarray(params), room_bounds, n_lamps=n_lamps)
        params = jnp.asarray(params_np, dtype=jnp.float32)

        if it % 10 == 0 or it == n_steps - 1:
            print(f"[AD] iter={it:04d}, loss={float(loss):.6e}")

        history.append([it, float(loss), *np.asarray(params)])

    return params, np.asarray(history)


def optimize_manual_adjoint(
    A,
    centers,
    normals,
    rho,
    sphere_centers,
    sphere_radii,
    target,
    weights,
    init_params,
    room_bounds,
    n_lamps=4,
    lr=0.05,
    n_steps=200,
):
    """
    Manual adjoint version:

        A B = b(p)
        A^T lambda = dJ/dB
        dJ/dp = (db/dp)^T lambda

    JAX only differentiates the RHS b(p), not the linear solve.
    """
    A = jnp.asarray(A)

    def rhs_from_params(params):
        return build_rhs_lamps(
            params,
            centers,
            normals,
            rho,
            sphere_centers,
            sphere_radii,
            n_lamps=n_lamps,
        )

    rhs_from_params = jax.jit(rhs_from_params)

    def one_step(params):
        b, pullback = jax.vjp(rhs_from_params, params)
        B = jnp.linalg.solve(A, b)
        diff = B - target
        loss = 0.5 * jnp.sum(weights * diff * diff)

        dJ_dB = weights * diff
        lam = jnp.linalg.solve(A.T, dJ_dB)

        grad_params = pullback(lam)[0]
        return loss, grad_params

    one_step = jax.jit(one_step)

    params = jnp.asarray(init_params, dtype=jnp.float32)
    history = []

    # Manual Adam optimizer.
    m = jnp.zeros_like(params)
    v = jnp.zeros_like(params)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    for it in range(n_steps):
        loss, grad = one_step(params)

        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        mhat = m / (1.0 - beta1 ** (it + 1))
        vhat = v / (1.0 - beta2 ** (it + 1))

        params = params - lr * mhat / (jnp.sqrt(vhat) + eps)

        params_np = project_lamps_to_room(np.asarray(params), room_bounds, n_lamps=n_lamps)
        params = jnp.asarray(params_np, dtype=jnp.float32)

        if it % 10 == 0 or it == n_steps - 1:
            print(f"[Adjoint] iter={it:04d}, loss={float(loss):.6e}")

        history.append([it, float(loss), *np.asarray(params)])

    return params, np.asarray(history)


# ============================================================
# 6. Output
# ============================================================

def save_patch_csv(path, centers, normals, areas, rho, B, target, weights):
    """Save patch solution to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "patch_id",
            "center_x", "center_y", "center_z",
            "normal_x", "normal_y", "normal_z",
            "area", "rho", "B", "target", "weight"
        ])
        for i in range(len(centers)):
            writer.writerow([
                i,
                *centers[i].tolist(),
                *normals[i].tolist(),
                float(areas[i]),
                float(rho[i]),
                float(B[i]),
                float(target[i]),
                float(weights[i]),
            ])


def save_history_csv(path, history, n_lamps=4):
    """Save optimization history to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    header = ["iter", "loss"]
    for m in range(n_lamps):
        header.extend([
            f"lamp{m+1}_x",
            f"lamp{m+1}_y",
            f"lamp{m+1}_z",
            f"lamp{m+1}_raw_intensity_param",
        ])

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in history:
            writer.writerow(row.tolist())


def save_npz(path, **kwargs):
    """Save data to NPZ."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **kwargs)


# ============================================================
# 7. Plotting helpers
# ============================================================

def get_lamp_positions_and_intensities(params, n_lamps=4):
    """Convert flat parameter vector to positions and physical intensities."""
    params = np.asarray(params).reshape((n_lamps, 4))
    lamp_positions = params[:, :3]
    lamp_intensities = np.array([
        float(softplus(jnp.asarray(params[m, 3]), eps=1e-2) + 1e-6)
        for m in range(n_lamps)
    ], dtype=np.float32)
    return lamp_positions, lamp_intensities


def add_box_3d(ax, center, radius, alpha=0.12):
    """
    Draw a circumscribed rectangular box for a sphere.

    The actual computation uses the sphere:
        |x - c| <= R

    The visualization uses:
        [cx-R,cx+R] x [cy-R,cy+R] x [cz-R,cz+R]
    """
    cx, cy, cz = center
    R = radius

    x0, x1 = cx - R, cx + R
    y0, y1 = cy - R, cy + R
    z0, z1 = cz - R, cz + R

    vertices = np.array([
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ])

    faces = [
        [vertices[i] for i in [0, 1, 2, 3]],
        [vertices[i] for i in [4, 5, 6, 7]],
        [vertices[i] for i in [0, 1, 5, 4]],
        [vertices[i] for i in [2, 3, 7, 6]],
        [vertices[i] for i in [1, 2, 6, 5]],
        [vertices[i] for i in [0, 3, 7, 4]],
    ]

    poly = Poly3DCollection(faces, alpha=alpha, edgecolor="k", linewidths=0.5)
    ax.add_collection3d(poly)


def plot_top_view(
    path,
    centers,
    B,
    target,
    lamp_positions,
    sphere_centers,
    sphere_radii,
    title,
    vmin=None,
    vmax=None,
):
    """
    Top view of floor radiosity.

    Occluders are drawn as rectangular footprints:
        [cx-R,cx+R] x [cy-R,cy+R]

    vmin/vmax should be supplied for before/after comparisons.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    centers = np.asarray(centers)
    B = np.asarray(B)
    lamp_positions = np.asarray(lamp_positions)
    sphere_centers = np.asarray(sphere_centers)
    sphere_radii = np.asarray(sphere_radii)

    floor_mask = centers[:, 2] < 0.05
    pts = centers[floor_mask]
    vals = B[floor_mask]

    if vmin is None:
        vmin = float(np.min(vals))
    if vmax is None:
        vmax = float(np.max(vals))
    if abs(vmax - vmin) < 1.0e-12:
        vmax = vmin + 1.0e-12

    plt.figure(figsize=(7, 5))
    sc = plt.scatter(
        pts[:, 0],
        pts[:, 1],
        c=vals,
        s=35,
        marker="s",
        cmap="viridis",
        vmin=float(vmin),
        vmax=float(vmax),
    )
    plt.colorbar(sc, label="Radiosity B")

    for i, lp in enumerate(lamp_positions):
        plt.scatter([lp[0]], [lp[1]], marker="*", s=180, label=f"Lamp {i+1}")

    for c, R in zip(sphere_centers, sphere_radii):
        rect = plt.Rectangle(
            (c[0] - R, c[1] - R),
            2.0 * R,
            2.0 * R,
            fill=False,
            linewidth=2,
        )
        plt.gca().add_patch(rect)

    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(title)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def select_open_room_patches(centers, room_size):
    """
    Select visible patches for open-room 3D visualization.

    Keep:
        floor
        back wall y = Ly
        left wall x = 0
        right wall x = Lx

    Remove:
        ceiling
        front wall y = 0

    This only affects visualization. The radiosity computation still uses all patches.
    """
    centers = np.asarray(centers)
    Lx, Ly, Lz = room_size

    tol = 1.0e-4

    floor = centers[:, 2] < tol
    back_wall = np.abs(centers[:, 1] - Ly) < tol
    left_wall = centers[:, 0] < tol
    right_wall = np.abs(centers[:, 0] - Lx) < tol

    return floor | back_wall | left_wall | right_wall


def compute_shared_colormap_range(centers, B_initial, B_optimized, room_size, mode="all_visible"):
    """
    Compute a single shared color range for all before/after comparison plots.

    mode:
        "all_visible":
            floor + back wall + left wall + right wall

        "floor":
            floor patches only

    The default is "all_visible", so the 3D open-room plot, the floor plot,
    and both top-view plots use one consistent colormap range.
    """
    centers = np.asarray(centers)
    B_initial = np.asarray(B_initial)
    B_optimized = np.asarray(B_optimized)

    if mode == "floor":
        mask = centers[:, 2] < 0.05
    elif mode == "all_visible":
        mask = select_open_room_patches(centers, room_size)
    else:
        raise ValueError(f"Unknown colormap range mode: {mode}")

    if not np.any(mask):
        raise ValueError("No patches selected for shared colormap range.")

    vals = np.concatenate([
        B_initial[mask].ravel(),
        B_optimized[mask].ravel(),
    ])

    vmin = float(np.min(vals))
    vmax = float(np.max(vals))

    if abs(vmax - vmin) < 1.0e-12:
        vmax = vmin + 1.0e-12

    return vmin, vmax


def plot_3d_solution(
    ax,
    vertices,
    triangles,
    centers,
    B,
    lamp_positions,
    lamp_intensities,
    sphere_centers,
    sphere_radii,
    room_size,
    title,
    vmin,
    vmax,
):
    """
    Open-room 3D visualization with triangular surface patches.

    The computation still uses the complete closed room.
    For visualization only, this removes:
        - ceiling
        - front wall y=0
    """
    vertices = np.asarray(vertices)
    triangles = np.asarray(triangles)
    centers = np.asarray(centers)
    B = np.asarray(B)
    lamp_positions = np.asarray(lamp_positions)
    lamp_intensities = np.asarray(lamp_intensities)

    keep = select_open_room_patches(centers, room_size)

    tri_vertices = vertices[triangles[keep]]
    B_plot = B[keep]

    norm = Normalize(vmin=float(vmin), vmax=float(vmax))
    cmap = plt.get_cmap("viridis")
    facecolors = cmap(norm(B_plot))

    surf = Poly3DCollection(
        tri_vertices,
        facecolors=facecolors,
        edgecolors="k",
        linewidths=0.08,
        alpha=0.95,
    )
    ax.add_collection3d(surf)

    Imax = max(float(np.max(lamp_intensities)), 1.0e-12)
    for i, lp in enumerate(lamp_positions):
        size = 120.0 + 260.0 * float(lamp_intensities[i] / Imax)
        ax.scatter(
            [lp[0]], [lp[1]], [lp[2]],
            marker="*",
            s=size,
            edgecolors="k",
            linewidths=0.6,
        )
        ax.text(lp[0], lp[1], lp[2] + 0.08, f"L{i+1}", fontsize=8)

    for c, R in zip(sphere_centers, sphere_radii):
        add_box_3d(ax, c, R, alpha=0.12)

    Lx, Ly, Lz = room_size
    ax.set_xlim(0.0, Lx)
    ax.set_ylim(0.0, Ly)
    ax.set_zlim(0.0, Lz)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(title)

    ax.view_init(elev=28, azim=-55)

    try:
        ax.set_box_aspect((Lx, Ly, Lz))
    except Exception:
        pass

    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(B_plot)
    return mappable


def plot_3d_before_after_comparison(
    path,
    vertices,
    triangles,
    centers,
    B_initial,
    B_optimized,
    init_lamp_positions,
    init_lamp_intensities,
    opt_lamp_positions,
    opt_lamp_intensities,
    sphere_centers,
    sphere_radii,
    room_size,
    vmin,
    vmax,
):
    """
    Create one open-room 3D figure comparing initial and optimized solutions.

    vmin/vmax are supplied from the global shared colormap range.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    sc1 = plot_3d_solution(
        ax1,
        vertices,
        triangles,
        centers,
        B_initial,
        init_lamp_positions,
        init_lamp_intensities,
        sphere_centers,
        sphere_radii,
        room_size,
        "Before optimization",
        vmin,
        vmax,
    )

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    sc2 = plot_3d_solution(
        ax2,
        vertices,
        triangles,
        centers,
        B_optimized,
        opt_lamp_positions,
        opt_lamp_intensities,
        sphere_centers,
        sphere_radii,
        room_size,
        "After optimization",
        vmin,
        vmax,
    )

    cbar = fig.colorbar(sc2, ax=[ax1, ax2], shrink=0.65, pad=0.08)
    cbar.set_label("Radiosity B")

    fig.suptitle("Open-room 3D comparison: floor and visible wall brightness")
    plt.savefig(path, dpi=240, bbox_inches="tight")
    plt.close()


def plot_floor_patch_before_after_comparison(
    path,
    vertices,
    triangles,
    centers,
    B_initial,
    B_optimized,
    init_lamp_positions,
    opt_lamp_positions,
    sphere_centers,
    sphere_radii,
    vmin,
    vmax,
):
    """
    Plot floor brightness as actual triangular patches in the x-y plane.

    vmin/vmax are supplied from the global shared colormap range.
    This makes this figure directly comparable with the 3D figure.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    vertices = np.asarray(vertices)
    triangles = np.asarray(triangles)
    centers = np.asarray(centers)
    B_initial = np.asarray(B_initial)
    B_optimized = np.asarray(B_optimized)

    floor_ids = np.where(centers[:, 2] < 0.05)[0]
    floor_tris_xy = vertices[triangles[floor_ids]][:, :, :2]

    vals0 = B_initial[floor_ids]
    vals1 = B_optimized[floor_ids]

    norm = Normalize(vmin=float(vmin), vmax=float(vmax))
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    for ax, vals, lamps, title in [
        (axes[0], vals0, init_lamp_positions, "Floor before optimization"),
        (axes[1], vals1, opt_lamp_positions, "Floor after optimization"),
    ]:
        pc = PolyCollection(
            floor_tris_xy,
            array=vals,
            cmap=cmap,
            norm=norm,
            edgecolors="face",
            linewidths=0.15,
        )
        ax.add_collection(pc)

        for i, lp in enumerate(lamps):
            ax.scatter([lp[0]], [lp[1]], marker="*", s=180, edgecolors="k")
            ax.text(lp[0], lp[1], f" L{i+1}", fontsize=8)

        for c, R in zip(sphere_centers, sphere_radii):
            rect = plt.Rectangle(
                (c[0] - R, c[1] - R),
                2.0 * R,
                2.0 * R,
                fill=False,
                linewidth=1.5,
            )
            ax.add_patch(rect)

        ax.autoscale_view()
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(title)

    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes)
    cbar.set_label("Radiosity B")
    fig.suptitle("Floor patch brightness comparison")
    plt.savefig(path, dpi=240)
    plt.close()


def plot_convergence(path, history):
    """Plot optimization convergence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.semilogy(history[:, 0], history[:, 1])
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Optimization convergence")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


# ============================================================
# 8. Main example
# ============================================================

def main():
    print("JAX devices:", jax.devices())
    print("Default backend:", jax.default_backend())

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    # Room and patches.
    Lx, Ly, Lz = 6.0, 4.0, 3.0
    room_size = (Lx, Ly, Lz)

    vertices, triangles = create_room_mesh(nx=8, ny=8, nz=4, Lx=Lx, Ly=Ly, Lz=Lz)
    centers_np, normals_np, areas_np = triangle_geometry(vertices, triangles)
    N = len(centers_np)
    print(f"Number of patches: {N}")

    centers = jnp.asarray(centers_np)
    normals = jnp.asarray(normals_np)
    areas = jnp.asarray(areas_np)

    # Reflectivity.
    rho_np = np.full(N, 0.65, dtype=np.float32)

    # Floor slightly darker.
    rho_np[centers_np[:, 2] < 0.05] = 0.45
    rho = jnp.asarray(rho_np)

    # Spherical occluders.
    #
    # Computation uses these spheres.
    # Visualization draws the circumscribed rectangular boxes.
    sphere_centers_np = np.array([
        # column-like obstacle represented by stacked spheres
        [3.0, 2.0, 0.6],
        [3.0, 2.0, 1.2],
        [3.0, 2.0, 1.8],
        [3.0, 2.0, 2.4],

        # table-like obstacle represented by four spheres
        [1.8, 2.8, 0.8],
        [2.2, 2.8, 0.8],
        [1.8, 3.2, 0.8],
        [2.2, 3.2, 0.8],
    ], dtype=np.float32)

    sphere_radii_np = np.array([
        0.28, 0.28, 0.28, 0.28,
        0.35, 0.35, 0.35, 0.35,
    ], dtype=np.float32)

    sphere_centers = jnp.asarray(sphere_centers_np)
    sphere_radii = jnp.asarray(sphere_radii_np)

    # Build radiosity matrix:
    #
    #     A B = b
    #     A = I - R F
    #
    print("Building dense form factor matrix...")
    F = build_form_factor_matrix_no_visibility(centers, normals, areas)
    R = jnp.diag(rho)
    A = jnp.eye(N, dtype=jnp.float32) - R @ F

    # Target: illuminate a floor region near the right side of the room.
    floor = centers_np[:, 2] < 0.05
    target_np = np.zeros(N, dtype=np.float32)
    weights_np = np.zeros(N, dtype=np.float32)

    x = centers_np[:, 0]
    y = centers_np[:, 1]

    desired_region = floor & (x > 3.5) & (x < 5.5) & (y > 1.0) & (y < 3.0)
    target_np[desired_region] = 0.55
    weights_np[desired_region] = 5.0

    # Weakly penalize brightness outside target floor region.
    other_floor = floor & (~desired_region)
    target_np[other_floor] = 0.15
    weights_np[other_floor] = 0.5

    target = jnp.asarray(target_np)
    weights = jnp.asarray(weights_np)

    # Four lamps:
    #
    # params = [
    #     x1, y1, z1, raw_I1,
    #     x2, y2, z2, raw_I2,
    #     x3, y3, z3, raw_I3,
    #     x4, y4, z4, raw_I4,
    # ]
    #
    # Actual intensity:
    #     I_m = softplus(raw_I_m) + 1e-6
    #
    n_lamps = 4
    init_params = np.array([
        # x,   y,   z,   raw_intensity
        # z is set lower than before to reduce excessive ceiling illumination.
        # raw_intensity is increased so floor values are not numerically too dark.
        1.2, 1.0, 2.2, 10.0,
        1.2, 3.0, 2.2, 10.0,
        4.8, 1.0, 2.2, 10.0,
        4.8, 3.0, 2.2, 10.0,
    ], dtype=np.float32)

    # Room bounds for lamp xyz.
    room_bounds = (
        np.array([0.3, 0.3, 0.5], dtype=np.float32),
        np.array([Lx - 0.3, Ly - 0.3, Lz - 0.5], dtype=np.float32),
    )

    # Initial solution for before/after comparison.
    init_lamp_positions, init_lamp_intensities = get_lamp_positions_and_intensities(
        init_params, n_lamps=n_lamps
    )

    b_initial = build_rhs_lamps(
        jnp.asarray(init_params),
        centers,
        normals,
        rho,
        sphere_centers,
        sphere_radii,
        n_lamps=n_lamps,
    )
    B_initial = solve_radiosity(A, b_initial)

    # Choose optimization mode.
    use_manual_adjoint = True

    if use_manual_adjoint:
        params_opt, history = optimize_manual_adjoint(
            A, centers, normals, rho,
            sphere_centers, sphere_radii,
            target, weights,
            init_params, room_bounds,
            n_lamps=n_lamps,
            lr=0.04, n_steps=180,
        )
    else:
        params_opt, history = optimize_autodiff(
            A, centers, normals, rho,
            sphere_centers, sphere_radii,
            target, weights,
            init_params, room_bounds,
            n_lamps=n_lamps,
            lr=0.04, n_steps=180,
        )

    opt_lamp_positions, opt_lamp_intensities = get_lamp_positions_and_intensities(
        np.asarray(params_opt), n_lamps=n_lamps
    )

    print("Initial lamp positions:")
    print(init_lamp_positions)
    print("Initial lamp intensities:")
    print(init_lamp_intensities)

    print("Optimized lamp positions:")
    print(opt_lamp_positions)
    print("Optimized lamp intensities:")
    print(opt_lamp_intensities)

    b_optimized = build_rhs_lamps(
        params_opt,
        centers,
        normals,
        rho,
        sphere_centers,
        sphere_radii,
        n_lamps=n_lamps,
    )
    B_optimized = solve_radiosity(A, b_optimized)

    centers_out = np.asarray(centers)
    normals_out = np.asarray(normals)
    areas_out = np.asarray(areas)
    rho_out = np.asarray(rho)
    B_initial_out = np.asarray(B_initial)
    B_optimized_out = np.asarray(B_optimized)
    target_out = np.asarray(target)
    weights_out = np.asarray(weights)

    # Save CSV outputs.
    save_patch_csv(
        out_dir / "patch_solution_initial.csv",
        centers_out, normals_out, areas_out,
        rho_out, B_initial_out, target_out, weights_out,
    )

    save_patch_csv(
        out_dir / "patch_solution_optimized.csv",
        centers_out, normals_out, areas_out,
        rho_out, B_optimized_out, target_out, weights_out,
    )

    save_history_csv(out_dir / "convergence.csv", history, n_lamps=n_lamps)

    # Save NPZ output.
    save_npz(
        out_dir / "solution.npz",
        vertices=vertices,
        triangles=triangles,
        centers=centers_out,
        normals=normals_out,
        areas=areas_out,
        rho=rho_out,
        B_initial=B_initial_out,
        B_optimized=B_optimized_out,
        target=target_out,
        weights=weights_out,
        init_params=init_params,
        optimized_params=np.asarray(params_opt),
        init_lamp_positions=init_lamp_positions,
        init_lamp_intensities=init_lamp_intensities,
        optimized_lamp_positions=opt_lamp_positions,
        optimized_lamp_intensities=opt_lamp_intensities,
        sphere_centers=sphere_centers_np,
        sphere_radii=sphere_radii_np,
    )

    # ============================================================
    # Plotting with one unified colormap range
    # ============================================================
    #
    # All before/after comparison figures must use exactly the same color scale.
    # Otherwise, the same color would correspond to different Radiosity B values.
    #
    shared_vmin, shared_vmax = compute_shared_colormap_range(
        centers_out,
        B_initial_out,
        B_optimized_out,
        room_size,
        mode="all_visible",
    )

    print("Shared colormap range:")
    print("  vmin =", shared_vmin)
    print("  vmax =", shared_vmax)

    # Plot top views with the same global color range.
    plot_top_view(
        out_dir / "top_view_initial.png",
        centers_out,
        B_initial_out,
        target_out,
        init_lamp_positions,
        sphere_centers_np,
        sphere_radii_np,
        title="Top view before optimization",
        vmin=shared_vmin,
        vmax=shared_vmax,
    )

    plot_top_view(
        out_dir / "top_view_optimized.png",
        centers_out,
        B_optimized_out,
        target_out,
        opt_lamp_positions,
        sphere_centers_np,
        sphere_radii_np,
        title="Top view after optimization",
        vmin=shared_vmin,
        vmax=shared_vmax,
    )

    # Plot open-room 3D before/after comparison with the same global color range.
    plot_3d_before_after_comparison(
        out_dir / "comparison_3d_45deg.png",
        vertices,
        triangles,
        centers_out,
        B_initial_out,
        B_optimized_out,
        init_lamp_positions,
        init_lamp_intensities,
        opt_lamp_positions,
        opt_lamp_intensities,
        sphere_centers_np,
        sphere_radii_np,
        room_size,
        vmin=shared_vmin,
        vmax=shared_vmax,
    )

    # Plot floor patch before/after comparison with the same global color range.
    plot_floor_patch_before_after_comparison(
        out_dir / "floor_patch_comparison.png",
        vertices,
        triangles,
        centers_out,
        B_initial_out,
        B_optimized_out,
        init_lamp_positions,
        opt_lamp_positions,
        sphere_centers_np,
        sphere_radii_np,
        vmin=shared_vmin,
        vmax=shared_vmax,
    )

    # Plot convergence.
    plot_convergence(out_dir / "convergence.png", history)

    print("Saved outputs to:", out_dir.resolve())
    print("  - patch_solution_initial.csv")
    print("  - patch_solution_optimized.csv")
    print("  - convergence.csv")
    print("  - solution.npz")
    print("  - top_view_initial.png")
    print("  - top_view_optimized.png")
    print("  - comparison_3d_45deg.png")
    print("  - floor_patch_comparison.png")
    print("  - convergence.png")
    print("  - all comparison figures use shared viridis colormap range")


if __name__ == "__main__":
    main()
