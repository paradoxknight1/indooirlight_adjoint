#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export factory optimisation geometry to 3D object files.

This script reads the optimisation output directory and exports geometry files
that can be opened in Blender, ParaView, MeshLab, FreeCAD, etc.

Default input:
    results_factory_gpu_analytic_30lamps_dense1000_spheres/
        solution.npz
        optimized_lamps.csv
        occluder_spheres.csv

Default output:
    results_factory_gpu_analytic_30lamps_dense1000_spheres/export_3d_objects/

Exported files
--------------
Real physical geometry:
    factory_real_geometry.stl
    factory_real_geometry.obj
    factory_real_geometry.ply

Computational sphere envelope:
    occluder_sphere_envelope.stl
    occluder_sphere_envelope.ply

Optimized lamp bulbs:
    optimized_lamps.stl
    optimized_lamps.ply

Floor brightness point cloud:
    floor_brightness_points.ply

Combined scene:
    factory_scene_real_geometry_with_lamps.stl
    factory_scene_real_geometry_with_lamps.ply

Notes
-----
1. STL does not store vertex colours. Use PLY if you want to preserve scalar or
   RGB information.
2. The real-geometry export uses actual cylinders, boxes, pipes, and perforated
   table surface. It does not replace the visible geometry by spheres.
3. The occluder_sphere_envelope export is provided separately so you can inspect
   the computational occlusion model if needed.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pyvista as pv


# ============================================================
# User configuration
# ============================================================

RESULT_DIR = Path("results_factory_gpu_analytic_30lamps_dense1000_spheres")
OUT_DIR = RESULT_DIR / "export_3d_objects"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SOLUTION_NPZ = RESULT_DIR / "solution.npz"
LAMPS_CSV = RESULT_DIR / "optimized_lamps.csv"
SPHERES_CSV = RESULT_DIR / "occluder_spheres.csv"

# Factory geometry. Must match the optimisation script.
FACTORY_LENGTH = 18.0
FACTORY_WIDTH = 10.0
SIDE_WALL_HEIGHT = 5.0
ROOF_RADIUS = FACTORY_WIDTH / 2.0
ROOF_CENTER_Z = SIDE_WALL_HEIGHT
ROOF_PEAK_Z = SIDE_WALL_HEIGHT + ROOF_RADIUS

# Geometry resolution for export. Increase for smoother STL, decrease for smaller files.
CYLINDER_RESOLUTION = 64
PIPE_RESOLUTION = 36
ROOF_NX = 96
ROOF_NT = 48
ROOF_CAP_NR = 18
ROOF_CAP_NT = 48

# For dense sphere envelope export.
SPHERE_EXPORT_RES_THETA = 20
SPHERE_EXPORT_RES_PHI = 12

# Lamp visual sphere radius.
LAMP_RADIUS = 0.13

# If True, export computational sphere envelope. This can be large for ~1000 spheres.
EXPORT_SPHERE_ENVELOPE = True


# ============================================================
# Readers
# ============================================================

def read_lamps_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    initial = []
    optimized = []

    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            initial.append([
                float(row["x_initial"]),
                float(row["y_initial"]),
                float(row["z_initial"]),
            ])
            optimized.append([
                float(row["x_optimized"]),
                float(row["y_optimized"]),
                float(row["z_optimized"]),
            ])

    return np.asarray(initial, dtype=float), np.asarray(optimized, dtype=float)


def read_occluder_spheres_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    names = []
    centers = []
    radii = []

    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            names.append(row["name"])
            centers.append([
                float(row["center_x"]),
                float(row["center_y"]),
                float(row["center_z"]),
            ])
            radii.append(float(row["radius"]))

    return (
        np.asarray(centers, dtype=float),
        np.asarray(radii, dtype=float),
        np.asarray(names, dtype=object),
    )


def load_solution(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Cannot find solution file: {path}")
    return dict(np.load(path, allow_pickle=True))


# ============================================================
# Generic mesh operations
# ============================================================

def merge_meshes(meshes: list[pv.PolyData]) -> pv.PolyData:
    valid = [m.extract_surface().triangulate() for m in meshes if m is not None and m.n_points > 0]
    if not valid:
        raise RuntimeError("No valid meshes to merge.")

    merged = valid[0]
    for m in valid[1:]:
        merged = merged.merge(m, merge_points=False)

    return merged.clean(tolerance=1.0e-10)


def save_mesh_all(mesh: pv.PolyData, stem: str, out_dir: Path = OUT_DIR) -> None:
    mesh = mesh.extract_surface().triangulate().clean(tolerance=1.0e-10)

    stl_path = out_dir / f"{stem}.stl"
    obj_path = out_dir / f"{stem}.obj"
    ply_path = out_dir / f"{stem}.ply"

    mesh.save(stl_path)
    mesh.save(obj_path)
    mesh.save(ply_path)

    print(f"Saved {stl_path}")
    print(f"Saved {obj_path}")
    print(f"Saved {ply_path}")


def save_mesh_stl_ply(mesh: pv.PolyData, stem: str, out_dir: Path = OUT_DIR) -> None:
    mesh = mesh.extract_surface().triangulate().clean(tolerance=1.0e-10)

    stl_path = out_dir / f"{stem}.stl"
    ply_path = out_dir / f"{stem}.ply"

    mesh.save(stl_path)
    mesh.save(ply_path)

    print(f"Saved {stl_path}")
    print(f"Saved {ply_path}")


# ============================================================
# Factory shell geometry
# ============================================================

def make_box(center, size) -> pv.PolyData:
    return pv.Cube(
        center=center,
        x_length=size[0],
        y_length=size[1],
        z_length=size[2],
    ).extract_surface().triangulate()


def make_semi_cylindrical_roof_mesh(
    length: float = FACTORY_LENGTH,
    radius: float = ROOF_RADIUS,
    z0: float = ROOF_CENTER_Z,
    nx: int = ROOF_NX,
    nt: int = ROOF_NT,
) -> pv.PolyData:
    xs = np.linspace(-length / 2.0, length / 2.0, nx + 1)
    theta = np.linspace(np.pi, 0.0, nt + 1)

    points = []
    for x in xs:
        for th in theta:
            y = radius * np.cos(th)
            z = z0 + radius * np.sin(th)
            points.append([x, y, z])

    points = np.asarray(points, dtype=float)

    faces = []
    ntheta = nt + 1
    for i in range(nx):
        for j in range(nt):
            p00 = i * ntheta + j
            p10 = (i + 1) * ntheta + j
            p11 = (i + 1) * ntheta + (j + 1)
            p01 = i * ntheta + (j + 1)
            faces.extend([4, p00, p10, p11, p01])

    return pv.PolyData(points, np.asarray(faces, dtype=np.int64)).triangulate()


def make_end_roof_cap_mesh(
    x: float,
    radius: float = ROOF_RADIUS,
    z0: float = ROOF_CENTER_Z,
    nr: int = ROOF_CAP_NR,
    nt: int = ROOF_CAP_NT,
) -> pv.PolyData:
    points = []
    for ir in range(nr + 1):
        r = radius * ir / nr
        for jt in range(nt + 1):
            th = np.pi - np.pi * jt / nt
            y = r * np.cos(th)
            z = z0 + r * np.sin(th)
            points.append([x, y, z])

    points = np.asarray(points, dtype=float)
    faces = []
    row = nt + 1
    for ir in range(nr):
        for jt in range(nt):
            p00 = ir * row + jt
            p10 = (ir + 1) * row + jt
            p11 = (ir + 1) * row + jt + 1
            p01 = ir * row + jt + 1
            if ir == 0:
                faces.extend([3, p00, p10, p11])
            else:
                faces.extend([4, p00, p10, p11, p01])

    return pv.PolyData(points, np.asarray(faces, dtype=np.int64)).triangulate()


def build_factory_shell_mesh() -> pv.PolyData:
    L = FACTORY_LENGTH
    W = FACTORY_WIDTH
    Hs = SIDE_WALL_HEIGHT

    meshes = []

    # Floor slab.
    meshes.append(make_box((0.0, 0.0, -0.035), (L, W, 0.06)))

    # Rectangular side/end walls.
    meshes.append(make_box((0.0, -W / 2.0, Hs / 2.0), (L, 0.07, Hs)))
    meshes.append(make_box((0.0,  W / 2.0, Hs / 2.0), (L, 0.07, Hs)))
    meshes.append(make_box((-L / 2.0, 0.0, Hs / 2.0), (0.07, W, Hs)))
    meshes.append(make_box(( L / 2.0, 0.0, Hs / 2.0), (0.07, W, Hs)))

    # Semi-cylindrical roof and end caps.
    meshes.append(make_semi_cylindrical_roof_mesh())
    meshes.append(make_end_roof_cap_mesh(-L / 2.0))
    meshes.append(make_end_roof_cap_mesh( L / 2.0))

    return merge_meshes(meshes)


# ============================================================
# Real obstacle geometry
# ============================================================

def make_vertical_cylinder(xy, radius: float, z_min: float, z_max: float, resolution: int = CYLINDER_RESOLUTION) -> pv.PolyData:
    return pv.Cylinder(
        center=(xy[0], xy[1], 0.5 * (z_min + z_max)),
        direction=(0.0, 0.0, 1.0),
        radius=radius,
        height=z_max - z_min,
        resolution=resolution,
        capping=True,
    ).extract_surface().triangulate()


def make_horizontal_cylinder_between(start, end, radius: float, resolution: int = PIPE_RESOLUTION) -> pv.PolyData:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    center = 0.5 * (start + end)
    direction = end - start
    height = float(np.linalg.norm(direction))
    direction = direction / (height + 1.0e-14)

    return pv.Cylinder(
        center=tuple(center),
        direction=tuple(direction),
        radius=radius,
        height=height,
        resolution=resolution,
        capping=True,
    ).extract_surface().triangulate()


def make_machine_block(box_min, box_max) -> pv.PolyData:
    box_min = np.asarray(box_min, dtype=float)
    box_max = np.asarray(box_max, dtype=float)
    center = 0.5 * (box_min + box_max)
    size = box_max - box_min
    return make_box(tuple(center), tuple(size))


def make_perforated_table_board(
    center=(4.4, 2.0, 1.05),
    size=(3.3, 1.65, 0.18),
    hole_centers_local=None,
    hole_radius=0.23,
    nx=160,
    ny=90,
) -> pv.PolyData:
    """
    Top perforated plate surface with actual circular holes.
    """
    if hole_centers_local is None:
        hole_centers_local = [
            (-0.95, -0.45), (0.00, -0.45), (0.95, -0.45),
            (-0.95,  0.45), (0.00,  0.45), (0.95,  0.45),
        ]

    cx, cy, cz = center
    sx, sy, sz = size

    xs = np.linspace(-sx / 2.0, sx / 2.0, nx + 1)
    ys = np.linspace(-sy / 2.0, sy / 2.0, ny + 1)

    points = []
    index = -np.ones((nx + 1, ny + 1), dtype=int)

    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            in_hole = False
            for hx, hy in hole_centers_local:
                if (x - hx) ** 2 + (y - hy) ** 2 < hole_radius ** 2:
                    in_hole = True
                    break
            if not in_hole:
                index[i, j] = len(points)
                points.append([cx + x, cy + y, cz + sz / 2.0 + 0.005])

    faces = []
    for i in range(nx):
        for j in range(ny):
            ids = [
                index[i, j],
                index[i + 1, j],
                index[i + 1, j + 1],
                index[i, j + 1],
            ]
            if min(ids) >= 0:
                faces.extend([4, *ids])

    return pv.PolyData(np.asarray(points, dtype=float), np.asarray(faces, dtype=np.int64)).triangulate()


def make_ring(center, major_radius: float, minor_radius: float) -> pv.PolyData:
    torus = pv.ParametricTorus(
        ringradius=major_radius,
        crosssectionradius=minor_radius,
        u_res=72,
        v_res=8,
    )
    torus.points += np.asarray(center, dtype=float)
    return torus.extract_surface().triangulate()


def build_perforated_table_mesh() -> pv.PolyData:
    table_center = np.array([4.4, 2.0, 1.05], dtype=float)
    table_size = np.array([3.3, 1.65, 0.18], dtype=float)

    meshes = []

    # Thin solid body to show thickness. This body does not have holes, while
    # the top surface does. For exact manufacturing geometry, a CAD boolean
    # subtraction step would be better; for visual inspection this is robust.
    meshes.append(make_box(tuple(table_center), tuple(table_size)))

    # Perforated top surface.
    meshes.append(make_perforated_table_board(center=tuple(table_center), size=tuple(table_size)))

    # Hole rim rings.
    hole_centers = [
        (-0.95, -0.45), (0.00, -0.45), (0.95, -0.45),
        (-0.95,  0.45), (0.00,  0.45), (0.95,  0.45),
    ]
    for hx, hy in hole_centers:
        meshes.append(
            make_ring(
                center=(table_center[0] + hx, table_center[1] + hy, table_center[2] + table_size[2] / 2.0 + 0.014),
                major_radius=0.23,
                minor_radius=0.012,
            )
        )

    # Four cylindrical legs.
    for dx in [-1.45, 1.45]:
        for dy in [-0.72, 0.72]:
            meshes.append(
                make_vertical_cylinder(
                    xy=(table_center[0] + dx, table_center[1] + dy),
                    radius=0.08,
                    z_min=0.0,
                    z_max=1.05,
                    resolution=32,
                )
            )

    return merge_meshes(meshes)


def build_real_obstacles_mesh() -> pv.PolyData:
    meshes = []

    # Large cylindrical tanks.
    meshes.append(make_vertical_cylinder((-5.7, -2.8), 0.70, 0.15, 4.20, resolution=96))
    meshes.append(make_vertical_cylinder((-5.7,  2.8), 0.70, 0.15, 4.20, resolution=96))

    # Structural columns.
    for x in [-7.5, -2.5, 2.5, 7.5]:
        for y in [-4.15, 4.15]:
            meshes.append(make_vertical_cylinder((x, y), 0.16, 0.0, 5.0, resolution=48))

    # Rectangular machines/racks.
    meshes.append(make_machine_block((-2.6, -4.1, 0.00), ( 1.2, -2.65, 1.75)))
    meshes.append(make_machine_block(( 2.8, -4.0, 0.00), ( 6.4, -2.55, 1.55)))
    meshes.append(make_machine_block((-1.4,  2.45, 0.00), ( 2.5,  3.95, 2.10)))

    # Conveyor.
    meshes.append(make_machine_block((-6.5, -0.45, 0.70), ( 6.5,  0.45, 1.25)))

    # Perforated table.
    meshes.append(build_perforated_table_mesh())

    # Overhead pipes.
    meshes.append(make_horizontal_cylinder_between((-8.2, 0.0, 4.65), ( 8.2, 0.0, 4.65), 0.18))
    meshes.append(make_horizontal_cylinder_between((-3.0, -4.2, 4.35), (-3.0,  4.2, 4.35), 0.15))

    return merge_meshes(meshes)


def build_lamp_mesh(lamp_positions: np.ndarray) -> pv.PolyData:
    meshes = []
    for p in lamp_positions:
        meshes.append(
            pv.Sphere(
                radius=LAMP_RADIUS,
                center=tuple(p),
                theta_resolution=32,
                phi_resolution=16,
            ).extract_surface().triangulate()
        )
    return merge_meshes(meshes)


def build_occluder_sphere_envelope_mesh(centers: np.ndarray, radii: np.ndarray) -> pv.PolyData:
    meshes = []
    for i, (c, r) in enumerate(zip(centers, radii)):
        if r <= 0:
            continue
        sph = pv.Sphere(
            radius=float(r),
            center=tuple(c),
            theta_resolution=SPHERE_EXPORT_RES_THETA,
            phi_resolution=SPHERE_EXPORT_RES_PHI,
        ).extract_surface().triangulate()
        meshes.append(sph)

        if (i + 1) % 200 == 0:
            print(f"  built {i + 1} sphere meshes...")

    return merge_meshes(meshes)


def build_floor_brightness_point_cloud(solution: dict[str, np.ndarray]) -> pv.PolyData:
    centers = np.asarray(solution["centers"], dtype=float)
    tags = np.asarray(solution["tags"], dtype=object)
    B = np.asarray(solution["B_optimized"], dtype=float)

    floor = tags == "floor"
    pts = centers[floor].copy()
    vals = B[floor].copy()

    cloud = pv.PolyData(pts)
    cloud.point_data["B_optimized"] = vals.astype(np.float32)

    # Also store normalised brightness as a scalar.
    vmin = float(np.percentile(vals, 1.0))
    vmax = float(np.percentile(vals, 99.5))
    q = (vals - vmin) / (vmax - vmin + 1.0e-14)
    q = np.clip(q, 0.0, 1.0)
    cloud.point_data["B_normalized"] = q.astype(np.float32)

    return cloud


# ============================================================
# Main
# ============================================================

def main() -> None:
    print("Input result directory:", RESULT_DIR.resolve())
    print("Output directory:", OUT_DIR.resolve())

    solution = load_solution(SOLUTION_NPZ)

    initial_lamps, optimized_lamps = read_lamps_csv(LAMPS_CSV)
    sphere_centers, sphere_radii, sphere_names = read_occluder_spheres_csv(SPHERES_CSV)

    print(f"Loaded optimized lamps: {len(optimized_lamps)}")
    print(f"Loaded computational occluder spheres: {len(sphere_centers)}")

    print("Building real factory shell mesh...")
    shell_mesh = build_factory_shell_mesh()

    print("Building real obstacle mesh...")
    obstacles_mesh = build_real_obstacles_mesh()

    print("Building optimized lamp mesh...")
    lamps_mesh = build_lamp_mesh(optimized_lamps)

    print("Building combined real-geometry scene...")
    real_geometry_mesh = merge_meshes([shell_mesh, obstacles_mesh])
    scene_mesh = merge_meshes([shell_mesh, obstacles_mesh, lamps_mesh])

    print("Saving real geometry files...")
    save_mesh_all(real_geometry_mesh, "factory_real_geometry")

    print("Saving optimized lamp files...")
    save_mesh_stl_ply(lamps_mesh, "optimized_lamps")

    print("Saving combined scene files...")
    save_mesh_stl_ply(scene_mesh, "factory_scene_real_geometry_with_lamps")

    print("Saving floor brightness point cloud...")
    floor_cloud = build_floor_brightness_point_cloud(solution)
    floor_cloud.save(OUT_DIR / "floor_brightness_points.ply")
    print("Saved", OUT_DIR / "floor_brightness_points.ply")

    if EXPORT_SPHERE_ENVELOPE:
        print("Building computational sphere envelope mesh...")
        envelope_mesh = build_occluder_sphere_envelope_mesh(sphere_centers, sphere_radii)
        print("Saving computational sphere envelope files...")
        save_mesh_stl_ply(envelope_mesh, "occluder_sphere_envelope")

    print("Done.")
    print()
    print("Recommended files to open:")
    print("  real visible geometry:")
    print("   ", OUT_DIR / "factory_scene_real_geometry_with_lamps.stl")
    print("  computational sphere envelope:")
    print("   ", OUT_DIR / "occluder_sphere_envelope.stl")
    print("  floor brightness as point cloud with scalar B:")
    print("   ", OUT_DIR / "floor_brightness_points.ply")


if __name__ == "__main__":
    main()
