import numpy as np
import pyvista as pv

# ============================================================
# Global rendering style
# ============================================================
pv.global_theme.background = "white"
pv.global_theme.window_size = [1800, 1200]

plotter = pv.Plotter(off_screen=True, window_size=(1800, 1200))
plotter.set_background("white")

# Anti-aliasing
plotter.enable_anti_aliasing("ssaa")

# ============================================================
# Geometry parameters
# ============================================================
R = 3.6          # cylindrical room radius
H = 2.9          # wall height
floor_thick = 0.08

wall_color = (0.72, 0.60, 0.43)     # warm translucent glass / amber wall
floor_color = (0.82, 0.76, 0.65)    # warm stone-like floor
edge_color = (0.33, 0.34, 0.34)     # dark gray rim
sphere_color = (0.72, 0.58, 0.36)   # amber transparent spheres

# ============================================================
# Helper: cylindrical shell surface
# ============================================================
def make_cylinder_wall(radius=3.6, height=3.0, n=256, gap_angle_deg=58):
    """
    Create a cylindrical wall with a front opening.
    The opening is centered toward negative y direction,
    so the camera can see into the room.
    """
    gap = np.deg2rad(gap_angle_deg)

    # Full cylinder angle, remove a front gap near -y direction.
    # -y direction corresponds to theta = -pi/2.
    theta1 = -np.pi / 2 + gap / 2
    theta2 = 3 * np.pi / 2 - gap / 2

    theta = np.linspace(theta1, theta2, n)
    z = np.linspace(0.0, height, 2)

    points = []
    for zz in z:
        for tt in theta:
            points.append([radius * np.cos(tt), radius * np.sin(tt), zz])

    points = np.asarray(points)

    faces = []
    for i in range(n - 1):
        p0 = i
        p1 = i + 1
        p2 = n + i + 1
        p3 = n + i
        faces.append([4, p0, p1, p2, p3])

    faces = np.asarray(faces).ravel()
    wall = pv.PolyData(points, faces)
    return wall, theta


def make_circular_ring(radius=3.6, z=0.0, n=256, tube_radius=0.025, gap_angle_deg=58):
    gap = np.deg2rad(gap_angle_deg)
    theta1 = -np.pi / 2 + gap / 2
    theta2 = 3 * np.pi / 2 - gap / 2
    theta = np.linspace(theta1, theta2, n)

    pts = np.column_stack([
        radius * np.cos(theta),
        radius * np.sin(theta),
        np.full_like(theta, z),
    ])

    line = pv.lines_from_points(pts, close=False)
    tube = line.tube(radius=tube_radius, n_sides=16)
    return tube


def make_vertical_edge(theta, radius=3.6, height=3.0, tube_radius=0.02):
    pts = np.array([
        [radius * np.cos(theta), radius * np.sin(theta), 0.0],
        [radius * np.cos(theta), radius * np.sin(theta), height],
    ])
    line = pv.lines_from_points(pts)
    return line.tube(radius=tube_radius, n_sides=16)


# ============================================================
# Floor: circular disk
# ============================================================
floor = pv.Cylinder(
    center=(0.0, 0.0, -floor_thick / 2),
    direction=(0.0, 0.0, 1.0),
    radius=R,
    height=floor_thick,
    resolution=256,
)

plotter.add_mesh(
    floor,
    color=floor_color,
    opacity=1.0,
    smooth_shading=True,
    ambient=0.45,
    diffuse=0.75,
    specular=0.08,
    specular_power=20,
)

# Slightly darker bottom rim
bottom_ring = pv.Cylinder(
    center=(0.0, 0.0, 0.02),
    direction=(0.0, 0.0, 1.0),
    radius=R,
    height=0.05,
    resolution=256,
).extract_surface().extract_feature_edges()

plotter.add_mesh(
    bottom_ring,
    color=edge_color,
    line_width=3.0,
    opacity=0.85,
)

# ============================================================
# Transparent cylindrical wall
# ============================================================
wall, wall_theta = make_cylinder_wall(
    radius=R,
    height=H,
    n=256,
    gap_angle_deg=58,
)

plotter.add_mesh(
    wall,
    color=wall_color,
    opacity=0.34,
    smooth_shading=True,
    ambient=0.36,
    diffuse=0.50,
    specular=0.35,
    specular_power=35,
    culling=False,
)

# Wall top and bottom rims
top_rim = make_circular_ring(R, H, n=256, tube_radius=0.022, gap_angle_deg=58)
bottom_rim = make_circular_ring(R, 0.0, n=256, tube_radius=0.018, gap_angle_deg=58)

plotter.add_mesh(top_rim, color=edge_color, opacity=0.92, smooth_shading=True)
plotter.add_mesh(bottom_rim, color=edge_color, opacity=0.75, smooth_shading=True)

# Vertical side edges at the front opening
gap = np.deg2rad(58)
theta_left = -np.pi / 2 + gap / 2
theta_right = 3 * np.pi / 2 - gap / 2

for tt in [theta_left, theta_right]:
    edge = make_vertical_edge(tt, R, H, tube_radius=0.018)
    plotter.add_mesh(edge, color=edge_color, opacity=0.82, smooth_shading=True)

# Add a few faint vertical seam lines on the back wall
for deg in [-150, -90, -30, 30, 90, 150]:
    tt = np.deg2rad(deg)
    # only draw if not in the front opening
    if not (-120 < deg < -60):
        seam = make_vertical_edge(tt, R * 0.995, H, tube_radius=0.007)
        plotter.add_mesh(seam, color=edge_color, opacity=0.28, smooth_shading=True)

# ============================================================
# Four transparent spherical obstacles
# ============================================================
sphere_radius = 0.72

sphere_centers = [
    (-0.72,  0.10, 1.35),
    ( 0.72,  0.10, 1.35),
    (-0.72,  0.10, 0.55),
    ( 0.72,  0.10, 0.55),
]

for c in sphere_centers:
    sph = pv.Sphere(
        radius=sphere_radius,
        center=c,
        theta_resolution=128,
        phi_resolution=96,
    )

    plotter.add_mesh(
        sph,
        color=sphere_color,
        opacity=0.43,
        smooth_shading=True,
        ambient=0.25,
        diffuse=0.36,
        specular=0.88,
        specular_power=75,
    )

# ============================================================
# Small floor target mark, similar to reference image
# ============================================================
target_outer = pv.Circle(
    radius=0.32,
    resolution=128,
)
target_outer.points[:, 2] = 0.012
target_outer.translate((0.0, -1.05, 0.0), inplace=True)

plotter.add_mesh(
    target_outer,
    color=(0.18, 0.18, 0.18),
    line_width=1.5,
    opacity=0.70,
)

target_dot = pv.Cylinder(
    center=(0.0, -1.05, 0.018),
    direction=(0.0, 0.0, 1.0),
    radius=0.055,
    height=0.008,
    resolution=64,
)

plotter.add_mesh(
    target_dot,
    color=(0.12, 0.12, 0.12),
    opacity=0.75,
    smooth_shading=True,
)

# ============================================================
# Warm point lights around the upper wall
# ============================================================
lamp_angles_deg = [-150, -105, -55, 55, 105, 150]
lamp_radius = R * 0.80
lamp_z = H - 0.42

for deg in lamp_angles_deg:
    tt = np.deg2rad(deg)
    p = (
        lamp_radius * np.cos(tt),
        lamp_radius * np.sin(tt),
        lamp_z,
    )

    # visible glowing bulb
    bulb = pv.Sphere(
        radius=0.13,
        center=p,
        theta_resolution=64,
        phi_resolution=32,
    )

    plotter.add_mesh(
        bulb,
        color=(1.0, 0.82, 0.42),
        opacity=1.0,
        smooth_shading=True,
        ambient=1.0,
        diffuse=0.62,
        specular=0.45,
        specular_power=45,
    )

    # soft halo
    halo = pv.Sphere(
        radius=0.36,
        center=p,
        theta_resolution=48,
        phi_resolution=24,
    )

    plotter.add_mesh(
        halo,
        color=(1.0, 0.70, 0.24),
        opacity=0.12,
        smooth_shading=True,
        ambient=1.0,
        diffuse=0.20,
        specular=0.0,
    )

    # small gray cap, simplified lamp holder
    cap = pv.Cylinder(
        center=(p[0], p[1], p[2] + 0.16),
        direction=(0.0, 0.0, 1.0),
        radius=0.105,
        height=0.16,
        resolution=48,
    )

    plotter.add_mesh(
        cap,
        color=(0.38, 0.36, 0.32),
        opacity=0.88,
        smooth_shading=True,
        ambient=0.35,
        diffuse=0.55,
        specular=0.25,
        specular_power=30,
    )

    # actual point light
    light = pv.Light(
        position=p,
        focal_point=(0.0, 0.0, 0.9),
        color=(1.0, 0.78, 0.42),
        intensity=0.55,
        positional=True,
        cone_angle=130,
    )

    plotter.add_light(light)

# ============================================================
# Extra fill and key lights for soft scientific rendering
# ============================================================
plotter.add_light(
    pv.Light(
        position=(-4.5, -6.0, 5.0),
        focal_point=(0.0, 0.0, 1.0),
        color=(1.0, 0.95, 0.88),
        intensity=0.18,
        positional=True,
    )
)

plotter.add_light(
    pv.Light(
        position=(4.0, 5.0, 5.5),
        focal_point=(0.0, 0.0, 1.0),
        color=(0.85, 0.92, 1.0),
        intensity=0.08,
        positional=True,
    )
)

# ============================================================
# Camera: front-upper perspective, close to reference image
# ============================================================
plotter.camera_position = [
    (0.0, -7.6, 10),     # camera position
    (0.0,  0.0, 1.15),    # focal point
    (0.0,  0.0, 1.0),     # up vector
]

plotter.camera.SetViewAngle(27)
plotter.camera.zoom(0.5)

# Do not add axes or annotations.
# Parallel projection is disabled to keep perspective similar to reference.

# ============================================================
# Save image
# ============================================================
output_name = "cylindrical_room_reference_like.png"
plotter.screenshot(output_name)
plotter.close()

print(f"Saved to: {output_name}")