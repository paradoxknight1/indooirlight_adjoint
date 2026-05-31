import numpy as np
import pyvista as pv

pv.global_theme.background = "white"
pv.global_theme.window_size = [1800, 1200]

plotter = pv.Plotter(off_screen=True, window_size=(1800, 1200))
plotter.set_background("white")

# -----------------------------
# Geometry parameters
# -----------------------------
L, W, H = 8.0, 5.0, 4.0
wall_color = (0.90, 0.88, 0.82)
edge_color = (0.55, 0.58, 0.60)

def add_box(center, size, color=wall_color, opacity=1.0):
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

# -----------------------------
# Room: open-front box
# -----------------------------
add_box((0, 0, 0), (L, W, 0.06))
add_box((0, W / 2, H / 2), (L, 0.06, H))
add_box((-L / 2, 0, H / 2), (0.06, W, H))
add_box((L / 2, 0, H / 2), (0.06, W, H))

# gray outline, similar to reference image
room_outline = pv.Cube(center=(0, 0, H / 2), x_length=L, y_length=W, z_length=H)
plotter.add_mesh(
    room_outline.extract_all_edges(),
    color=edge_color,
    line_width=3.0,
)

# -----------------------------
# Floor radiosity heatmap
# -----------------------------
# nx, ny = 280, 200
# x = np.linspace(-2.5, 2.5, nx)
# y = np.linspace(-1.45, 1.45, ny)
# xx, yy = np.meshgrid(x, y)

# radiosity = np.exp(-((xx / 1.55) ** 2 + (yy / 0.82) ** 2))
# radiosity = radiosity / radiosity.max()

# zz = np.zeros_like(xx) + 0.075
# grid = pv.StructuredGrid(xx, yy, zz)
# grid["radiosity"] = radiosity.ravel(order="F")

# plotter.add_mesh(
#     grid,
#     scalars="radiosity",
#     cmap="turbo",
#     opacity=0.72,
#     smooth_shading=True,
#     show_scalar_bar=False,
# )

# -----------------------------
# Transparent spherical obstacle
# -----------------------------
sphere = pv.Sphere(
    radius=0.78,
    center=(0.0, 0.0, 1.75),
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

# -----------------------------
# Ceiling area lights
# -----------------------------
lamp_positions = [
    (-1.55,  1.00, 3.50),
    ( 1.55,  1.00, 3.50),
    (-0.80, -0.50, 3.50),
    ( 1.65, -0.50, 3.50),
]

for p in lamp_positions:

    # ---------------------------------
    # visible glowing bulb
    # ---------------------------------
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
        diffuse=0.65,
        specular=0.55,
        specular_power=35,
    )

    # ---------------------------------
    # soft glow halo
    # ---------------------------------
    halo = pv.Sphere(
        radius=0.32,
        center=p,
        theta_resolution=48,
        phi_resolution=24,
    )

    plotter.add_mesh(
        halo,
        color=(1.0, 0.72, 0.25),
        opacity=0.16,
        smooth_shading=True,
        ambient=1.0,
        diffuse=0.25,
        specular=0.0,
    )

    # ---------------------------------
    # actual light source
    # ---------------------------------
    light = pv.Light(
        position=p,
        focal_point=(0.0, 0.0, 1.2),
        color=(1.0, 0.80, 0.45),
        intensity=0.42,
        positional=True,
        cone_angle=120,
    )

    plotter.add_light(light)
# -----------------------------
# Camera: close to reference image
# -----------------------------
plotter.camera_position = [
    (-5, -10.6, 5.7),     # left-front-upper view
    (0.0, 0.0, 1.75),     # focal point
    (0.0, 0.0, 1.0),      # up vector
]

plotter.camera.SetViewAngle(22)
plotter.camera.zoom(0.5)

# 注意：不要 add_axes，不要 annotation
# plotter.enable_parallel_projection() 这里不启用，否则不够接近参考图的透视感

# -----------------------------
# Save image
# -----------------------------
output_name = "room_reference_like_render.png"
plotter.screenshot(output_name)
plotter.close()

print(f"Saved to: {output_name}")