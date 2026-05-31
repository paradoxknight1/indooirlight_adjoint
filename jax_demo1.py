"""
JAX-based factory hall lighting simulation with dense floor sensors for smoother illuminance visualization.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib import cm

Array = jnp.ndarray

@dataclass
class Rect:
    center: Array
    u: Array
    v: Array

    @property
    def normal(self):
        n = jnp.cross(self.u, self.v)
        return n / (jnp.linalg.norm(n) + 1e-12)

@dataclass
class RectPack:
    centers: Array
    us: Array
    vs: Array
    normals: Array

def make_factory_room_with_pillars(width=20.0, depth=12.0, height=6.0) -> Tuple[RectPack, RectPack]:
    W, D, H = width, depth, height
    rects = []
    def rect_xy(z): return Rect(jnp.array([W/2, D/2, z]), jnp.array([W/2,0,0]), jnp.array([0,D/2,0]))
    def rect_xz(y): return Rect(jnp.array([W/2, y, H/2]), jnp.array([W/2,0,0]), jnp.array([0,0,H/2]))
    def rect_yz(x): return Rect(jnp.array([x, D/2, H/2]), jnp.array([0,D/2,0]), jnp.array([0,0,H/2]))
    rects += [rect_xy(0.0), rect_xy(H), rect_xz(0.0), rect_xz(D), rect_yz(0.0), rect_yz(W)]

    pillars = []
    n_col, n_row = 3, 2
    pillar_radius = 0.3
    for i in range(1, n_col+1):
        for j in range(1, n_row+1):
            x = i * W / (n_col + 1)
            y = j * D / (n_row + 1)
            for k in range(4):
                angle = k * np.pi/2
                dx, dy = np.cos(angle)*pillar_radius, np.sin(angle)*pillar_radius
                nx, ny = np.cos(angle+np.pi/2)*pillar_radius, np.sin(angle+np.pi/2)*pillar_radius
                c = jnp.array([x+dx, y+dy, H/2])
                u = jnp.array([nx, ny, 0])
                v = jnp.array([0, 0, H/2])
                pillars.append(Rect(c, u, v))

    def pack(rects: List[Rect]):
        C = jnp.stack([r.center for r in rects])
        U = jnp.stack([r.u for r in rects])
        V = jnp.stack([r.v for r in rects])
        N = jnp.cross(U, V)
        N = N / (jnp.linalg.norm(N, axis=-1, keepdims=True) + 1e-12)
        return RectPack(C, U, V, N)

    return pack(rects), pack(pillars)

@jax.jit
def segment_blocked(o: Array, p: Array, centers: Array, us: Array, vs: Array, normals: Array) -> Array:
    d = p - o
    dist = jnp.linalg.norm(d) + 1e-12
    d = d / dist
    denom = jnp.einsum('ij,j->i', normals, d)
    t = jnp.einsum('ij,ij->i', normals, (centers - o)) / (denom + 1e-12)
    t = jnp.where(jnp.abs(denom) < 1e-10, jnp.inf, t)
    valid = (t > 1e-5) & (t < dist - 1e-5)
    P = o[None,:] + t[:,None]*d[None,:]
    rel = P - centers
    U2 = jnp.sum(us*us, axis=-1) + 1e-12
    V2 = jnp.sum(vs*vs, axis=-1) + 1e-12
    du = jnp.einsum('ij,ij->i', rel, us)/U2
    dv = jnp.einsum('ij,ij->i', rel, vs)/V2
    inside = (jnp.abs(du)<=1.0)&(jnp.abs(dv)<=1.0)
    blocked = valid & inside
    return jnp.any(blocked)

@jax.jit
def direct_illuminance_pointlights(sensors: Array, sensor_normal: Array,
                                   lights_pos: Array, lights_axis: Array,
                                   lights_I0: Array, lights_ncos: Array,
                                   centers: Array, us: Array, vs: Array, normals: Array) -> Array:
    def per_sensor(p):
        v = p[None,:]-lights_pos
        r = jnp.linalg.norm(v,axis=-1)+1e-9
        d = v/r[:,None]
        mu_emit = jnp.clip(jnp.sum(lights_axis*d,axis=-1),0.0,1.0)
        I = lights_I0*(mu_emit**lights_ncos)
        cos_i = jnp.clip(-jnp.sum(d*sensor_normal[None,:],axis=-1),0.0,1.0)
        vis = jax.vmap(lambda lp: ~segment_blocked(lp,p,centers,us,vs,normals))(lights_pos)
        vis = vis.astype(jnp.float32)
        E = I*cos_i/(r**2)*vis
        return jnp.sum(E)
    return jax.vmap(per_sensor)(sensors)

def sensor_grid_on_plane(xmin,xmax,ymin,ymax,z,nx,ny):
    xs=jnp.linspace(xmin,xmax,nx); ys=jnp.linspace(ymin,ymax,ny)
    X,Y=jnp.meshgrid(xs,ys,indexing='ij')
    Z=jnp.full_like(X,z)
    pts=jnp.stack([X,Y,Z],axis=-1).reshape((-1,3))
    normal=jnp.array([0,0,1.0])
    return pts,normal,X,Y

def set_axes_equal(ax):
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    spans = abs(limits[:,1]-limits[:,0])
    centers = np.mean(limits, axis=1)
    radius = 0.5 * max(spans)
    ax.set_xlim3d([centers[0]-radius, centers[0]+radius])
    ax.set_ylim3d([centers[1]-radius, centers[1]+radius])
    ax.set_zlim3d([centers[2]-radius, centers[2]+radius])

def visualize_factory_demo(E_map: np.ndarray, X: np.ndarray, Y: np.ndarray,
                           room: RectPack, pillars: RectPack, lights_pos: np.ndarray):
    ny, nx = X.shape
    E_grid = E_map.reshape(ny, nx)
    E_norm = (E_grid - E_grid.min()) / (E_grid.max() - E_grid.min() + 1e-12)

    fig = plt.figure(figsize=(10,6))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_surface(X, Y, np.full_like(X, 0.8), facecolors=cm.inferno(E_norm), linewidth=0, antialiased=True, alpha=0.9)

    def draw_rectpack(pack, color, alpha):
        for c,u,v in zip(np.array(pack.centers), np.array(pack.us), np.array(pack.vs)):
            corners=np.array([c-u-v,c+u-v,c+u+v,c-u+v,c-u-v])
            ax.plot(corners[:,0], corners[:,1], corners[:,2], color=color, alpha=alpha)

    draw_rectpack(room,'lightgray',0.3)
    draw_rectpack(pillars,'dimgray',1.0)

    ax.scatter(lights_pos[:,0], lights_pos[:,1], lights_pos[:,2], color='yellow', s=100, edgecolor='black')

    ax.view_init(elev=25, azim=35)
    set_axes_equal(ax)
    ax.set_box_aspect([1,1,0.5])
    ax.set_axis_off()
    ax.set_title('Demo 3D View - Factory Lighting (Dense Sensors)')
    plt.tight_layout()
    plt.savefig('factory_demo_3D_dense.png', dpi=300)
    plt.show()

def demo():
    room, pillars = make_factory_room_with_pillars()
    all_centers = jnp.concatenate([room.centers, pillars.centers])
    all_us = jnp.concatenate([room.us, pillars.us])
    all_vs = jnp.concatenate([room.vs, pillars.vs])
    all_normals = jnp.concatenate([room.normals, pillars.normals])

    lights_pos = []
    heights = [5.5, 5.0, 4.5]
    for h in heights:
        for i in range(4):
            for j in range(3):
                x = (i+0.5)*20/4
                y = (j+0.5)*12/3
                lights_pos.append([x,y,h])
    lights_pos = jnp.array(lights_pos, dtype=jnp.float32)
    lights_axis = jnp.tile(jnp.array([0,0,-1],dtype=jnp.float32),(lights_pos.shape[0],1))
    lights_I0 = jnp.full((lights_pos.shape[0],),1000.0)
    lights_ncos = jnp.full((lights_pos.shape[0],),4.0)

    # Increase ground sensor density for smoother map
    sensors, normal, X, Y = sensor_grid_on_plane(0.1,19.9,0.1,11.9,1.0,400,300)
    E = direct_illuminance_pointlights(sensors, normal, lights_pos, lights_axis, lights_I0, lights_ncos,
                                       all_centers, all_us, all_vs, all_normals)
    E_np = np.array(E)
    visualize_factory_demo(E_np, np.array(X), np.array(Y), room, pillars, np.array(lights_pos))
    return E_np

if __name__=='__main__':
    E_map = demo()
    print(f'Demo map {E_map.shape}, min={E_map.min():.2f}, max={E_map.max():.2f}, mean={E_map.mean():.2f}')
