"""Parametric 3D twisted NACA airfoil turbine blade coordinate & mesh generator."""

import math
from typing import Dict, List, Tuple
import numpy as np


def _naca_airfoil_point(
    u: np.ndarray,
    max_thickness: float,
    max_camber: float,
    camber_pos: float,
    is_upper: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute NACA 4-digit upper/lower surface coordinates for u in [0, 1]."""
    x = np.clip(u, 0.0, 1.0)
    yt = (
        5.0
        * max_thickness
        * (
            0.2969 * np.sqrt(x)
            - 0.1260 * x
            - 0.3516 * x**2
            + 0.2843 * x**3
            - 0.1036 * x**4
        )
    )

    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    if max_camber > 0.0 and 0.0 < camber_pos < 1.0:
        front = x < camber_pos
        yc[front] = (max_camber / camber_pos**2) * (2 * camber_pos * x[front] - x[front] ** 2)
        dyc_dx[front] = (2 * max_camber / camber_pos**2) * (camber_pos - x[front])

        denom = (1.0 - camber_pos) ** 2
        yc[~front] = (max_camber / denom) * (
            1.0 - 2 * camber_pos + 2 * camber_pos * x[~front] - x[~front] ** 2
        )
        dyc_dx[~front] = (2 * max_camber / denom) * (camber_pos - x[~front])

    theta = np.arctan(dyc_dx)
    sign = 1.0 if is_upper else -1.0
    return x - sign * yt * np.sin(theta), yc + sign * yt * np.cos(theta)


def generate_blade_mesh(
    span_height: float = 4.2,
    root_chord: float = 1.4,
    tip_taper: float = 0.32,
    twist_degrees: float = 38.0,
    max_thickness: float = 0.14,
    max_camber: float = 0.06,
    camber_pos: float = 0.4,
    sweep: float = 0.18,
    span_segments: int = 24,
    chord_segments: int = 32,
) -> Dict[str, List]:
    """Generate 3D surface vertices and triangle face indices for a twisted turbine blade."""
    twist_rad = math.radians(twist_degrees)
    half_chord = max(4, chord_segments // 2)
    loop_points = half_chord * 2

    s_upper = np.linspace(0.0, 1.0, half_chord + 1)
    u_upper = 0.5 * (1.0 - np.cos(s_upper * math.pi))
    x_up, z_up = _naca_airfoil_point(u_upper, max_thickness, max_camber, camber_pos, True)

    s_lower = np.linspace(0.0, 1.0, half_chord + 1)[1:]
    u_lower = 0.5 * (1.0 + np.cos(s_lower * math.pi))
    x_lo, z_lo = _naca_airfoil_point(u_lower, max_thickness, max_camber, camber_pos, False)

    profile_x = np.concatenate([x_up, x_lo]) - 0.35
    profile_z = np.concatenate([z_up, z_lo])

    vertices: List[List[float]] = []
    indices: List[List[int]] = []

    for i in range(span_segments + 1):
        v = i / span_segments
        y = (v - 0.5) * span_height
        chord = root_chord * (1.0 - tip_taper * v)
        twist = v * twist_rad
        x_sweep = v * sweep
        cos_t, sin_t = math.cos(twist), math.sin(twist)

        lx = profile_x * chord
        lz = profile_z * chord
        wx = lx * cos_t - lz * sin_t + x_sweep
        wz = lx * sin_t + lz * cos_t

        for px, pz in zip(wx, wz):
            vertices.append([round(float(px), 6), round(float(y), 6), round(float(pz), 6)])

    row_stride = loop_points + 1
    for i in range(span_segments):
        for j in range(loop_points):
            a = i * row_stride + j
            b = a + 1
            c = (i + 1) * row_stride + j
            d = c + 1
            indices.append([a, c, b])
            indices.append([b, c, d])

    return {"vertices": vertices, "indices": indices}


def sample_blade_coordinates(
    n_surface: int = 500,
    n_interior: int = 500,
    span_height: float = 4.2,
    root_chord: float = 1.4,
    tip_taper: float = 0.32,
    twist_degrees: float = 38.0,
    max_thickness: float = 0.14,
    max_camber: float = 0.06,
    camber_pos: float = 0.4,
    sweep: float = 0.18,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Sample surface and interior (x, y, z) grid points inside the 3D turbine blade."""
    rng = np.random.default_rng(seed)
    twist_rad = math.radians(twist_degrees)

    def _transform(v_arr: np.ndarray, u_arr: np.ndarray, radial_scale: np.ndarray, upper: np.ndarray) -> np.ndarray:
        pts = np.zeros((len(v_arr), 3), dtype=np.float64)
        for idx in range(len(v_arr)):
            v = v_arr[idx]
            u = u_arr[idx]
            is_up = bool(upper[idx])
            px, pz = _naca_airfoil_point(np.array([u]), max_thickness, max_camber, camber_pos, is_up)
            # Scale thickness/camber toward mean camber line for interior points
            _, z_mid = _naca_airfoil_point(np.array([u]), 0.0, max_camber, camber_pos, True)
            lx = (px[0] - 0.35) * root_chord * (1.0 - tip_taper * v)
            lz = (z_mid[0] + radial_scale[idx] * (pz[0] - z_mid[0])) * root_chord * (1.0 - tip_taper * v)
            twist = v * twist_rad
            cos_t, sin_t = math.cos(twist), math.sin(twist)
            pts[idx, 0] = lx * cos_t - lz * sin_t + v * sweep
            pts[idx, 1] = (v - 0.5) * span_height
            pts[idx, 2] = lx * sin_t + lz * cos_t
        return pts

    surf_v = rng.uniform(0.0, 1.0, n_surface)
    surf_u = rng.uniform(0.0, 1.0, n_surface)
    surf_up = rng.random(n_surface) >= 0.5
    surface_points = _transform(surf_v, surf_u, np.ones(n_surface), surf_up)

    int_v = rng.uniform(0.0, 1.0, n_interior)
    int_u = rng.uniform(0.02, 0.98, n_interior)
    int_r = rng.uniform(0.0, 0.95, n_interior)
    int_up = rng.random(n_interior) >= 0.5
    interior_points = _transform(int_v, int_u, int_r, int_up)

    return {"surface": surface_points, "interior": interior_points}


if __name__ == "__main__":
    mesh = generate_blade_mesh()
    samples = sample_blade_coordinates(n_surface=250, n_interior=250)
    print(f"Mesh vertices: {len(mesh['vertices'])}, faces: {len(mesh['indices'])}")
    print(f"Surface samples: {samples['surface'].shape}, Interior samples: {samples['interior'].shape}")
