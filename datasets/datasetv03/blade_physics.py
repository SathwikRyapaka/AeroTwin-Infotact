"""
AeroTwin v0.2 - shared physics & geometry definitions.

EVERYONE (data, model, frontend) should import these functions instead of
re-typing formulas, so all teams use exactly the same physics.

PDE (inside the blade):   rho*cp * dT/dt = k * (T_xx + T_yy + T_zz)
Boundary (every surface): -k * dT/dn = h(x) * (T - T_gas(x,z,t))     [Robin / convective BC]
                           n = OUTWARD unit normal.  Equivalent form used in loss:
                           k * (dT/dn) + h * (T - T_gas) = 0
Initial:                  T(x,y,z,0) = 300 K
"""
import numpy as np
from matplotlib.path import Path

# ------------------------------ material (Inconel 718-like) ------------------------------
K = 11.4          # W/(m K)   thermal conductivity  (hidden target in inverse problem)
RHO = 8190.0      # kg/m^3
CP = 435.0        # J/(kg K)
ALPHA = K / (RHO * CP)   # m^2/s

# ------------------------------ geometry --------------------------------------------------
CHORD = 0.05      # m  (x direction)
SPAN = 0.10       # m  (z direction, root z=0 -> tip z=SPAN)
NACA_M, NACA_P, NACA_T = 0.04, 0.4, 0.20   # NACA 4420: 4% camber at 40% chord, 20% thick (turbine-like, thick)
TE_CUT = 0.97     # trailing edge is cut at 97% chord and closed (avoids needle-sharp elements)

# ------------------------------ environment ----------------------------------------------
T_INIT = 300.0    # K  blade starts at ambient
T_AMBIENT = 300.0
T_END = 10.0      # s
RAMP_TIME = 2.0   # s  gas heats up from 300 K to its peak over 2 s (engine acceleration)
H_BASE, H_LE = 1000.0, 1500.0     # W/(m^2 K)  convective coefficient: base + extra at leading edge
H_LE_DECAY = 0.10                 # leading-edge boost decays over ~10% of chord
H_ROOT = 500.0                    # root (z=0) is cooled by 300 K air with weaker coupling


def naca_half_thickness(xc):
    """NACA 4-digit half thickness (fraction of chord), closed-TE coefficient."""
    t = NACA_T
    return 5 * t * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2
                    + 0.2843 * xc**3 - 0.1036 * xc**4)


def naca_camber(xc):
    m, p = NACA_M, NACA_P
    yc = np.where(xc < p, m / p**2 * (2 * p * xc - xc**2),
                  m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * xc - xc**2))
    dyc = np.where(xc < p, 2 * m / p**2 * (p - xc), 2 * m / (1 - p) ** 2 * (p - xc))
    return yc, dyc


def airfoil_outline(n=120):
    """Closed airfoil polygon (metres), counter-clockwise: lower TE -> LE -> upper TE.
    Returns (upper, lower) arrays of shape (n,2), both ordered from LE to the cut TE."""
    beta = np.linspace(0, np.pi, n)
    xc = 0.5 * (1 - np.cos(beta)) * TE_CUT          # cosine spacing, dense at LE
    yt = naca_half_thickness(xc)
    yc, dyc = naca_camber(xc)
    th = np.arctan(dyc)
    xu, yu = xc - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = xc + yt * np.sin(th), yc - yt * np.cos(th)
    up = np.column_stack([xu, yu]) * CHORD
    lo = np.column_stack([xl, yl]) * CHORD
    return up, lo


_up, _lo = airfoil_outline(200)
_POLY = Path(np.vstack([_lo[::-1], _up[1:], _lo[-1:]]))   # closed polygon (TE closed by straight line)


def inside_blade(x, y, z=None):
    """Boolean mask: is the point (x,y[,z]) inside the solid blade?"""
    pts = np.column_stack([np.ravel(x), np.ravel(y)])
    m = _POLY.contains_points(pts)
    if z is not None:
        z = np.ravel(z)
        m &= (z >= 0) & (z <= SPAN)
    return m.reshape(np.shape(x))


def bbox():
    pts = _POLY.vertices
    return (pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max(), 0.0, SPAN)


# ------------------------------ boundary physics -----------------------------------------
def T_gas_peak(z):
    """Peak hot-gas temperature [K] vs span position: hottest near 60% span (radial profile)."""
    return 1100.0 + 300.0 * np.exp(-(((np.asarray(z) / SPAN) - 0.6) / 0.25) ** 2)


def ramp(t):
    """Smooth 0 -> 1 ramp over RAMP_TIME seconds, then stays 1."""
    t = np.asarray(t, dtype=float)
    return np.where(t >= RAMP_TIME, 1.0, 0.5 * (1 - np.cos(np.pi * np.clip(t, 0, RAMP_TIME) / RAMP_TIME)))


def T_gas(x, z, t, surface_id=0):
    """Gas temperature seen by the surface. surface_id: 0 lateral, 1 root, 2 tip."""
    hot = T_AMBIENT + (T_gas_peak(z) - T_AMBIENT) * ramp(t)
    return np.where(np.asarray(surface_id) == 1, T_AMBIENT, hot)


def h_coef(x, surface_id=0):
    """Convective coefficient [W/m^2K]: stronger at the leading edge (x small), weaker downstream."""
    xc = np.asarray(x) / CHORD
    h = H_BASE + H_LE * np.exp(-xc / H_LE_DECAY)
    return np.where(np.asarray(surface_id) == 1, H_ROOT, h)
