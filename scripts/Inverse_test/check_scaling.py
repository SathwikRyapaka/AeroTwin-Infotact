"""Checks the nondimensional residuals used in inverse_pinn_v03.py against the SI equations.
Pure sympy/numpy, no PyTorch. If this passes, the scaling algebra (C_PDE, HREF, DT, L, TAU) is consistent."""
import sympy as sp, numpy as np
L, TAU, DT = 0.01, 10.0, 1000.0
RHO, CP0, CP1, HREF = 8190.0, 435.0, 0.20, 1000.0
C_PDE = TAU / (RHO * CP0 * L**2)
K0, K1 = 11.4, 0.016
xs, ys, zs, ts = sp.symbols("xs ys zs ts")            # starred variables
x, y, z, t = L*xs, L*ys, L*zs, TAU*ts
Tsi = 300 + 400*sp.exp(-t/7)*sp.sin(40*x)*sp.cos(90*y) + 150*sp.sin(30*z)*t/10 + 200*sp.exp(-t/3)  # arbitrary smooth field
Ts = (Tsi - 300) / DT                                  # T*(x*,y*,z*,t*)
# nondimensional residual, exactly as in the code
Tx, Ty, Tz, Tt = [sp.diff(Ts, v) for v in (xs, ys, zs, ts)]
lap = sp.diff(Ts, xs, 2) + sp.diff(Ts, ys, 2) + sp.diff(Ts, zs, 2)
k = K0 + K1*DT*Ts; cp = CP0 + CP1*DT*Ts
r_star = (cp/CP0)*Tt - C_PDE*(k*lap + K1*DT*(Tx**2 + Ty**2 + Tz**2))
# SI residual with real derivatives in metres and seconds
X, Y, Z, TT = sp.symbols("X Y Z TT")
Tsi_SI = Tsi.subs({xs: X/L, ys: Y/L, zs: Z/L, ts: TT/TAU}, simultaneous=True)
ksi = K0 + K1*(Tsi_SI-300); cpsi = CP0 + CP1*(Tsi_SI-300)
r_si = RHO*cpsi*sp.diff(Tsi_SI, TT) - (ksi*(sp.diff(Tsi_SI, X, 2)+sp.diff(Tsi_SI, Y, 2)+sp.diff(Tsi_SI, Z, 2))
        + K1*(sp.diff(Tsi_SI, X)**2 + sp.diff(Tsi_SI, Y)**2 + sp.diff(Tsi_SI, Z)**2))
# boundary residual
n = np.array([0.6, 0.0, 0.8]); h, Tg = 1800.0, 1250.0
tg_star = (Tg-300)/DT
dTdn_star = n[0]*Tx + n[1]*Ty + n[2]*Tz
rb_star = k/(HREF*L)*dTdn_star + (h/HREF)*(Ts - tg_star)
dTdn_si = n[0]*sp.diff(Tsi_SI, X) + n[1]*sp.diff(Tsi_SI, Y) + n[2]*sp.diff(Tsi_SI, Z)
rb_si = ksi*dTdn_si + h*(Tsi_SI - Tg)
rng = np.random.default_rng(1); worst = 0.0; worst_b = 0.0
for _ in range(8):
    p = dict(xs=rng.uniform(0, 5), ys=rng.uniform(0, 0.5), zs=rng.uniform(0, 10), ts=rng.uniform(0, 1))
    a = float(r_star.subs(p)); b = float(r_si.subs(dict(X=p["xs"]*L, Y=p["ys"]*L, Z=p["zs"]*L, TT=p["ts"]*TAU)))
    ratio = b / (a * RHO*CP0*DT/TAU); worst = max(worst, abs(ratio-1))
    a2 = float(rb_star.subs(p)); b2 = float(rb_si.subs(dict(X=p["xs"]*L, Y=p["ys"]*L, Z=p["zs"]*L, TT=p["ts"]*TAU)))
    worst_b = max(worst_b, abs(b2/(a2*HREF*DT)-1))
print("PDE:  SI residual / (nondim residual * rho*cp0*dT/tau) - 1, worst =", worst)
print("BC :  SI residual / (nondim residual * HREF*dT) - 1,         worst =", worst_b)
assert worst < 1e-9 and worst_b < 1e-9; print("scaling check passed")
