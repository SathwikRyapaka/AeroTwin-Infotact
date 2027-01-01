#!/usr/bin/env python
"""Starter inverse PINN for AeroTwin dataset v0.3  (learns K0 and, optionally, K1).

STATUS: written but NOT yet run end to end (PyTorch was not available where it was written).
The scaling algebra of the residuals was checked separately by check_scaling.py.
Run a few hundred steps first and look at every loss term before a long run.

Usage (from the folder that holds data/):
  python inverse_pinn_v03.py --data data --sensors 30 --noise 2 --stage B --steps 5000

Stages: A = learn K0 only (K1 fixed at 0.016), B = learn K0 and K1.
The true values (11.4, 0.016) are used ONLY to score the result, never in training.
Nondimensional variables: x*=x/0.01 m, t*=t/10 s, T*=(T-300)/1000.
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn

L, TAU, DT, T0 = 0.01, 10.0, 1000.0, 300.0
RHO, CP0, CP1 = 8190.0, 435.0, 0.20           # cp(T) assumed known
HREF = 1000.0                                  # reference heat transfer coefficient for scaling
K0_REF, K1_SCALE = 10.0, 0.01                  # parameter scales (not the true values)
K0_TRUE, K1_TRUE = 11.4, 0.016                 # scoring only
C_PDE = TAU / (RHO * CP0 * L ** 2)             # = 0.0281

def star(a):                                   # (N,4) x,y,z,t in SI -> starred
    return a / np.array([L, L, L, TAU])

def grad(f, s):
    return torch.autograd.grad(f, s, torch.ones_like(f), create_graph=True)[0]

class Net(nn.Module):
    def __init__(self, lo, hi, width, depth, hard_ic):
        super().__init__()
        layers, d = [], 4
        for _ in range(depth): layers += [nn.Linear(d, width), nn.Tanh()]; d = width
        layers.append(nn.Linear(d, 1)); self.f = nn.Sequential(*layers); self.hard_ic = hard_ic
        self.register_buffer("lo", lo); self.register_buffer("hi", hi)
    def forward(self, s):                      # s: starred (x*, y*, z*, t*)
        out = self.f(2 * (s - self.lo) / (self.hi - self.lo) - 1)
        return s[:, 3:4] * out if self.hard_ic else out   # hard_ic forces T*=0 at t*=0

class Params(nn.Module):
    def __init__(self, k0_init, k1_init, learn_k1):
        super().__init__()
        self.theta0 = nn.Parameter(torch.tensor(float(np.log(k0_init / K0_REF))))
        t1 = torch.tensor((k1_init if learn_k1 else K1_TRUE) / K1_SCALE, dtype=torch.float32)
        if learn_k1: self.theta1 = nn.Parameter(t1)
        else: self.register_buffer("theta1", t1)
    def K0(self): return K0_REF * torch.exp(self.theta0)
    def K1(self): return K1_SCALE * self.theta1

def pde_res(net, p, s):
    s = s.clone().requires_grad_(True); T = net(s)
    Tx, Ty, Tz, Tt = grad(T, s).split(1, dim=1)
    lap = grad(Tx, s)[:, 0:1] + grad(Ty, s)[:, 1:2] + grad(Tz, s)[:, 2:3]
    k = p.K0() + p.K1() * DT * T
    cp = CP0 + CP1 * DT * T
    return (cp / CP0) * Tt - C_PDE * (k * lap + p.K1() * DT * (Tx**2 + Ty**2 + Tz**2))

def bc_res(net, p, s, n, h, tg):               # tg = (T_gas-300)/1000
    s = s.clone().requires_grad_(True); T = net(s)
    g = grad(T, s); dTdn = g[:, 0:1]*n[:, 0:1] + g[:, 1:2]*n[:, 1:2] + g[:, 2:3]*n[:, 2:3]
    k = p.K0() + p.K1() * DT * T
    return k / (HREF * L) * dTdn + (h / HREF) * (T - tg)

def tt(a): return torch.tensor(np.asarray(a), dtype=torch.float32)
def pick(n, *arrs):
    i = torch.randint(0, len(arrs[0]), (min(n, len(arrs[0])),)); return [a[i] for a in arrs]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="inverse_run")
    ap.add_argument("--sensors", type=int, default=30); ap.add_argument("--noise", type=int, default=2)
    ap.add_argument("--stage", choices=["A", "B"], default="B")
    ap.add_argument("--k0_init", type=float, default=15.0); ap.add_argument("--k1_init", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=64); ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--steps", type=int, default=5000); ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lr_param", type=float, default=1e-2)
    ap.add_argument("--w_pde", type=float, default=1.0); ap.add_argument("--w_bc", type=float, default=10.0)
    ap.add_argument("--w_ic", type=float, default=10.0); ap.add_argument("--w_data", type=float, default=10.0)
    ap.add_argument("--hard_ic", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=100)
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); os.makedirs(a.out, exist_ok=True)
    d = a.data
    col = tt(star(pd.read_csv(f"{d}/collocation_points.csv")[["x", "y", "z", "t"]].values))
    su = pd.read_csv(f"{d}/surface_points.csv")
    s_s, s_n = tt(star(su[["x", "y", "z", "t"]].values)), tt(su[["nx", "ny", "nz"]].values)
    s_h, s_tg = tt(su[["h"]].values), tt((su[["T_gas"]].values - T0) / DT)
    ic = pd.read_csv(f"{d}/initial_condition_points.csv")
    i_s, i_T = tt(star(ic[["x", "y", "z", "t"]].values)), tt((ic[["T"]].values - T0) / DT)
    se = pd.read_csv(f"{d}/sensors_{a.sensors:02d}_noise{a.noise:02d}K.csv")
    d_s, d_T = tt(star(se[["x", "y", "z", "t"]].values)), tt((se[["T_measured"]].values - T0) / DT)
    allpts = torch.cat([col, s_s, i_s])
    net = Net(allpts.min(0).values, allpts.max(0).values, a.width, a.depth, a.hard_ic)
    par = Params(a.k0_init, a.k1_init, a.stage == "B")
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": a.lr},
                            {"params": [q for q in par.parameters()], "lr": a.lr_param}])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1.0 / max(a.steps, 1)))
    hist, t0 = [], time.time()
    for it in range(a.steps + 1):
        opt.zero_grad()
        (c,) = pick(a.batch, col); l_pde = (pde_res(net, par, c) ** 2).mean()
        ss, sn, sh, stg = pick(a.batch // 2, s_s, s_n, s_h, s_tg); l_bc = (bc_res(net, par, ss, sn, sh, stg) ** 2).mean()
        iS, iT = pick(a.batch // 2, i_s, i_T); l_ic = ((net(iS) - iT) ** 2).mean()
        l_data = ((net(d_s) - d_T) ** 2).mean()
        loss = a.w_pde * l_pde + a.w_bc * l_bc + a.w_ic * l_ic + a.w_data * l_data
        loss.backward(); opt.step(); sched.step()
        if it % a.log_every == 0:
            r = dict(step=it, loss=loss.item(), pde=l_pde.item(), bc=l_bc.item(), ic=l_ic.item(),
                     data=l_data.item(), K0=par.K0().item(), K1=par.K1().item(), sec=time.time() - t0)
            hist.append(r); print({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    pd.DataFrame(hist).to_csv(f"{a.out}/history.csv", index=False)
    # scoring against the answer key (t > 0 only) and against the true k(T) curve
    v = pd.read_csv(f"{d}/validation_nodes.csv"); v = v[v.t > 0].sample(min(30000, len(v)), random_state=0)
    with torch.no_grad():
        pred = net(tt(star(v[["x", "y", "z", "t"]].values))).numpy().ravel() * DT + T0
    rel_l2 = float(np.linalg.norm(pred - v.T_true.values) / np.linalg.norm(v.T_true.values))
    Tg = np.linspace(300, 1200, 91); K0, K1 = par.K0().item(), par.K1().item()
    kc = float(np.mean(np.abs((K0 + K1 * (Tg - 300)) - (K0_TRUE + K1_TRUE * (Tg - 300))) / (K0_TRUE + K1_TRUE * (Tg - 300))))
    res = dict(K0=K0, K1=K1, K0_err_pct=100 * abs(K0 - K0_TRUE) / K0_TRUE, K1_err_pct=100 * abs(K1 - K1_TRUE) / K1_TRUE,
               k_curve_mean_rel_err_pct=100 * kc, field_rel_L2_t_gt_0=rel_l2, args=vars(a))
    json.dump(res, open(f"{a.out}/result.json", "w"), indent=2); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
