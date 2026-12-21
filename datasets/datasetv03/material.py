"""Inconel 718-like temperature-dependent properties (linear fits, APPROXIMATE).
Check against a supplier datasheet before quoting. Use these in the PINN loss too."""
K0, K1 = 11.4, 0.016      # k(T)  = K0 + K1*(T-300)   W/(m K)
CP0, CP1 = 435.0, 0.20    # cp(T) = CP0 + CP1*(T-300) J/(kg K)
RHO = 8190.0              # kg/m^3 (held constant)
def k_of_T(T):  return K0 + K1 * (T - 300.0)
def cp_of_T(T): return CP0 + CP1 * (T - 300.0)
