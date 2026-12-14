"""
Two-compartment granular gas: reduced models.

Microscopic picture (simulated by DSMC in dsmc.py):
  * N particles, 2D velocities, unit mass; compartments A, B of equal size.
    Densities are normalised so that n_A + n_B = 2 (n = 1 in the symmetric state).
  * Inelastic Maxwell-type collisions inside each compartment: each particle collides at rate
    lam * n, restitution alpha, random impact direction.
  * Heat bath (Ornstein-Uhlenbeck) at temperature Tb with relaxation time tau_b.
  * Exchange: a particle with kinetic energy E = v^2/2 > Es crosses to the other compartment
    at rate nu_s ("slit").
  Granular temperature T = <E> per particle (2D).

Reduced model R2 ("temperature model", Gaussian/Maxwellian closure in each compartment):
  dn_A/dt = nu_s [ n_B e^{-Es/T_B} - n_A e^{-Es/T_A} ]
  d(n_A T_A)/dt = (2/tau_b)(n_A Tb - n_A T_A) - lam (1-alpha^2)/4 n_A^2 T_A
                  + nu_s [ n_B e^{-Es/T_B}(Es+T_B) - n_A e^{-Es/T_A}(Es+T_A) ]
  and the same for B.  (For an exponential energy distribution, escaping particles carry Es+T.)

Reduced model R1 ("flux model"): temperatures slaved to bath + collisional cooling,
  T(n) = Tb / (1 + kappa n),  kappa = lam (1-alpha^2) tau_b / 8,
  dn_A/dt = nu_s [F(n_B) - F(n_A)],  F(n) = n exp(-Es/T(n)).
R1 is the limit nu_s * tau_b -> 0 of R2.
"""
import numpy as np
from scipy.optimize import fsolve

class Pars:
    def __init__(self, r=0.1, alpha=0.5, Es=1.0, tau_b=1.0, kappa=1.0, beta=0.0):
        self.beta = beta                       # collision rate ~ (T)^beta: 0 Maxwell, 1/2 hard disks
        self.alpha, self.Es, self.tau_b = alpha, Es, tau_b
        self.lam = 8 * kappa / ((1 - alpha**2) * tau_b)
        self.kappa = kappa
        self.nu = r / tau_b                    # homotopy parameter r = nu_s * tau_b
        self.r = r

def rhs_R2(u, Tb, p):
    nA, TA, TB = u
    nB = 2 - nA
    c = p.lam * (1 - p.alpha**2) / 4
    fA = nA * np.exp(-p.Es / TA); fB = nB * np.exp(-p.Es / TB)
    dnA = p.nu * (fB - fA)
    dEA = (2 / p.tau_b) * nA * (Tb - TA) - c * nA**2 * TA**(1 + p.beta) + p.nu * (fB * (p.Es + TB) - fA * (p.Es + TA))
    dEB = (2 / p.tau_b) * nB * (Tb - TB) - c * nB**2 * TB**(1 + p.beta) + p.nu * (fA * (p.Es + TA) - fB * (p.Es + TB))
    dTA = (dEA - TA * dnA) / nA
    dTB = (dEB + TB * dnA) / nB
    return np.array([dnA, dTA, dTB])

def jac(f, u, *a, h=1e-7):
    f0 = f(u, *a); J = np.empty((f0.size, u.size))
    for j in range(u.size):
        du = np.zeros_like(u); du[j] = h
        J[:, j] = (f(u + du, *a) - f0) / h
    return J

def sym_state(Tb, p):
    from scipy.optimize import brentq
    c = p.lam * (1 - p.alpha**2) / 4
    T = brentq(lambda T: (2 / p.tau_b) * (Tb - T) - c * T**(1 + p.beta), 1e-9, Tb)
    return np.array([1.0, T, T])

def antisym_growth(Tb, p):
    """eigenvalues of R2 at the symmetric state (antisymmetric + symmetric modes)"""
    return np.linalg.eigvals(jac(rhs_R2, sym_state(Tb, p), Tb, p))

def onset_R2(p, lo=None, hi=5.0):
    if lo is None:
        lo = 0.4
        while antisym_growth(lo, p).real.max() <= 0 and lo > 0.02: lo *= 0.7
    """largest Tb at which the symmetric state is unstable (clustering for Tb < Tc)"""
    g = lambda Tb: antisym_growth(Tb, p).real.max()
    # bisection: unstable at lo, stable at hi
    assert g(lo) > 0 and g(hi) < 0, (g(lo), g(hi))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0: lo = mid
        else: hi = mid
    ev = antisym_growth(0.5 * (lo + hi), p)
    return 0.5 * (lo + hi), ev

def branch_R2(p, eps_list, Tc):
    """asymmetric steady states with n_A = 1 + eps; returns Tb(eps)"""
    out = []; guess = None
    for eps in eps_list:
        def F(x):
            TA, TB, Tb = x
            return rhs_R2(np.array([1 + eps, TA, TB]), Tb, p)
        if guess is None:
            T0 = sym_state(Tc, p)[1]; guess = np.array([T0, T0, Tc])
        sol, info, ier, msg = fsolve(F, guess, full_output=True, xtol=1e-13)
        if ier != 1: out.append((eps, np.nan, np.nan, np.nan)); continue
        guess = sol
        out.append((eps, sol[2], sol[0], sol[1]))
    return np.array(out)

def criticality_R2(p):
    Tc, ev = onset_R2(p)
    eps = np.linspace(0.01, 0.12, 12)
    br = branch_R2(p, eps, Tc)
    ok = ~np.isnan(br[:, 1])
    c2 = np.polyfit(br[ok, 0]**2, br[ok, 1] - Tc, 1)[0]
    # clustering for Tb < Tc: supercritical branch lies at Tb < Tc  -> c2 < 0
    return Tc, c2, ev, br

# ---------------- flux model R1 ----------------
def F_flux(n, Tb, p):
    return n * np.exp(-p.Es * (1 + p.kappa * n) / Tb)

def criticality_R1(p):
    Tc = p.Es * p.kappa      # F'(1) = 0
    # dn/dt = nu [F(1-e) - F(1+e)] = -2 nu [F' e + F''' e^3/6]; steady branch: F'(Tb) = -F''' e^2/6
    return Tc
