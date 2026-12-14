"""
Extended reduced model R3: shared population of hot particles.

State: n_A (n_B = 2 - n_A), h_A, h_B (densities of particles with E > Es in each compartment),
       T_A, T_B (mean energy per particle in each compartment).
Only hot particles can cross, at rate nu, and they keep crossing until they cool.
  dn_A/dt = nu (h_B - h_A)
  dh_A/dt = k_up(n_A,T_A) (n_A - h_A) - k_down(n_A) h_A - nu h_A + nu h_B
  dE_A/dt = (2/tau_b) n_A (Tb - T_A) - c n_A^2 T_A + nu [h_B (Es + T_B) - h_A (Es + T_A)]
with k_down(n) = a + b n  and  k_up = k_down f/(1-f),  f = psi(T) exp(-Es/T)  (equilibrium hot fraction),
so that in an isolated compartment h -> n f.  a, b, psi are measured in a SINGLE compartment
without exchange (kdown.py); nothing is fitted to two-compartment data.
For nu << k_down the hot populations are slaved, h = n f, and R3 reduces to the temperature model R2
(with psi = 1).
"""
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_HERE)

import numpy as np, json
from scipy.optimize import fsolve, brentq
from reduced import Pars, jac
CL = json.load(open(_os.path.join(_HERE,'closure_params.json')))

def fhot(T, p, tail):
    x = p.Es / T
    psi = np.exp(CL['c'] * max(x - CL['x0'], 0.0)**2) if tail else 1.0
    return psi * np.exp(-x)

def kdown(n): return CL['a'] + CL['b'] * n

def rhs_R3(u, Tb, p, tail):
    nA, hA, hB, TA, TB = u
    nB = 2 - nA
    c = p.lam * (1 - p.alpha**2) / 4
    out = []
    fA, fB = fhot(TA, p, tail), fhot(TB, p, tail)
    kA, kB = kdown(nA), kdown(nB)
    dnA = p.nu * (hB - hA)
    dhA = kA * fA / (1 - fA) * (nA - hA) - kA * hA - p.nu * hA + p.nu * hB
    dhB = kB * fB / (1 - fB) * (nB - hB) - kB * hB - p.nu * hB + p.nu * hA
    dEA = (2 / p.tau_b) * nA * (Tb - TA) - c * nA**2 * TA + p.nu * (hB * (p.Es + TB) - hA * (p.Es + TA))
    dEB = (2 / p.tau_b) * nB * (Tb - TB) - c * nB**2 * TB + p.nu * (hA * (p.Es + TA) - hB * (p.Es + TB))
    dTA = (dEA - TA * dnA) / nA
    dTB = (dEB + TB * dnA) / nB
    return np.array([dnA, dhA, dhB, dTA, dTB])

def sym_state3(Tb, p, tail):
    c = p.lam * (1 - p.alpha**2) / 4
    T = brentq(lambda T: (2 / p.tau_b) * (Tb - T) - c * T, 1e-9, Tb)
    h = fhot(T, p, tail)
    return np.array([1.0, h, h, T, T])

def growth3(Tb, p, tail):
    return np.linalg.eigvals(jac(rhs_R3, sym_state3(Tb, p, tail), Tb, p, tail))

def onset3(p, tail, lo=0.2, hi=3.0):
    g = lambda Tb: growth3(Tb, p, tail).real.max()
    if g(lo) <= 0: return np.nan
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def branch3(p, tail, eps_list, Tc):
    out = []; guess = None
    for eps in eps_list:
        nA = 1 + eps
        def F(x):
            hA, hB, TA, TB, Tb = x
            r = rhs_R3(np.array([nA, hA, hB, TA, TB]), Tb, p, tail)
            return r
        if guess is None:
            s = sym_state3(Tc, p, tail); guess = np.array([s[1], s[2], s[3], s[4], Tc])
        sol, info, ier, msg = fsolve(F, guess, full_output=True, xtol=1e-13)
        if ier != 1 or np.abs(F(sol)).max() > 1e-8:
            out.append((eps, np.nan)); continue
        guess = sol; out.append((eps, sol[4]))
    return np.array(out)

def criticality3(p, tail):
    Tc = onset3(p, tail)
    eps = np.linspace(0.01, 0.12, 12)
    br = branch3(p, tail, eps, Tc)
    ok = ~np.isnan(br[:, 1])
    c2 = np.polyfit(br[ok, 0]**2, br[ok, 1] - Tc, 1)[0]
    return Tc, c2

# ---------------------------------------------------------------------------------------------
# R3c: same as R3, plus the excess energy Q_c = sum over hot particles of (E - Es) in each compartment.
# A crossing particle carries Es plus the mean excess energy of the hot particles where it is,
# so shuttling particles carry the same energy both ways. New hot particles are created with
# mean excess T_c (exponential tail); hot particles cool at rate k_down and take their excess with them.
# Slow-exchange limit: Q_c = h_c T_c and R3c -> R2.   No new parameters.
def rhs_R3c(u, Tb, p, tail):
    # u has 7 entries; F in branch passes 6 + nA

    nA, hA, hB, QA, QB, TA, TB = u
    nB = 2 - nA
    c = p.lam * (1 - p.alpha**2) / 4
    fA, fB = fhot(TA, p, tail), fhot(TB, p, tail)
    kA, kB = kdown(nA), kdown(nB)
    pA = kA * fA / (1 - fA) * (nA - hA); pB = kB * fB / (1 - fB) * (nB - hB)
    dnA = p.nu * (hB - hA)
    dhA = pA - kA * hA - p.nu * hA + p.nu * hB
    dhB = pB - kB * hB - p.nu * hB + p.nu * hA
    dQA = pA * TA - kA * QA - p.nu * QA + p.nu * QB
    dQB = pB * TB - kB * QB - p.nu * QB + p.nu * QA
    jE = p.nu * ((hB * p.Es + QB) - (hA * p.Es + QA))          # net energy carried into A by crossings
    dEA = (2 / p.tau_b) * nA * (Tb - TA) - c * nA**2 * TA + jE
    dEB = (2 / p.tau_b) * nB * (Tb - TB) - c * nB**2 * TB - jE
    dTA = (dEA - TA * dnA) / nA
    dTB = (dEB + TB * dnA) / nB
    return np.array([dnA, dhA, dhB, dQA, dQB, dTA, dTB])

def sym_state3c(Tb, p, tail):
    s = sym_state3(Tb, p, tail); h, T = s[1], s[3]
    return np.array([1.0, h, h, h * T, h * T, T, T])

def onset3c(p, tail, lo=0.2, hi=3.0):
    g = lambda Tb: np.linalg.eigvals(jac(rhs_R3c, sym_state3c(Tb, p, tail), Tb, p, tail)).real.max()
    if g(lo) <= 0: return np.nan
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def branch3c(p, tail, eps_list, Tc):
    out = []; guess = None
    for eps in eps_list:
        nA = 1 + eps
        F = lambda x: rhs_R3c(np.array([nA, *x[:6]]), x[6], p, tail)  # 7 equations, 7 unknowns
        if guess is None:
            s = sym_state3c(Tc, p, tail); guess = np.array([*s[1:], Tc])
        sol, info, ier, msg = fsolve(F, guess, full_output=True, xtol=1e-13)
        if ier != 1 or np.abs(F(sol)).max() > 1e-8:
            out.append((eps, np.nan)); continue
        guess = sol; out.append((eps, sol[6]))
    return np.array(out)

def criticality3c(p, tail):
    Tc = onset3c(p, tail)
    eps = np.linspace(0.01, 0.12, 12)
    br = branch3c(p, tail, eps, Tc); ok = ~np.isnan(br[:, 1])
    return Tc, np.polyfit(br[ok, 0]**2, br[ok, 1] - Tc, 1)[0]
