from dsmc import *
from reduced import *
from reduced3 import *
import numpy as np
r,Tb,eps0=600,0.60,0.3
p=Pars(r=r); dt=0.1/p.nu
acc=dict(hA=[],hB=[],TA=[],TB=[],AB=0,BA=0,deps=[])
for seed in range(8):
    s=DSMC(8000,p,Tb,np.random.default_rng(seed)); T0=sym_state(Tb,p)[1]; s.lift(eps0,T0,T0)
    s.step(dt,int(1.0/dt))
    e0=s.eps(); tt=0
    for k in range(int(1.0/dt)):
        c0=s.c.copy(); s.step(dt)
        acc['AB']+=((c0==0)&(s.c==1)).sum(); acc['BA']+=((c0==1)&(s.c==0)).sum()
        if k%50==0:
            E=0.5*(s.v**2).sum(1); A=s.c==0; B=~A; NA=A.sum(); NB=B.sum(); half=s.N/2
            acc['hA'].append(((E>p.Es)&A).sum()/half); acc['hB'].append(((E>p.Es)&B).sum()/half)
            acc['TA'].append(E[A].mean()); acc['TB'].append(E[B].mean())
    acc['deps'].append(s.eps()-e0)
nA=1+eps0
hA,hB,TA,TB=[np.mean(acc[k]) for k in ['hA','hB','TA','TB']]
T=8*1.0; half=4000
print(f"DSMC at eps~{eps0}: T_A={TA:.3f} T_B={TB:.3f}  hot densities h_A={hA:.4f} h_B={hB:.4f}")
print(f"  gross flux A->B per unit time (density units) = {acc['AB']/T/half:.3f},  B->A = {acc['BA']/T/half:.3f}, net into A = {(acc['BA']-acc['AB'])/T/half:+.4f}; d eps/dt measured {np.mean(acc['deps']):+.4f}")
print(f"  'independent hops' check: nu*h_A = {p.nu*hA:.3f}, nu*h_B = {p.nu*hB:.3f}")
# what do the reduced models assume at these temperatures?
print(f"  R2 would set h = n f(T): h_A={nA*np.exp(-1/TA):.4f}, h_B={(2-nA)*np.exp(-1/TB):.4f}")
print(f"  isolated-compartment hot fraction with measured tail: h_A={nA*fhot(TA,p,True):.4f}, h_B={(2-nA)*fhot(TB,p,True):.4f}")
