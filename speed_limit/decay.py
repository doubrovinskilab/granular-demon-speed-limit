"""Relaxation of a macroscopic imbalance eps0=0.3 at Tb=1.3: half-life in DSMC vs models (same lift)."""
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_HERE)

import sys; sys.path.insert(0,_os.path.join(_ROOT,'certification'))
from dsmc import *
from reduced import *; from reduced3 import *
from scipy.integrate import solve_ivp
from multiprocessing import Pool
import json
Tb=1.3; e0=0.3
def run(a):
    r,dt,Tmax,seed=a; p=Pars(r=r); s=DSMC(4000,p,Tb,np.random.default_rng(seed)); s.parity=True
    T0=sym_state(Tb,p)[1]; s.lift(e0,T0,T0); out=[s.eps()]; ts=np.linspace(0,Tmax,201)
    for k in range(200): s.step(dt,int(round((ts[k+1]-ts[k])/dt))); out.append(s.eps())
    return out
def half(ts,e):
    i=np.argmax(e<=e0/2); 
    if i==0: return np.nan
    return ts[i-1]+(ts[i]-ts[i-1])*(e[i-1]-e0/2)/(e[i-1]-e[i])
def model_half(model,r,Tmax):
    p=Pars(r=r); T0=sym_state(Tb,p)[1]
    if model=='R1':
        f=lambda t,u: [p.nu*(F_flux(1-u[0],Tb,p)-F_flux(1+u[0],Tb,p))/1.0]; u0=[e0]   # d eps/dt = d nA/dt
        sol=solve_ivp(f,(0,Tmax),u0,dense_output=True,rtol=1e-9,atol=1e-12); g=lambda t: sol.sol(t)[0]
    elif model=='R2':
        sol=solve_ivp(lambda t,u: rhs_R2(u,Tb,p),(0,Tmax),[1+e0,T0,T0],method='LSODA',dense_output=True,rtol=1e-9,atol=1e-12); g=lambda t: sol.sol(t)[0]-1
    else:
        nA,nB=1+e0,1-e0; h=lambda n: n*fhot(T0,p,True)
        sol=solve_ivp(lambda t,u: rhs_R3c(u,Tb,p,True),(0,Tmax),[nA,h(nA),h(nB),h(nA)*T0,h(nB)*T0,T0,T0],method='LSODA',dense_output=True,rtol=1e-9,atol=1e-12); g=lambda t: sol.sol(t)[0]-1
    ts=np.linspace(0,Tmax,20001); return half(ts,np.array([g(t) for t in ts]))
if __name__=="__main__":
    res=[]
    plan=[(0.1,2e-3,250),(0.3,2e-3,100),(1,2e-3,40),(3,2e-3,15),(10,2e-3,6),(30,1e-3,4),(100,1e-3,4),(300,5e-4,4),(1000,5e-4,4)]
    for r,dt,Tmax in plan:
        with Pool(2) as pool: E=np.array(pool.map(run,[(r,dt,Tmax,100+k) for k in range(16)]))
        ts=np.linspace(0,Tmax,201); m=E.mean(0)
        hs=[half(ts,np.mean(E[np.random.default_rng(b).integers(0,16,16)],0)) for b in range(500)]
        th=half(ts,m); d=dict(r=r,t_half=th,dt_half=np.nanstd(hs),R1=model_half('R1',r,Tmax*3),R2=model_half('R2',r,Tmax*3),R3=model_half('R3',r,Tmax*3),eps=m.tolist(),ts=ts.tolist())
        res.append(d); json.dump(res,open('decay_results.json','w'))
        print(f"r={r}: DSMC t1/2={th:.3f}±{d['dt_half']:.3f}  R1 {d['R1']:.3f}  R2 {d['R2']:.3f}  R3 {d['R3']:.3f}",flush=True)
