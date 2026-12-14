"""Stationary runs above onset; autocorrelation of eps; slow relaxation rate."""
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_HERE)

import sys; sys.path.insert(0,_os.path.join(_ROOT,'certification'))
from dsmc import *
from reduced import *
import json, time
r=float(sys.argv[1]); Ttot=float(sys.argv[2]); N=int(sys.argv[3]); dt=float(sys.argv[4]); seed=int(sys.argv[5])
Tb=1.3; p=Pars(r=r)
s=DSMC(N,p,Tb,np.random.default_rng(seed)); s.parity=True
T0=sym_state(Tb,p)[1]; s.lift(0.0,T0,T0); s.step(dt,int(5/dt))
every=max(1,int(round(0.02/dt))); n=int(Ttot/(every*dt)); E=np.empty(n); t0=time.time()
for i in range(n): s.step(dt,every); E[i]=s.eps()
np.save(f'eps_r{r:g}_s{seed}.npy',E)
print(f'r={r} done {Ttot} tu in {time.time()-t0:.0f}s, var={E.var():.2e}',flush=True)
