from dsmc import *
from reduced import *
from multiprocessing import Pool
import sys
T=[1.0,1.5,2.0,2.5,3.0]
def one(a):
    r,Tb,e0,dt,par,seed=a; p=Pars(r=r); s=DSMC(4000,p,Tb,np.random.default_rng(seed)); s.parity=par
    T0=sym_state(Tb,p)[1]; s.lift(e0,T0,T0); out=[];t=0
    for x in T: s.step(dt,int(round((x-t)/dt))); t=x; out.append(s.eps())
    return np.polyfit(T,out,1)[0]
r,Tb=600,0.62
for e0 in [0.15,0.35]:
    for dt,par in [(1.67e-4,False),(2e-3,True),(5e-4,True)]:
        with Pool(2) as pool: sl=np.array(pool.map(one,[(r,Tb,e0,dt,par,1000+k) for k in range(48)]))
        print(f'eps0={e0} dt={dt:.2e} parity={par}: drift {sl.mean():+.4f} ± {sl.std()/np.sqrt(48):.4f}',flush=True)
