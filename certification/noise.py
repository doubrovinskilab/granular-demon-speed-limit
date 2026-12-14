from dsmc import *
from reduced import *
import time
p=Pars(r=10); Tc=0.7453; T0=sym_state(Tc,p)[1]
for N in [2000,8000]:
    sl=[]; t=time.time()
    for k in range(12):
        s=DSMC(N,p,Tc,np.random.default_rng(k)); s.lift(0.4,T0,T0)
        s.step(2e-3,500); e0=s.eps(); s.step(2e-3,500); e1=s.eps(); sl.append(e1-e0)
    print(N,"slope mean",np.mean(sl),"std",np.std(sl),"time/burst",(time.time()-t)/12)
