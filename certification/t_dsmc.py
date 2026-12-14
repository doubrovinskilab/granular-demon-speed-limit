from dsmc import *
from reduced import *
import time
p=Pars(r=10); rng=np.random.default_rng(0)
s=DSMC(2000,p,1.0,rng); s.lift(0.0,0.5,0.5)
t=time.time(); dt=2e-3
s.step(dt,500); print("time per 500 steps",time.time()-t)
Ts=[]; 
for k in range(20): s.step(dt,100); Ts.append(s.temps())
print("DSMC T:",np.mean(Ts,0),"predicted 0.5; eps",s.eps())
# non-Maxwellian check: fraction above Es vs exp(-Es/T)
E=0.5*(s.v**2).sum(1); T=E.mean(); print("P(E>Es):",(E>1).mean(),"Maxwell:",np.exp(-1/T))
