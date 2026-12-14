from dsmc import *
from reduced import *
for r,Tb in [(10,0.78),(100,0.66),(600,0.66)]:
    p=Pars(r=r); dt=min(2e-3,0.1/p.nu); s=DSMC(4000,p,Tb,np.random.default_rng(3)); T0=sym_state(Tb,p)[1]; s.lift(0,T0,T0)
    s.step(dt,int(1.0/dt))
    hot_prev=(0.5*(s.v**2).sum(1)>p.Es); hops=np.zeros(4000); exc_hops=[]; 
    for k in range(int(2.0/dt)):
        c0=s.c.copy(); s.step(dt)
        hops+= (s.c!=c0)
        hot=(0.5*(s.v**2).sum(1)>p.Es)
        ended=hot_prev & ~hot
        exc_hops+=list(hops[ended]); hops[ended]=0; hops[~hot & ~hot_prev]=0
        hot_prev=hot
    ex=np.array(exc_hops)
    print(f"r={r:4}: excursions above Es: {ex.size}, mean crossings per excursion = {ex.mean():.2f}, fraction with >=2 crossings = {(ex>=2).mean():.2f}")
