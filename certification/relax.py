from dsmc import *
from reduced import *
from multiprocessing import Pool
Tb=1.3
def one(a):
    r,seed=a; p=Pars(r=r); dt=min(2e-3,0.1/p.nu)
    s=DSMC(8000,p,Tb,np.random.default_rng(seed)); T0=sym_state(Tb,p)[1]; s.lift(0.3,T0,T0)
    ts=np.arange(0,3.01,0.1); out=[s.eps()]; t=0
    for x in ts[1:]: s.step(dt,int(round((x-t)/dt))); t=x; out.append(s.eps())
    return out
for r in [1,10,100,1000]:
    with Pool(2) as pool: E=np.array(pool.map(one,[(r,k) for k in range(8)]))
    m=E.mean(0); ts=np.arange(0,3.01,0.1)
    ok=m>0.03
    rate=np.polyfit(ts[ok][:15],np.log(m[ok][:15]),1)[0] if ok.sum()>3 else np.nan
    print(f'r={r}: eps(t)=',np.round(m[[0,1,2,5,10,20,30]],3),' fitted rate',round(rate,3),flush=True)
