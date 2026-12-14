from dsmc import *
from reduced import *
from multiprocessing import Pool
TIMES=[1.0,1.5,2.0]
def one(a):
    r,Tb,e0,dt,seed=a; p=Pars(r=r); s=DSMC(4000,p,Tb,np.random.default_rng(seed)); T0=sym_state(Tb,p)[1]; s.lift(e0,T0,T0)
    out=[];t=0
    for T in TIMES: s.step(dt,int(round((T-t)/dt))); t=T; out.append(s.eps())
    return np.polyfit(TIMES,out,1)[0]
for r,Tb,dts in [(10,0.76,[2e-3,2e-4]),(600,0.62,[1.67e-4,5e-5])]:
    for dt in dts:
        with Pool(2) as pool: sl=np.array(pool.map(one,[(r,Tb,0.25,dt,s) for s in range(32)]))
        print(f"r={r} Tb={Tb} dt={dt:.1e}: drift at eps=0.25: {sl.mean():+.4f} ± {sl.std()/np.sqrt(32):.4f}",flush=True)
