"""Checkpoint drift maps, second campaign: parity exchange (dt=2e-3 at every r), window t=1..3,
8 lift amplitudes, M replicas, N=8000. Output: diag2_r{r}.json (appended per Tb)."""
from dsmc import *
from reduced import *
from multiprocessing import Pool
import json, sys, time, os
TIMES=[1.0,1.5,2.0,2.5,3.0]
AMPS=[0.15,0.25,0.35,0.45,0.55,0.65,0.75]
DT=float(os.environ.get("DT","2e-3"))
def one(a):
    r,Tb,T0,e0,seed,N=a
    p=Pars(r=r); s=DSMC(N,p,Tb,np.random.default_rng(seed)); s.parity=True; s.lift(e0,T0,T0)
    out=[];t=0.0
    for x in TIMES: s.step(DT,int(round((x-t)/DT))); t=x; out.append(s.eps())
    return out
if __name__=="__main__":
    r=float(sys.argv[1]); Tbs=[float(x) for x in sys.argv[2].split(',')]; M=int(sys.argv[3]); N=8000
    fn=f'diag2_r{int(r)}.json'
    res=json.load(open(fn))['res'] if os.path.exists(fn) else []
    p=Pars(r=r)
    for Tb in Tbs:
        if any(abs(x['Tb']-Tb)<1e-9 for x in res): continue
        T0=sym_state(Tb,p)[1]; t0=time.time()
        with Pool(2) as pool:
            out=np.array(pool.map(one,[(r,Tb,T0,e0,104729*i+k+int(Tb*1e5)+int(r)*7,N) for i,e0 in enumerate(AMPS) for k in range(M)])).reshape(len(AMPS),M,len(TIMES))
        em=out.mean(axis=(1,2)); sl=np.array([[np.polyfit(TIMES,out[i,k],1)[0] for k in range(M)] for i in range(len(AMPS))])
        sm=sl.mean(1); se=sl.std(1,ddof=1)/np.sqrt(M)
        res.append(dict(Tb=Tb,em=em.tolist(),sm=sm.tolist(),se=se.tolist()))
        json.dump(dict(r=r,M=M,N=N,res=res),open(fn,'w'))
        print(f"r={r} Tb={Tb:.3f} [{time.time()-t0:.0f}s]: "+"  ".join(f"{a:.2f}:{b:+.4f}±{c:.4f}" for a,b,c in zip(em,sm,se)),flush=True)
