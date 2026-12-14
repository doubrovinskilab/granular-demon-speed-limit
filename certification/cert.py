from dsmc import *
from reduced import *
from scipy.integrate import solve_ivp
from multiprocessing import Pool
import json, sys, time
AMPS=[0.05,0.1,0.2,0.3,0.4,0.5,0.6]
TIMES=[1.0,1.5,2.0]
def one(args):
    r,Tb,T0,e0,seed,N=args
    p=Pars(r=r); dt=min(2e-3,0.05/p.nu)
    s=DSMC(N,p,Tb,np.random.default_rng(seed)); s.lift(e0,T0,T0)
    out=[]; t=0.0
    for T in TIMES:
        n=int(round((T-t)/dt)); s.step(dt,n); t=T; out.append(s.eps())
    return out
def r2_curve(p,Tb,T0):
    res=[]
    for e0 in AMPS:
        sol=solve_ivp(lambda t,u: rhs_R2(u,Tb,p),(0,TIMES[-1]),[1+e0,T0,T0],t_eval=TIMES,rtol=1e-9,atol=1e-11)
        e=sol.y[0]-1; res.append((e.mean(),np.polyfit(TIMES,e,1)[0]))
    return np.array(res)
def fit(x,y,w=None):
    A=np.column_stack([x,x**3,x**5]); W=np.ones_like(y) if w is None else w
    coef,_,_,_=np.linalg.lstsq(A*W[:,None],y*W,rcond=None)
    cov=np.linalg.inv((A*W[:,None]).T@(A*W[:,None]))
    return coef,np.sqrt(np.diag(cov))
if __name__=="__main__":
    rs=[float(a) for a in sys.argv[1:]]; N=8000; M=48
    allres=[]
    for r in rs:
        p=Pars(r=r); Tc,c2,ev,br=criticality_R2(p); T0=sym_state(Tc,p)[1]
        t0=time.time()
        with Pool(2) as pool:
            jobs=[(r,Tc,T0,e0,1000*i+k,N) for i,e0 in enumerate(AMPS) for k in range(M)]
            out=np.array(pool.map(one,jobs)).reshape(len(AMPS),M,len(TIMES))
        em=out.mean(axis=(1,2)); slopes=np.array([[np.polyfit(TIMES,out[i,k],1)[0] for k in range(M)] for i in range(len(AMPS))])
        sm=slopes.mean(1); se=slopes.std(1)/np.sqrt(M)
        R=r2_curve(p,Tc,T0)
        cF,eF=fit(em,sm,1/se); cR,_=fit(R[:,0],R[:,1])
        print(f"r={r}: Tc(R2)={Tc:.4f} c2(R2)={c2:+.4f}  [{time.time()-t0:.0f}s]")
        for i in range(len(AMPS)): print(f"   eps={em[i]:.3f} DSMC {sm[i]:+.4f}±{se[i]:.4f}   R2 {R[i,1]:+.4f}")
        print(f"   fit DSMC: lam={cF[0]:+.4f}±{eF[0]:.4f} g3={cF[1]:+.4f}±{eF[1]:.4f} g5={cF[2]:+.4f}±{eF[2]:.4f}")
        print(f"   fit R2  : lam={cR[0]:+.4f} g3={cR[1]:+.4f} g5={cR[2]:+.4f}",flush=True)
        allres.append(dict(r=r,Tc=Tc,c2=c2,em=em.tolist(),sm=sm.tolist(),se=se.tolist(),R2=R.tolist(),fitF=cF.tolist(),errF=eF.tolist(),fitR=cR.tolist()))
        json.dump(allres,open(f'cert_{"_".join(sys.argv[1:])}.json','w'))
