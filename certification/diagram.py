from cert import *
import json, sys, time
AMPS2=[0.05,0.15,0.25,0.35,0.45,0.55,0.65]
def one2(args):
    r,Tb,T0,e0,seed,N=args
    p=Pars(r=r); dt=min(2e-3,0.1/p.nu)
    s=DSMC(N,p,Tb,np.random.default_rng(seed)); s.lift(e0,T0,T0)
    out=[]; t=0.0
    for T in TIMES:
        n=int(round((T-t)/dt)); s.step(dt,n); t=T; out.append(s.eps())
    return out
if __name__=="__main__":
    r=float(sys.argv[1]); Tbs=[float(a) for a in sys.argv[2].split(',')]; N=int(sys.argv[4]) if len(sys.argv)>4 else 8000; M=int(sys.argv[3]) if len(sys.argv)>3 else 32
    p=Pars(r=r); res=[]
    for Tb in Tbs:
        T0=sym_state(Tb,p)[1]; t0=time.time()
        with Pool(2) as pool:
            out=np.array(pool.map(one2,[(r,Tb,T0,e0,7919*i+k+int(Tb*1e4),N) for i,e0 in enumerate(AMPS2) for k in range(M)])).reshape(len(AMPS2),M,len(TIMES))
        em=out.mean(axis=(1,2)); sl=np.array([[np.polyfit(TIMES,out[i,k],1)[0] for k in range(M)] for i in range(len(AMPS2))])
        sm=sl.mean(1); se=sl.std(1)/np.sqrt(M)
        # R2 with identical estimator
        R=[]
        for e0 in AMPS2:
            sol=solve_ivp(lambda t,u: rhs_R2(u,Tb,p),(0,TIMES[-1]),[1+e0,T0,T0],t_eval=TIMES,rtol=1e-9,atol=1e-11)
            e=sol.y[0]-1; R.append((e.mean(),np.polyfit(TIMES,e,1)[0]))
        R=np.array(R)
        print(f"r={r} Tb={Tb:.4f} [{time.time()-t0:.0f}s]: "+"  ".join(f"{a:.2f}:{b:+.4f}±{c:.4f}(R2 {d:+.4f})" for a,b,c,d in zip(em,sm,se,R[:,1])),flush=True)
        res.append(dict(Tb=Tb,em=em.tolist(),sm=sm.tolist(),se=se.tolist(),R2=R.tolist()))
        json.dump(dict(r=r,res=res),open(f"diag_r{int(r)}_{sys.argv[2].replace(",","_")}.json","w"))
