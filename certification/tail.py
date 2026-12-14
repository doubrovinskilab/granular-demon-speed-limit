from dsmc import *
from reduced import *
for r,Tb in [(1,0.95),(10,0.78),(100,0.55),(600,0.42),(600,0.50)]:
    p=Pars(r=r); dt=min(2e-3,0.1/p.nu)
    s=DSMC(8000,p,Tb,np.random.default_rng(1)); T0=sym_state(Tb,p)[1]; s.lift(0.0,T0,T0)
    s.step(dt,int(2.0/dt))
    fr=[];Ts=[];hops=[]
    for k in range(20):
        c0=s.c.copy(); s.step(dt,int(0.05/dt)); hops.append((s.c!=c0).mean()/0.05)
        E=0.5*(s.v**2).sum(1); fr.append((E>p.Es).mean()); Ts.append(E.mean())
    T=np.mean(Ts); f=np.mean(fr)
    print(f"r={r:4} Tb={Tb}: T={T:.3f} (R2 {T0:.3f})  P(E>Es)={f:.4f}  Maxwell e^(-Es/T)={np.exp(-p.Es/T):.4f}  ratio={f/np.exp(-p.Es/T):.2f}   net hop-rate/particle={np.mean(hops):.3f}  R2 predicts {p.nu*np.exp(-p.Es/T0):.3f}")
