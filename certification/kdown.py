"""Single isolated compartment (no exchange). Measure relaxation rate of the hot indicator I = [E > Es]."""
from dsmc import *
from reduced import *
import json, time
def measure(n, Tb, Nc=4000, dt=5e-4, T_run=6.0, sample=0.01, seed=0):
    p=Pars(r=0.0)            # nu = 0
    s=DSMC(Nc,p,Tb,np.random.default_rng(seed))
    s.c[:]=0; s.N=int(round(2*Nc/n))   # so that n_c = Nc/(N/2) = n  (only used for collision rate)
    s.v=np.random.default_rng(seed+1).standard_normal((Nc,2))*np.sqrt(Tb/(1+n))
    # restrict arrays: DSMC uses self.N for exchange/rng sizes -> override methods minimally
    s.exchange=lambda dt: None
    def collide(dt, s=s):
        v=s.v; M=s.rng.poisson(Nc*p.lam*n*dt/2); M=min(M,Nc//2)
        if M==0: return
        sel=s.rng.permutation(Nc)[:2*M]; i,j=sel[:M],sel[M:]
        th=s.rng.uniform(0,2*np.pi,M); e=np.stack([np.cos(th),np.sin(th)],1)
        g=v[i]-v[j]; gn=(g*e).sum(1); dv=((1+p.alpha)/2*gn)[:,None]*e; v[i]-=dv; v[j]+=dv
    s.collide=collide
    def bath(dt, s=s):
        f=np.exp(-dt/p.tau_b); s.v=s.v*f+np.sqrt(Tb*(1-f*f))*s.rng.standard_normal(s.v.shape)
    s.bath=bath
    s.step(dt,int(2.0/dt))
    k=int(round(sample/dt)); nsamp=int(T_run/sample)
    I=np.empty((nsamp,Nc),bool); Ts=[]
    for m in range(nsamp):
        s.step(dt,k); E=0.5*(s.v**2).sum(1); I[m]=E>p.Es; Ts.append(E.mean())
    f=I.mean(); X=I-f
    lags=np.arange(1,41)
    C=np.array([(X[:-l]*X[l:]).mean() for l in lags])/(X*X).mean()
    tau=lags*sample
    sel=(C>0.05)&(tau>=0.05)
    rate=-np.polyfit(tau[sel],np.log(C[sel]),1)[0]
    T=np.mean(Ts)
    return dict(n=n,Tb=Tb,T=float(T),f=float(f),fMax=float(np.exp(-p.Es/T)),rate=float(rate),C=C.tolist(),tau=tau.tolist())
res=[]
for Tb in [0.6,0.8]:
    for n in [0.5,1.0,1.5,2.0]:
        t=time.time(); r=measure(n,Tb); res.append(r)
        print(f"Tb={Tb} n={n}: T={r['T']:.3f} hot fraction={r['f']:.4f} (Maxwell {r['fMax']:.4f})  decay rate of hot indicator = {r['rate']:.2f}   [{time.time()-t:.0f}s]",flush=True)
json.dump(res,open('kdown.json','w'))
