import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_HERE)
import numpy as np, glob, json, sys
sys.path.insert(0,_os.path.join(_ROOT,'certification'))
from reduced import *; from reduced3 import *
dt_s=0.02
def slow(J):
    w,v=np.linalg.eig(J); a=np.abs(v[0])/np.linalg.norm(v,axis=0); return w[np.argmax(a)].real
def acf(E,maxlag):
    E=E-E.mean(); n=len(E); f=np.fft.rfft(E,2*n); c=np.fft.irfft(f*np.conj(f))[:maxlag]; c/= (n-np.arange(maxlag)); return c/c[0]
res=[]
rs=sorted({float(f.split('_r')[1].split('_s')[0]) for f in glob.glob('eps_r*_s*.npy')})
Tb=1.3
for r in rs:
    Es=[np.load(f) for f in glob.glob(f'eps_r{r:g}_s*.npy')]
    p=Pars(r=r); m3=-slow(jac(rhs_R3c,sym_state3c(Tb,p,True),Tb,p,True))
    m1=2*p.nu*np.exp(-p.Es*(1+p.kappa)/Tb)*(p.kappa*p.Es/Tb-1)
    tau_guess=1/max(m3,1e-3); maxlag=int(min(4*tau_guess, 0.2*len(Es[0])*dt_s)/dt_s)+2
    C=np.mean([acf(E,maxlag) for E in Es],0); t=np.arange(maxlag)*dt_s
    # tail fit: exclude fast initial part (t<0.25) and noisy tail (C<0.1)
    sel=(t>=0.25)&(C>0.1)&(C<0.95)
    if sel.sum()<5: sel=(t>=0.05)&(C>0.1)
    A=np.polyfit(t[sel],np.log(C[sel]),1); mu=-A[0]; amp=np.exp(A[1])
    # error: split into halves (blocks) for each run
    blocks=[]
    for E in Es:
        for half in (E[:len(E)//2],E[len(E)//2:]):
            Cb=acf(half,maxlag); s=(t>=0.25)&(Cb>0.1)&(Cb<0.95)
            if s.sum()>=4: blocks.append(-np.polyfit(t[s],np.log(Cb[s]),1)[0])
    dmu=np.std(blocks,ddof=1)/np.sqrt(len(blocks)) if len(blocks)>1 else np.nan
    T=len(Es[0])*dt_s*len(Es)
    res.append(dict(r=r,mu=mu,dmu=dmu,amp=amp,R1=m1,R3=m3,T=T))
    print(f'r={r:7g}: DSMC mu={mu:.4f}±{dmu:.4f} (fast drop: C extrapolated to t=0 is {amp:.2f}; {T:.0f} tu) | R1/R2-like {m1:.4f} | R3 {m3:.4f}')
json.dump(res,open('acf_results.json','w'))
