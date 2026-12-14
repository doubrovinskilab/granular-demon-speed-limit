# Mean-field variants for the Marconi-Puglisi parameters: energy-flux factor (1 = consistent, 2 = as in their eq. 19)
# and cooling prefactor (sqrt(pi): what their stated collision rate gives; 1: their eq. 17)
import numpy as np
from scipy.optimize import brentq, fsolve
a,Ts,V,tb,ts,sig,N=0.7,1.0,100.0,1.0,0.5,1.0,1000
VA=V/2
def make(kE,kc):
    def rhs(u,Tb):
        xA,TA,TB=u; xB=1-xA; nA,nB=N*xA/VA,N*xB/VA
        fA,fB=xA*np.exp(-Ts/TA),xB*np.exp(-Ts/TB)
        dx=(fB-fA)/ts
        cool=lambda n,T: kc*sig*(1-a*a)*n*T**1.5
        dEA=(2/tb)*xA*(Tb-TA)-xA*cool(nA,TA)+kE*(fB*(Ts+TB)-fA*(Ts+TA))/ts
        dEB=(2/tb)*xB*(Tb-TB)-xB*cool(nB,TB)+kE*(fA*(Ts+TA)-fB*(Ts+TB))/ts
        return np.array([dx,(dEA-TA*dx)/xA,(dEB+TB*dx)/xB])
    def sym(Tb):
        T=brentq(lambda T:(2/tb)*(Tb-T)-kc*sig*(1-a*a)*(N/V)*T**1.5,1e-9,Tb); return np.array([0.5,T,T])
    return rhs,sym
def jac(f,u,Tb,h=1e-7):
    f0=f(u,Tb);J=np.empty((3,3))
    for j in range(3):
        d=np.zeros(3);d[j]=h;J[:,j]=(f(u+d,Tb)-f0)/h
    return J
for kE,kc,name in [(1,np.sqrt(np.pi),'consistent flux, cooling of stated collision rule'),
                   (1,1.0,'consistent flux, cooling of their eq.17'),
                   (2,1.0,'their eqs. 19-21 as printed'),
                   (2,np.sqrt(np.pi),'their flux factor, cooling of collision rule')]:
    rhs,sym=make(kE,kc)
    g=lambda Tb: np.linalg.eigvals(jac(rhs,sym(Tb),Tb)).real.max()
    Tbs=np.linspace(0.05,8,400); gs=np.array([g(t) for t in Tbs])
    i=np.where((gs[:-1]>0)&(gs[1:]<=0))[0]
    if len(i)==0: print(name,': no onset found'); continue
    lo,hi=Tbs[i[-1]],Tbs[i[-1]+1]
    for _ in range(60):
        m=0.5*(lo+hi); lo,hi=(m,hi) if g(m)>0 else (lo,m)
    Tc=0.5*(lo+hi); Tgr=sym(Tc)[1]
    out=[];guess=None
    for e in np.linspace(0.005,0.9,180):
        F=lambda z: rhs(np.array([0.5*(1+e),z[0],z[1]]),z[2])
        if guess is None: guess=np.array([Tgr,Tgr,Tc])
        sol,info,ier,msg=fsolve(F,guess,full_output=True,xtol=1e-12)
        if ier==1 and abs(F(sol)).max()<1e-9: guess=sol; out.append((e,sol[2]))
    out=np.array(out); j=np.argmax(out[:,1])
    c2=np.polyfit(out[out[:,0]<0.1,0]**2,out[out[:,0]<0.1,1]-Tc,1)[0]
    kind='SUBCRITICAL (hysteretic)' if c2>0 else 'supercritical (continuous)'
    print(f'{name}: Tb_cr={Tc:.4f} (granular T={Tgr:.3f}), c2={c2:+.4f} -> {kind}; max Tb on branch {out[j,1]:.4f} at eps={out[j,0]:.2f}; loop width {(out[j,1]-Tc)/Tc*100:.1f}%')
