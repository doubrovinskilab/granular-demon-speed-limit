# Mean field of the Marconi-Puglisi model (consistent energy bookkeeping: escaping particles carry Ts+T)
import numpy as np
from scipy.optimize import brentq, fsolve
a,Ts,V,tb,ts,sig,N=0.7,1.0,100.0,1.0,0.5,1.0,1000
VA=V/2
def rhs(u,Tb):
    xA,TA,TB=u; xB=1-xA          # fractions of particles
    nA,nB=N*xA/VA,N*xB/VA
    fA,fB=xA*np.exp(-Ts/TA),xB*np.exp(-Ts/TB)
    dx=(fB-fA)/ts
    cool=lambda n,T: np.sqrt(np.pi)*sig*(1-a*a)*n*T**1.5     # per particle dT/dt from collisions
    dEA=(2/tb)*xA*(Tb-TA)-xA*cool(nA,TA)+(fB*(Ts+TB)-fA*(Ts+TA))/ts
    dEB=(2/tb)*xB*(Tb-TB)-xB*cool(nB,TB)+(fA*(Ts+TA)-fB*(Ts+TB))/ts
    return np.array([dx,(dEA-TA*dx)/xA,(dEB+TB*dx)/xB])
def jac(u,Tb,h=1e-7):
    f0=rhs(u,Tb);J=np.empty((3,3))
    for j in range(3):
        d=np.zeros(3);d[j]=h;J[:,j]=(rhs(u+d,Tb)-f0)/h
    return J
def sym(Tb):
    n=N/V; T=brentq(lambda T:(2/tb)*(Tb-T)-np.sqrt(np.pi)*sig*(1-a*a)*n*T**1.5,1e-9,Tb); return np.array([0.5,T,T])
g=lambda Tb: np.linalg.eigvals(jac(sym(Tb),Tb)).real.max()
for Tb in [0.5,1,2,3,4,6,8]: print(Tb, round(g(Tb),4))
lo,hi=0.5,20
while g(hi)>0: hi*=2
lo=hi/2
while g(lo)<0: lo/=2
for _ in range(60):
    m=0.5*(lo+hi)
    if g(m)>0: lo=m
    else: hi=m
Tc=0.5*(lo+hi); print("mean-field T_cr =",Tc)
# branch: x_A = 0.5(1+eps)
out=[];guess=None
for e in np.linspace(0.01,0.9,60):
    F=lambda z: rhs(np.array([0.5*(1+e),z[0],z[1]]),z[2])
    if guess is None: s=sym(Tc); guess=np.array([s[1],s[1],Tc])
    sol,info,ier,msg=fsolve(F,guess,full_output=True,xtol=1e-12)
    if ier==1: guess=sol; out.append((e,sol[2]))
out=np.array(out); i=np.argmax(out[:,1])
print("branch: Tb at eps=0.05,0.2,0.5:",np.interp([0.05,0.2,0.5],out[:,0],out[:,1]), " max Tb on branch",out[i])
np.save('mf_branch.npy',out)
