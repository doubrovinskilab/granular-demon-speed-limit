import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_HERE)
import sys; sys.path.insert(0,_os.path.join(_ROOT,'certification'))
import numpy as np
from scipy.integrate import solve_ivp
from reduced import Pars
from reduced3 import fhot, kdown
def rhs2(u,TbA,TbB,p):
    nA,TA,TB=u; nB=2-nA; c=p.lam*(1-p.alpha**2)/4
    fA=nA*np.exp(-p.Es/TA); fB=nB*np.exp(-p.Es/TB)
    dn=p.nu*(fB-fA); J=p.nu*(fA*(p.Es+TA)-fB*(p.Es+TB))       # energy current A->B
    dEA=(2/p.tau_b)*nA*(TbA-TA)-c*nA**2*TA-J; dEB=(2/p.tau_b)*nB*(TbB-TB)-c*nB**2*TB+J
    return np.array([dn,(dEA-TA*dn)/nA,(dEB+TB*dn)/nB]),J
def rhs3(u,TbA,TbB,p,tail=True):
    nA,hA,hB,QA,QB,TA,TB=u; nB=2-nA; c=p.lam*(1-p.alpha**2)/4
    fA,fB=fhot(TA,p,tail),fhot(TB,p,tail); kA,kB=kdown(nA),kdown(nB)
    pA=kA*fA/(1-fA)*(nA-hA); pB=kB*fB/(1-fB)*(nB-hB)
    dn=p.nu*(hB-hA)
    dhA=pA-kA*hA-p.nu*hA+p.nu*hB; dhB=pB-kB*hB-p.nu*hB+p.nu*hA
    dQA=pA*TA-kA*QA-p.nu*QA+p.nu*QB; dQB=pB*TB-kB*QB-p.nu*QB+p.nu*QA
    J=p.nu*((hA*p.Es+QA)-(hB*p.Es+QB))
    dEA=(2/p.tau_b)*nA*(TbA-TA)-c*nA**2*TA-J; dEB=(2/p.tau_b)*nB*(TbB-TB)-c*nB**2*TB+J
    return np.array([dn,dhA,dhB,dQA,dQB,(dEA-TA*dn)/nA,(dEB+TB*dn)/nB]),J
def steady(model,r,TbA,TbB,tail=True):
    p=Pars(r=r)
    if model=='R2': f=lambda t,u: rhs2(u,TbA,TbB,p)[0]; u0=[1,0.6,0.6]
    else:
        T=0.6; h=fhot(T,p,tail); f=lambda t,u: rhs3(u,TbA,TbB,p,tail)[0]; u0=[1,h,h,h*T,h*T,T,T]
    sol=solve_ivp(f,(0,2000/max(1,1)),u0,method='LSODA',rtol=1e-10,atol=1e-12)
    u=sol.y[:,-1]
    J=rhs2(u,TbA,TbB,p)[1] if model=='R2' else rhs3(u,TbA,TbB,p,tail)[1]
    return u,J
if __name__=="__main__":
    TbA,TbB=1.5,1.1
    for r in [0.1,0.3,1,3,10,30,100,300,1000]:
        u2,J2=steady('R2',r,TbA,TbB); u3,J3=steady('R3',r,TbA,TbB)
        print(f'r={r:6}: R2 J={J2:.4f} (nA={u2[0]:.3f}, TA={u2[1]:.3f}, TB={u2[2]:.3f}) | R3 J={J3:.4f} (nA={u3[0]:.3f}, TA={u3[5]:.3f}, TB={u3[6]:.3f})')
