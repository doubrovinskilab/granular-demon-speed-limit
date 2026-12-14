# Global fit of all drift points at a checkpoint to D = a (Tb - Tc) eps + g3 eps^3 + g5 eps^5   (eps <= emax)
import json, glob, numpy as np
from scipy.optimize import least_squares
def load(r):
    P=[]
    for f in glob.glob(f'diag_r{r}*.json'):
        d=json.load(open(f))
        if d['r']!=r: continue
        for row in d['res']:
            for e,s,se in zip(row['em'],row['sm'],row['se']): P.append((row['Tb'],e,s,se))
    return np.array(P)
for r in [10,100,600]:
    P=load(r); P=P[P[:,1]<=0.62]
    Tb,e,D,s=P.T
    f=lambda q: (q[0]*(Tb-q[1])*e + q[2]*e**3 + q[3]*e**5 - D)/s
    q0=[-0.3,0.7,-0.05,0.0]; res=least_squares(f,q0)
    J=res.jac; cov=np.linalg.inv(J.T@J)*max(1,(res.fun**2).sum()/(len(D)-4)); err=np.sqrt(np.diag(cov))
    a,Tc,g3,g5=res.x
    c2=g3/abs(a); dc2=abs(c2)*np.sqrt((err[2]/g3)**2+(err[0]/a)**2)
    print(f'r={r}: {len(D)} drift points, chi2/dof={(res.fun**2).sum()/(len(D)-4):.2f}  Tc={Tc:.3f}±{err[1]:.3f}  g3={g3:+.3f}±{err[2]:.3f}  mu\'={a:+.3f}±{err[0]:.3f}  ->  c2={c2:+.3f}±{dc2:.3f}')
