import numpy as np, json
from reduced import *
from reduced3 import *
rs=np.logspace(-1,3,33)
out=dict(r=rs.tolist(),R2=[],R3m=[],R3=[],R3maxw=[])
for r in rs:
    p=Pars(r=r)
    a=criticality_R2(p)[:2]; out['R2'].append([a[0],a[1]])
    b=criticality3(p,True); out['R3m'].append([b[0],b[1]])
    c=criticality3c(p,True); out['R3'].append([c[0],c[1]])
    d=criticality3c(p,False); out['R3maxw'].append([d[0],d[1]])
json.dump(out,open('curves.json','w'))
# effective c2 over the eps range sampled by DSMC branch points
def eff(branch,lo=0.15,hi=0.6):
    m=(branch[:,0]>=lo)&(branch[:,0]<=hi)&~np.isnan(branch[:,1])
    return np.polyfit(branch[m,0]**2,branch[m,1],1)
for r in [10,100,600]:
    p=Pars(r=r); Tc=onset3c(p,True); br=branch3c(p,True,np.linspace(0.01,0.65,65),Tc)
    c=eff(br); print(f'R3 r={r}: Tc={Tc:.3f} c2(small eps)={criticality3c(p,True)[1]:+.3f}  effective c2 over 0.15-0.6: {c[0]:+.3f} (intercept {c[1]:.3f})')
    Tc2,_=onset_R2(p); b2=branch_R2(p,np.linspace(0.01,0.65,65),Tc2); c=eff(b2); print(f'R2 r={r}: effective c2 over 0.15-0.6: {c[0]:+.3f}')
