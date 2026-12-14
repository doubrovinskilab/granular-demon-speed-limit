from reduced import *
import json
res=[]
for r in [0.01,0.03,0.1,0.2,0.3,0.5,0.7,1.0,1.5,2,3,5,10,30]:
    p=Pars(r=r)
    Tc,c2,ev,br=criticality_R2(p)
    evs=sorted(ev,key=lambda z:-z.real)
    res.append(dict(r=r,Tc=Tc,c2=c2))
    print(f"r={r:6.2f}: Tc={Tc:.5f}  c2={c2:+.4f} ({'supercritical' if c2<0 else 'SUBCRITICAL'})  eigs at onset: "+", ".join(f"{z.real:+.3f}{z.imag:+.3f}i" for z in evs))
json.dump(res,open('scan_r.json','w'))
