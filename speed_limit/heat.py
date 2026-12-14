"""DSMC with different bath temperatures in the two compartments; measure energy current through the window."""
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_HERE)

import sys; sys.path.insert(0,_os.path.join(_ROOT,'certification'))
from dsmc import *
from reduced import *
from heat_models import steady
import json, time
class Heat(DSMC):
    def bath(self, dt):
        p=self.p; f=np.exp(-dt/p.tau_b); Tb=np.where(self.c==0,self.TbA,self.TbB)[:,None]
        self.v=self.v*f+np.sqrt(Tb*(1-f*f))*self.rng.standard_normal(self.v.shape)
    def exchange(self, dt):
        p=self.p; E=0.5*(self.v**2).sum(1)
        prob=0.5*(1-np.exp(-2*p.nu*dt)) if self.parity else 1-np.exp(-p.nu*dt)
        hop=(E>p.Es)&(self.rng.random(self.N)<prob)
        self.W+= E[hop&(self.c==0)].sum()-E[hop&(self.c==1)].sum()     # energy carried A->B
        self.c[hop]^=1
r=float(sys.argv[1]); dt=float(sys.argv[2]); burn=float(sys.argv[3]); Tm=float(sys.argv[4]); seed=int(sys.argv[5]); N=4000
TbA,TbB=1.5,1.1
p=Pars(r=r); s=Heat(N,p,TbA,np.random.default_rng(seed)); s.TbA,s.TbB=TbA,TbB; s.parity=True; s.W=0.0
u3,_=steady('R3',r,TbA,TbB); s.lift(u3[0]-1,u3[5],u3[6])
s.step(dt,int(burn/dt))
s.W=0.0; nb=20; blk=Tm/nb; Js=[];nA=[];TA=[];TB=[]
for b in range(nb):
    W0=s.W
    for k in range(10):
        s.step(dt,int(blk/10/dt)); a,bb=s.temps(); TA.append(a); TB.append(bb); nA.append(1+s.eps())
    Js.append((s.W-W0)/blk/(N/2))
Js=np.array(Js)
out=dict(r=r,J=Js.mean(),dJ=Js.std(ddof=1)/np.sqrt(nb),nA=np.mean(nA),TA=np.mean(TA),TB=np.mean(TB))
json.dump(out,open(f'heat_r{r:g}_s{seed}.json','w'))
print(out,flush=True)
