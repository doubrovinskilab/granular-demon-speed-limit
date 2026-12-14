import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_HERE)
import json, numpy as np, sys
sys.path.insert(0,_os.path.join(_ROOT,'certification'))
from decay import model_half
from heat_models import steady
rr=np.logspace(-1,3,33)
out=dict(r=rr.tolist())
Tmax=lambda r: 3*max(4,25/max(r,0.1))
for m in ['R1','R2','R3']:
    out['speed_'+m]=[1/model_half(m,r,Tmax(r)*3) for r in rr]
for m in ['R2','R3']:
    G=[]
    for r in rr:
        u,J=steady(m,r,1.5,1.1); dT=(u[1]-u[2]) if m=='R2' else (u[5]-u[6]); G.append(J/dT)
    out['G_'+m]=G
json.dump(out,open('exponent_models.json','w'))
lr=np.log(rr)
for k in [k for k in out if k!='r']:
    s=np.gradient(np.log(out[k]),lr); print(k,' exponent at r=1,10,100,1000:',np.round(np.interp(np.log([1,10,100,1000]),lr,s),3))
# DSMC local exponents with bootstrap
D=json.load(open('decay_results.json')); r=np.array([d['r'] for d in D]); y=np.array([1/d['t_half'] for d in D]); dy=np.array([d['dt_half']/d['t_half']**2 for d in D])
rng=np.random.default_rng(0); res=[]
for i in range(len(r)-1):
    s0=np.log(y[i+1]/y[i])/np.log(r[i+1]/r[i])
    b=[np.log((y[i+1]+dy[i+1]*rng.standard_normal())/(y[i]+dy[i]*rng.standard_normal()))/np.log(r[i+1]/r[i]) for _ in range(4000)]
    res.append((np.sqrt(r[i]*r[i+1]),s0,np.std(b))); print('DSMC speed exponent between',r[i],r[i+1],':',round(s0,3),'±',round(np.std(b),3))
import glob
H={json.load(open(f))['r']:json.load(open(f)) for f in glob.glob('heat_r*_s1.json')}; rh=np.array(sorted(H))
G=np.array([H[x]['J']/(H[x]['TA']-H[x]['TB']) for x in rh]); dG=np.array([H[x]['dJ']/(H[x]['TA']-H[x]['TB']) for x in rh])
resG=[]
for i in range(len(rh)-1):
    s0=np.log(G[i+1]/G[i])/np.log(rh[i+1]/rh[i]); b=[np.log((G[i+1]+dG[i+1]*rng.standard_normal())/(G[i]+dG[i]*rng.standard_normal()))/np.log(rh[i+1]/rh[i]) for _ in range(4000)]
    resG.append((np.sqrt(rh[i]*rh[i+1]),s0,np.std(b))); print('DSMC conductance exponent between',rh[i],rh[i+1],':',round(s0,3),'±',round(np.std(b),3))
json.dump(dict(speed=res,G=resG),open('exponent_dsmc.json','w'))
