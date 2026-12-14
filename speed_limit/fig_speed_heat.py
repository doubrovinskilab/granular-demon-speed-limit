import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_HERE)
import json, glob, numpy as np, matplotlib, sys
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,_os.path.join(_ROOT,'certification'))
from heat_models import steady
from reduced import Pars
plt.rcParams.update({'font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888'})
C1,C2,C3,CD,CL='#888888','#257de0','#0e3d7e','#f47230','#00a37a'
OUT=_os.path.join(_ROOT,'figures','')
D=json.load(open('decay_results.json')); r=np.array([d['r'] for d in D])
kd=2.381+5.202*1.0
fig,a=plt.subplots(figsize=(5.4,4.0))
for k,c,l in [('R1',C1,r'$\mathcal{R}_1$ flux model'),('R2',C2,r'$\mathcal{R}_2$ temperature model'),('R3',C3,r'$\mathcal{R}_3$ extended model')]:
    a.loglog(r,[1/d[k] for d in D],'-',color=c,lw=2,label=l)
a.loglog(r,[1/d['R1']*kd/(kd+2*x) for d,x in zip(D,r)],'-',color=CL,lw=1.3,label=r'Lindemann estimate')
y=np.array([1/d['t_half'] for d in D]); dy=np.array([d['dt_half']/d['t_half']**2 for d in D])
a.errorbar(r,y,yerr=dy,fmt='o',color=CD,ms=6,capsize=3,label='particle simulation',zorder=5)
a.set_xlabel(r'window parameter $r=\nu\tau_b$'); a.set_ylabel(r'relaxation speed $1/t_{1/2}$')
a.legend(fontsize=8,frameon=False,loc='upper left')
fig.tight_layout(); fig.savefig(OUT+'fig_speed.pdf'); fig.savefig(OUT+'fig_speed.png',dpi=150)
H={}
for f in glob.glob('heat_r*_s1.json'):
    x=json.load(open(f)); H[x['r']]=x
rh=np.array(sorted(H)); dT=np.array([H[x]['TA']-H[x]['TB'] for x in rh]); J=np.array([H[x]['J'] for x in rh]); dJ=np.array([H[x]['dJ'] for x in rh])
rr=np.logspace(-1,3,25); M={m:[steady(m,x,1.5,1.1) for x in rr] for m in ['R2','R3']}
fig,ax=plt.subplots(1,3,figsize=(12,3.6))
b=ax[0]
b.semilogx(rr,[J_ for u,J_ in M['R2']],'-',color=C2,lw=2,label=r'$\mathcal{R}_2$'); b.semilogx(rr,[J_ for u,J_ in M['R3']],'-',color=C3,lw=2,label=r'$\mathcal{R}_3$')
b.errorbar(rh,J,yerr=dJ,fmt='o',color=CD,ms=6,capsize=3,label='simulation'); b.set_ylim(0,0.45)
b.set_xlabel(r'window parameter $r$'); b.set_ylabel(r'energy current $J$ (A$\to$B)'); b.set_title('Heat current: bounded in every model',fontsize=9.5,loc='left'); b.legend(fontsize=8,frameon=False,loc='upper left')
c=ax[1]
c.semilogx(rr,[u[1]-u[2] for u,J_ in M['R2']],'-',color=C2,lw=2); c.semilogx(rr,[u[5]-u[6] for u,J_ in M['R3']],'-',color=C3,lw=2)
c.semilogx(rh,dT,'o',color=CD,ms=6); c.set_ylim(0,0.7)
c.set_xlabel(r'window parameter $r$'); c.set_ylabel(r'temperature jump $T_A-T_B$'); c.set_title('Temperature jump across the window',fontsize=9.5,loc='left')
e=ax[2]
e.loglog(rr,[J_/(u[1]-u[2]) for u,J_ in M['R2']],'-',color=C2,lw=2); e.loglog(rr,[J_/(u[5]-u[6]) for u,J_ in M['R3']],'-',color=C3,lw=2)
e.errorbar(rh,J/dT,yerr=dJ/dT,fmt='o',color=CD,ms=6,capsize=3)
e.set_xlabel(r'window parameter $r$'); e.set_ylabel(r'conductance $G=J/(T_A-T_B)$'); e.set_title('Window conductance',fontsize=9.5,loc='left')
fig.tight_layout(); fig.savefig(OUT+'fig_heat.pdf'); fig.savefig(OUT+'fig_heat.png',dpi=150)
for d,x in zip(D,r): print(x, 'Lindemann 1/t', round(1/d['R1']*kd/(kd+2*x),3))
for x in rh: print(x, 'R2,R3 at this r', [ (round(J_,3), round(u[1]-u[2],3)) for u,J_ in [steady('R2',x,1.5,1.1)]], [(round(J_,3), round(u[5]-u[6],3)) for u,J_ in [steady('R3',x,1.5,1.1)]])
