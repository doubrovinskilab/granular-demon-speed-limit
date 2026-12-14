import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_HERE)
import json, glob, numpy as np, matplotlib, sys
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,_os.path.join(_ROOT,'certification'))
from heat_models import steady
plt.rcParams.update({'font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888',
                     'legend.fontsize':6,'axes.labelsize':7.5,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'axes.linewidth':0.7})
C1,C2,C3,CD,CL,CB='#888888','#257de0','#0e3d7e','#f47230','#00a37a','#00a37a'
OUT=_os.path.join(_ROOT,'figures','')
# ---------------- Fig 2: static certificate ----------------
cur=json.load(open(_os.path.join(_ROOT,'certification','curves.json'))); rs=np.array(cur['r']); R2=np.array(cur['R2']); R3=np.array(cur['R3'])
CK=json.load(open(_os.path.join(_ROOT,'certification','ck2_10_100_600.json')))
fig,a=plt.subplots(figsize=(3.4,1.75))
a.axhspan(0,0.12,color='#f2a600',alpha=0.10,lw=0); a.text(0.12,0.07,'hysteretic',fontsize=6,color='#9a6a00')
a.text(0.12,-0.45,'continuous',fontsize=6,color='#555')
a.axhline(0,color='#bbb',lw=0.7)
a.semilogx(rs,-np.ones_like(rs)/3,'-',color=C1,lw=1.3,label=r'$\mathcal{R}_1$ flux')
a.semilogx(rs,R2[:,1],'-',color=C2,lw=1.5,label=r'$\mathcal{R}_2$ temperature')
a.semilogx(rs,R3[:,1],'-',color=C3,lw=1.5,label=r'$\mathcal{R}_3$ shared fast grains')
for k,v in CK.items():
    q=v['quad']; a.errorbar(float(k),q['c2'],yerr=q['dc2'],fmt='o',color=CD,ms=3.5,capsize=1.5,lw=0.8,zorder=5,label=r'DSMC ($\mathcal{F}$)' if k=='10' else None)
a.plot([123.4],[0],'o',mfc='white',mec=C2,ms=4,zorder=6); a.annotate('tricritical',xy=(123.4,0),xytext=(25,0.065),fontsize=6,color=C2,arrowprops=dict(arrowstyle='-',color=C2,lw=0.6))
a.set_xlabel(r'window parameter $r=\nu\tau_b$',labelpad=1); a.set_ylabel(r'test function $c_2$',labelpad=1)
a.set_ylim(-0.5,0.12); a.set_xlim(0.1,1000)
a.legend(frameon=False,loc='lower right',ncol=2,handlelength=1.3,columnspacing=0.8)
fig.tight_layout(pad=0.2); fig.savefig(OUT+'fig2.pdf')
# ---------------- Fig 3: dynamics, 4 panels double column ----------------
D=json.load(open('decay_results.json')); r=np.array([d['r'] for d in D]); kd=2.381+5.202
M=json.load(open('exponent_models.json')); E=json.load(open('exponent_dsmc.json')); rr=np.array(M['r']); lr=np.log(rr)
H={}
for f in glob.glob('heat_r*_s1.json'):
    x=json.load(open(f)); H[x['r']]=x
rh=np.array(sorted(H)); dT=np.array([H[x]['TA']-H[x]['TB'] for x in rh]); J=np.array([H[x]['J'] for x in rh]); dJ=np.array([H[x]['dJ'] for x in rh])
rr2=np.logspace(-1,3,25); MM={m:[steady(m,x,1.5,1.1) for x in rr2] for m in ['R2','R3']}
fig,ax=plt.subplots(1,4,figsize=(7.0,1.85))
a=ax[0]
a.loglog(r,[1/d['R1'] for d in D],'-',color=C1,lw=1.3,label=r'$\mathcal{R}_1$ flux')
a.loglog(r,[1/d['R2'] for d in D],'-',color=C2,lw=1.4,label=r'$\mathcal{R}_2$ temperature')
a.loglog(r,[1/d['R1']*kd/(kd+2*x) for d,x in zip(D,r)],'-',color=CL,lw=1.0,label='Eq. (5)')
a.loglog(r,[1/d['R3'] for d in D],'-',color=C3,lw=1.4,label=r'$\mathcal{R}_3$ shared fast grains')
y=np.array([1/d['t_half'] for d in D]); dy=np.array([d['dt_half']/d['t_half']**2 for d in D])
a.errorbar(r,y,yerr=dy,fmt='o',color=CD,ms=3,capsize=1.2,lw=0.7,label=r'DSMC ($\mathcal{F}$)',zorder=5)
a.set_ylabel(r'relaxation speed $1/t_{1/2}$',labelpad=1); a.legend(frameon=False,loc='upper left',handlelength=1.3,borderaxespad=0.1)
b=ax[1]
b.axhspan(-0.1,0.5,color=CB,alpha=0.08,lw=0); b.axhline(0.5,color=CB,lw=0.7)
b.semilogx(rr,np.gradient(np.log(M['speed_R1']),lr),'-',color=C1,lw=1.3)
b.semilogx(rr,np.gradient(np.log(M['speed_R2']),lr),'-',color=C2,lw=1.4)
b.semilogx(rr,np.gradient(np.log(M['speed_R3']),lr),'-',color=C3,lw=1.4)
P=np.array(E['speed']); b.errorbar(P[:,0],P[:,1],yerr=P[:,2],fmt='o',color=CD,ms=3,capsize=1.2,lw=0.7,zorder=5)
b.semilogx(rr,np.gradient(np.log(M['G_R3']),lr),'-',color='#7fa3d6',lw=1.2)
Q=np.array(E['G']); b.errorbar(Q[:,0],Q[:,1],yerr=Q[:,2],fmt='s',mfc='white',color=CD,ms=3,capsize=1.2,lw=0.7,zorder=5)
b.text(800,0.40,'bounded',fontsize=6,color='#007a5c',ha='right')
b.set_ylabel(r'test function $s=\mathrm{d}\ln X/\mathrm{d}\ln r$',labelpad=1); b.set_ylim(-0.1,1.15)
c=ax[2]
c.semilogx(rr2,[u[1]-u[2] for u,J_ in MM['R2']],'-',color=C2,lw=1.4); c.semilogx(rr2,[u[5]-u[6] for u,J_ in MM['R3']],'-',color=C3,lw=1.4)
c.semilogx(rh,dT,'o',color=CD,ms=3); c.set_ylim(0,0.7); c.set_ylabel(r'temperature jump $T_A-T_B$',labelpad=1)
e=ax[3]
e.loglog(rr2,[J_/(u[1]-u[2]) for u,J_ in MM['R2']],'-',color=C2,lw=1.4); e.loglog(rr2,[J_/(u[5]-u[6]) for u,J_ in MM['R3']],'-',color=C3,lw=1.4)
e.errorbar(rh,J/dT,yerr=dJ/dT,fmt='s',mfc='white',color=CD,ms=3,capsize=1.2,lw=0.7); e.set_ylabel(r'conductance $G$',labelpad=1)
for i,x in enumerate(ax):
    x.set_xlabel(r'$r$',labelpad=0); x.set_xlim(0.08,1300)
    x.text(0.04 if i!=0 else 0.9,0.93 if i!=0 else 0.06,'(%s)'%'abcd'[i],transform=x.transAxes,fontsize=7.5,fontweight='bold')
fig.tight_layout(pad=0.2,w_pad=0.6); fig.savefig(OUT+'fig3.pdf')
print('ok')
