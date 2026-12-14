import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_HERE)
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888'})
C1,C2,C3,CD='#888888','#257de0','#0e3d7e','#f47230'
M=json.load(open('exponent_models.json')); E=json.load(open('exponent_dsmc.json')); rr=np.array(M['r']); lr=np.log(rr)
fig,ax=plt.subplots(1,2,figsize=(10.5,3.8),sharey=True)
for a,key,dk,title in [(ax[0],'speed','speed','relaxation speed $1/t_{1/2}$'),(ax[1],'G','G','window conductance $G$')]:
    a.axhspan(-0.1,0.5,color='#00a37a',alpha=0.07,lw=0); a.axhline(0.5,color='#00a37a',lw=1)
    a.text(1000,0.44,'sublinear (bounded exchange)',color='#007a5c',fontsize=8,ha='right')
    if key=='speed': a.semilogx(rr,np.gradient(np.log(M['speed_R1']),lr),'-',color=C1,lw=2,label=r'$\mathcal{R}_1$ flux')
    a.semilogx(rr,np.gradient(np.log(M[key+'_R2']),lr),'-',color=C2,lw=2,label=r'$\mathcal{R}_2$ temperature')
    a.semilogx(rr,np.gradient(np.log(M[key+'_R3']),lr),'-',color=C3,lw=2.2,label=r'$\mathcal{R}_3$ extended')
    P=np.array(E[dk]); a.errorbar(P[:,0],P[:,1],yerr=P[:,2],fmt='o',color=CD,ms=6,capsize=3,label='particle simulation',zorder=5)
    a.set_xlabel(r'window parameter $r=\nu\tau_b$'); a.set_title('Scaling exponent of '+title,fontsize=9.5,loc='left'); a.set_ylim(-0.1,1.2)
ax[0].set_ylabel(r'test function $s=\mathrm{d}\ln(\cdot)/\mathrm{d}\ln r$'); ax[0].legend(fontsize=8,frameon=False,loc='lower left')
fig.tight_layout(); fig.savefig(_os.path.join(_ROOT,'figures','fig_exponent.pdf')); fig.savefig(_os.path.join(_ROOT,'figures','fig_exponent.png'),dpi=150)
