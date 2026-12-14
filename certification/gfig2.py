import json, glob, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from reduced import *
from reduced3 import *
from gfig import flux_branch, dsmc_zeros
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9c9c9c','xtick.color':'#555','ytick.color':'#555'})
GREY,BLUE,ORANGE,GREEN='#555','#9fc5f0','#f47230','#1b64be'
fig,axs=plt.subplots(1,3,figsize=(13,4.3))
A=axs[0]
rs=np.logspace(-1,3,25)
T2=[criticality_R2(Pars(r=r))[0] for r in rs]; T3=[onset3c(Pars(r=r),True) for r in rs]
A.semilogx(rs,np.ones_like(rs),'--',color=GREY,lw=1.5,label='flux model')
A.semilogx(rs,T2,color=BLUE,lw=2,label='temperature model')
A.semilogx(rs,T3,color=GREEN,lw=2.2,label='extended model (this work)')
A.errorbar([10,600],[0.77,0.66],yerr=[0.01,0.015],fmt='o',color=ORANGE,ms=7,capsize=3,label='particle simulation (DSMC)')
A.axvspan(123,1000,color='#f6d5c4',alpha=0.5,lw=0); A.text(140,0.42,'temperature model\npredicts hysteresis\n(not seen in DSMC)',fontsize=8,color='#a04a1d')
A.set_xlabel('exchange / bath rate  $r$'); A.set_ylabel('onset of clustering  $T_c$'); A.set_ylim(0.3,1.05)
A.set_title('Onset along the homotopy',fontsize=10,loc='left')
for ax,r,files in [(axs[1],10,['diag_r10.json']),(axs[2],600,sorted(glob.glob('diag_r600*.json')))]:
    p=Pars(r=r); eps=np.linspace(0.005,0.8,80)
    Tc2,_=onset_R2(p); br=branch_R2(p,eps,Tc2); i=np.nanargmax(br[:,1])
    if br[i,0]>0.02:
        ax.plot(br[i:,1],br[i:,0],color=BLUE,lw=2); ax.plot(br[:i+1,1],br[:i+1,0],color=BLUE,lw=2,ls=':')
    else: ax.plot(br[:,1],br[:,0],color=BLUE,lw=2)
    ax.plot(flux_branch(p,eps),eps,'--',color=GREY,lw=1.5)
    Tc3=onset3c(p,True); b3=branch3c(p,True,eps,Tc3); ax.plot(b3[:,1],b3[:,0],color=GREEN,lw=2.2)
    Z=dsmc_zeros([f for f in files if json.load(open(f))['r']==r])
    ax.errorbar(Z[:,0],Z[:,1],yerr=Z[:,2],fmt='o',color=ORANGE,ms=6,capsize=3)
    ax.set_xlabel('bath temperature $T_b$'); ax.set_ylabel('clustering $\\varepsilon=(N_A-N_B)/N$'); ax.set_ylim(-0.03,0.85); ax.set_xlim(0.33,1.03)
    ax.set_title(f'Clustered state, $r={r}$',fontsize=10,loc='left')
h,l=A.get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=9,loc='lower center',ncol=4,bbox_to_anchor=(0.5,0.0))
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig('granular_report.png',dpi=150)
