import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_HERE)
import json, glob, re, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from reduced import *; from reduced3 import *
from scipy.integrate import solve_ivp
src=open('gfig.py').read(); exec(src[src.index('def flux_branch'):src.index('fig,axs')])
exec(open('c2fit.py').read().split("if __name__")[0])
plt.rcParams.update({'font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888','xtick.color':'#444','ytick.color':'#444'})
C2,C3,CF,CD,GR='#257de0','#0e3d7e','#888888','#f47230','#555'
OUT=_os.path.join(_ROOT,'figures','')
files=lambda r: [f'diag2_r{r}.json']
cur=json.load(open('curves.json')); rs=np.array(cur['r'])
R2=np.array(cur['R2']); R3=np.array(cur['R3']); R3m=np.array(cur['R3m'])
CK=json.load(open('ck2_10_100_600.json'))
ck={}
for r in [10,100,600]:
    q=CK[str(r)]['quad']; ck[r]=([q['c2'],q['Tc']],[q['dc2'],q['dTc']],None)
import os
ONLY=os.environ.get('ONLY','')
if ONLY!='drift':
  pass
# ---------- Figure: test function along the homotopy ----------
fig,ax=plt.subplots(1,2,figsize=(10.5,3.9))
a=ax[0]
a.axhline(0,color='#bbb',lw=1)
a.semilogx(rs,-np.ones_like(rs)/3,'-',color=CF,lw=1.6,label=r'$\mathcal{R}_1$ flux model')
a.semilogx(rs,R2[:,1],color=C2,lw=2,label=r'$\mathcal{R}_2$ temperature model')
a.semilogx(rs,R3[:,1],color=C3,lw=2.2,label=r'$\mathcal{R}_3$ extended model')
for r in ck:
    c,s,Z=ck[r]; a.errorbar(r,c[0],yerr=s[0],fmt='o',color=CD,ms=6,capsize=3,zorder=5,label='full model (DSMC checkpoints)' if r==10 else None)
a.axvline(123.4,color=C2,ls=':',lw=1); a.text(140,0.03,'tricritical\npoint of $\\mathcal{R}_2$',fontsize=8,color=C2)
a.set_xlabel(r'homotopy parameter $r=\nu\tau_b$'); a.set_ylabel(r'test function $c_2$')
a.set_title(r'Criticality: $c_2<0$ continuous, $c_2>0$ hysteretic',fontsize=9.5,loc='left')
a.set_ylim(-0.48,0.12); a.legend(fontsize=7.8,frameon=False,loc='upper left')
b=ax[1]
b.semilogx(rs,np.ones_like(rs),'-',color=CF,lw=1.6)
b.semilogx(rs,R2[:,0],color=C2,lw=2); b.semilogx(rs,R3[:,0],color=C3,lw=2.2)
for r in ck:
    c,s,Z=ck[r]; b.errorbar(r,c[1],yerr=s[1],fmt='o',color=CD,ms=6,capsize=3,zorder=5)
b.set_xlabel(r'homotopy parameter $r=\nu\tau_b$'); b.set_ylabel(r'onset $T_c$')
b.set_title('Onset of clustering',fontsize=9.5,loc='left'); b.set_ylim(0.3,1.05)
fig.tight_layout(); fig.savefig(OUT+'fig_testfunction.pdf'); fig.savefig(OUT+'fig_testfunction.png',dpi=150)
# ---------- Figure: bifurcation diagrams at checkpoints ----------
fig,ax=plt.subplots(1,3,figsize=(12,5.0),sharey=True)
from matplotlib.lines import Line2D
for a,r in zip(ax,[10,100,600]):
    p=Pars(r=r); eps=np.linspace(0.005,0.8,90)
    Tc2,_=onset_R2(p); br=branch_R2(p,eps,Tc2); i=np.nanargmax(br[:,1])
    Tc3=onset3c(p,True); b3=branch3c(p,True,eps,Tc3); b3=b3[~np.isnan(b3[:,1])]
    fb=flux_branch(p,eps); Tc1=1.0
    # clustered branches: solid = stable, dotted = unstable
    a.plot(fb,eps,'-',color=CF,lw=1.6)
    if br[i,0]>0.02:
        a.plot(br[i:,1],br[i:,0],'-',color=C2,lw=2); a.plot(br[:i+1,1],br[:i+1,0],':',color=C2,lw=2)
    else: a.plot(br[:,1],br[:,0],'-',color=C2,lw=2)
    a.plot(b3[:,1],b3[:,0],'-',color=C3,lw=2.2)
    # symmetric state eps=0 of each model, drawn in thin offset lanes: solid above onset (stable), dotted below (unstable)
    for Tc,col,off in [(Tc1,CF,0.0),(Tc2,C2,-0.018),(Tc3,C3,-0.036)]:
        a.plot([Tc,1.03],[off,off],'-',color=col,lw=1.6); a.plot([0.33,Tc],[off,off],':',color=col,lw=1.6)
        a.plot([Tc],[off],'o',color=col,ms=4)
    Z=dsmc_zeros(files(r)); a.errorbar(Z[:,0],Z[:,1],yerr=Z[:,2],fmt='o',color=CD,ms=5,capsize=2.5,zorder=6)
    a.set_xlabel(r'bath temperature $T_b$'); a.set_title(f'$r={r}$',fontsize=10,loc='left'); a.set_xlim(0.33,1.03); a.set_ylim(-0.06,1.3); a.set_yticks([0,0.2,0.4,0.6,0.8])
ax[0].set_ylabel(r'clustering $\varepsilon^*$')
# ---- inset: zoom on the hysteretic branch of R2 at r=600 ----
a=ax[2]; p=Pars(r=600); Tc2,_=onset_R2(p)
ez=np.linspace(0.002,0.8,400); bz=branch_R2(p,ez,Tc2); iz=np.nanargmax(bz[:,1]); Tf,ef=bz[iz,1],bz[iz,0]
ins=a.inset_axes([0.13,0.66,0.60,0.31])
ins.axvspan(Tc2,Tf,color='#f2a600',alpha=0.18,lw=0)
ins.plot([Tc2,0.396],[0,0],'-',color=C2,lw=2); ins.plot([0.374,Tc2],[0,0],':',color=C2,lw=2)
ins.plot(bz[:iz+1,1],bz[:iz+1,0],':',color=C2,lw=2); ins.plot(bz[iz:,1],bz[iz:,0],'-',color=C2,lw=2)
ins.plot([Tc2],[0],'o',color=C2,ms=4); ins.plot([Tf],[ef],'o',color=C2,ms=4)
ins.annotate('',xy=(Tc2,0.74),xytext=(Tc2,0.04),arrowprops=dict(arrowstyle='->',color='#b07800',lw=1.2))
ins.annotate('',xy=(Tf,0.03),xytext=(Tf,ef-0.03),arrowprops=dict(arrowstyle='->',color='#b07800',lw=1.2))
ins.text((Tc2+Tf)/2,0.86,'hysteresis of $\\mathcal{R}_2$',ha='center',fontsize=7.5,color='#7a5600')
ins.set_xlim(0.374,0.396); ins.set_ylim(-0.04,0.95); ins.tick_params(labelsize=7)
ins.set_xticks([0.375,0.385,0.395]); ins.set_yticks([0,0.4,0.8])
ins.set_ylabel(r'$\varepsilon^*$',fontsize=7.5,labelpad=1)
for sp in ins.spines.values(): sp.set_edgecolor('#999')
ind=a.indicate_inset_zoom(ins,edgecolor='#999')
for c_ in ind.connectors: c_.set_visible(False)
a.annotate('',xy=(0.43,0.86),xytext=(0.39,0.97),arrowprops=dict(arrowstyle='->',color='#999',lw=1))
print('R2 r=600: Tc',Tc2,'fold',Tf,ef)
h=[Line2D([],[],color=CF,lw=1.6),Line2D([],[],color=C2,lw=2),Line2D([],[],color=C3,lw=2.2),
   Line2D([],[],color=CD,marker='o',ls='none',ms=5),Line2D([],[],color='k',lw=1.6),Line2D([],[],color='k',lw=1.6,ls=':')]
l=[r'$\mathcal{R}_1$ flux',r'$\mathcal{R}_2$ temperature',r'$\mathcal{R}_3$ extended','DSMC stable state','solid: stable','dotted: unstable']
fig.legend(h,l,frameon=False,fontsize=8.5,loc='lower center',ncol=6)
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig(OUT+'fig_branches.pdf'); fig.savefig(OUT+'fig_branches.png',dpi=150)
# ---------- Figure: drift maps at r=600 ----------
TIMES=[1.0,1.5,2.0,2.5,3.0]
def clamped_drift(rhs,u0,Tb,p,*extra):
    # relax all variables except n_A at fixed n_A, then evaluate d eps/dt = d n_A/dt
    f=lambda t,u: np.concatenate([[0.0],rhs(u,Tb,p,*extra)[1:]])
    sol=solve_ivp(f,(0,5),u0,method='LSODA',rtol=1e-9,atol=1e-11)
    u=sol.y[:,-1]; return u[0]-1, rhs(u,Tb,p,*extra)[0]
def r2_drift(p,Tb,e0):
    T0=sym_state(Tb,p)[1]; return clamped_drift(rhs_R2,[1+e0,T0,T0],Tb,p)
def r3_drift(p,Tb,e0):
    T0=sym_state(Tb,p)[1]; nA=1+e0; nB=1-e0; h=lambda n: n*fhot(T0,p,True)
    return clamped_drift(rhs_R3c,[nA,h(nA),h(nB),h(nA)*T0,h(nB)*T0,T0,T0],Tb,p,True)
D2=json.load(open('diag2_r600.json'))['res']
show=[0.55,0.60,0.63,0.66]
fig,ax=plt.subplots(1,4,figsize=(12.5,3.3),sharey=True); p=Pars(r=600)
for a,Tb in zip(ax,show):
    d=[x for x in D2 if abs(x['Tb']-Tb)<1e-9][0]; a.axhline(0,color='#bbb',lw=1)
    a.errorbar(d['em'],d['sm'],yerr=d['se'],fmt='o-',color=CD,ms=4,capsize=2,lw=1.2,label=r'$\mathcal{F}$ (DSMC)')
    amps=np.linspace(0.02,0.75,25)
    d2=r2_drift(p,Tb,0.3)[1]; a.text(0.03,-0.040,r'$\mathcal{R}_2$: $D=%+.2f$ at $\varepsilon=0.3$'%d2+'\n(off scale, all $\\varepsilon$ negative)',color=C2,fontsize=7.8)
    R=np.array([r3_drift(p,Tb,e0) for e0 in amps]); a.plot(R[:,0],R[:,1],'-',color=C3,lw=2,label=r'$\mathcal{R}_3$')
    a.set_title(f'$r=600$, $T_b={Tb:.2f}$',fontsize=9.5,loc='left'); a.set_xlabel(r'$\varepsilon$'); a.set_ylim(-0.045,0.03); a.set_xlim(0,0.78)
ax[0].set_ylabel(r'coarse drift $D=\mathrm{d}\varepsilon/\mathrm{d}t$'); ax[1].legend(*ax[0].get_legend_handles_labels(),fontsize=8,frameon=False,loc='upper right')
fig.tight_layout(); fig.savefig(OUT+'fig_driftmaps.pdf'); fig.savefig(OUT+'fig_driftmaps.png',dpi=150)
