import json, glob, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from reduced import *
from scipy.optimize import brentq
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9c9c9c','xtick.color':'#555','ytick.color':'#555'})
GREY,BLUE,ORANGE='#555','#257de0','#f47230'

def flux_branch(p, eps):
    out=[]
    for e in eps:
        f=lambda Tb: F_flux(1-e,Tb,p)-F_flux(1+e,Tb,p)
        try: out.append(brentq(f,0.05,p.Es*p.kappa-1e-9))
        except ValueError: out.append(np.nan)
    return np.array(out)

def dsmc_zeros(files):
    pts=[]
    for f in files:
        d=json.load(open(f))
        for row in d['res']:
            em=np.array(row['em']); sm=np.array(row['sm']); se=np.array(row['se'])
            found=False
            for i in range(len(em)-1):
                if sm[i]>0 and sm[i+1]<=0:   # stable branch crossing
                    z=em[i]+(em[i+1]-em[i])*sm[i]/(sm[i]-sm[i+1])
                    dz=(em[i+1]-em[i])*np.hypot(se[i],se[i+1])/abs(sm[i]-sm[i+1])
                    pts.append((row['Tb'],z,dz)); found=True
            if not found and np.all(sm[1:]<0) and abs(sm[0])<2*se[0]:
                pts.append((row['Tb'],0.0,0.0))
            elif not found and np.all(sm<0):
                pts.append((row['Tb'],0.0,0.0))
    return np.array(sorted(pts))

fig,axs=plt.subplots(1,3,figsize=(13,4.1))
# A: criticality of the temperature model along r, onsets
rs=np.logspace(-1,3,40)
c2=[];Tc=[]
for r in rs:
    a,b,_,_=criticality_R2(Pars(r=r)); Tc.append(a); c2.append(b)
A=axs[0]
A.axhline(0,color='#bbb',lw=1)
A.semilogx(rs,c2,color=BLUE,lw=2,label='temperature model: $c_2$')
A.axvline(123.4,color=ORANGE,ls='--',lw=1.2); A.text(110,-0.12,'$r^*\\approx123$\n(tricritical)',color=ORANGE,fontsize=8.5,ha='right')
A.text(0.12,0.012,'$c_2>0$: hysteretic;  $c_2<0$: continuous\nflux model: continuous for every $r$',fontsize=8.5,color=GREY)
A.set_xlabel('exchange / bath rate  $r=\\nu_s\\tau_b$'); A.set_ylabel('$c_2$ in  $T_b-T_c\\approx c_2\\,\\varepsilon^2$')
A.set_title('Reduced models: criticality along the homotopy',fontsize=10,loc='left')
for ax,r,files,title in [(axs[1],10,['diag_r10.json'],'$r=10$: both models supercritical'),
                         (axs[2],600,sorted(glob.glob('diag_r600*.json')),'$r=600$: temperature model fails')]:
    p=Pars(r=r); Tc2,_=onset_R2(p)
    eps=np.linspace(0.005,0.8,80)
    br=branch_R2(p,eps,Tc2)
    i=np.nanargmax(br[:,1])
    if br[i,0]>0.02:
        ax.plot(br[i:,1],br[i:,0],color=BLUE,lw=2,label='temperature model (stable)')
        ax.plot(br[:i+1,1],br[:i+1,0],color=BLUE,lw=2,ls=':',label='temperature model (unstable)')
    else:
        ax.plot(br[:,1],br[:,0],color=BLUE,lw=2,label='temperature model (stable)')
    fb=flux_branch(p,eps); ax.plot(fb,eps,color=GREY,lw=1.5,ls='--',label='flux model')
    Z=dsmc_zeros([f for f in files if json.load(open(f))['r']==r])
    ax.errorbar(Z[:,0],Z[:,1],yerr=Z[:,2],fmt='o',color=ORANGE,ms=6,capsize=3,label='DSMC (stable state, from bursts)')
    ax.set_xlabel('bath temperature $T_b$'); ax.set_ylabel('clustering $\\varepsilon=(N_A-N_B)/N$')
    ax.set_title(title,fontsize=10,loc='left'); ax.set_ylim(-0.03,0.85)
    ax.set_xlim(min(np.nanmin(br[:,1]),Z[:,0].min())-0.03,1.03)
h,l=axs[2].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=8.5,loc='lower center',ncol=4,bbox_to_anchor=(0.62,0.0))
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig('granular_cert.png',dpi=150)
print(dsmc_zeros(['diag_r10.json'])); print(dsmc_zeros(sorted(glob.glob('diag_r600*.json'))))
