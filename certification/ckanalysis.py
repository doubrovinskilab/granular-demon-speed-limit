import json, numpy as np, sys
from scipy.optimize import brentq, least_squares
from reduced import *; from reduced3 import *
src=open('gfig.py').read(); exec(src[src.index('def flux_branch'):src.index('fig,axs')])
def fits(e,T,w=None):
    x=e**2
    p1,c1=np.polyfit(x,T,1,w=w,cov='unscaled' if w is not None else False) if w is not None else (np.polyfit(x,T,1),None)
    p2,c2=np.polyfit(x,T,2,w=w,cov='unscaled' if w is not None else False) if w is not None else (np.polyfit(x,T,2),None)
    return p1,c1,p2,c2
def globalfit(d,emax=0.66):
    P=np.array([(row['Tb'],e,s,se) for row in d['res'] for e,s,se in zip(row['em'],row['sm'],row['se']) if e<=emax])
    Tb,e,D,s=P.T
    f=lambda q:(q[0]*(Tb-q[1])*e+q[2]*e**3+q[3]*e**5-D)/s
    res=least_squares(f,[-0.5,0.7,-0.1,0]); dof=len(D)-4; chi=(res.fun**2).sum()/dof
    cov=np.linalg.inv(res.jac.T@res.jac)*max(1,chi); err=np.sqrt(np.diag(cov))
    a,Tc,g3,g5=res.x; c2=g3/abs(a); dc2=abs(c2)*np.hypot(err[2]/g3,err[0]/a)
    return dict(Tc=Tc,dTc=err[1],g3=g3,dg3=err[2],c2=c2,dc2=dc2,chi=chi,n=len(D))
out={}
for r in [int(x) for x in sys.argv[1:]]:
    d=json.load(open(f'diag2_r{r}.json')); Z=dsmc_zeros([f'diag2_r{r}.json']); Z=Z[Z[:,1]>0]
    e,T,de=Z[:,1],Z[:,0],Z[:,2]; w=1/(2*e*de)
    # errors are in eps (x), not in Tb: bootstrap by resampling eps within its error
    p1=np.polyfit(e**2,T,1); p2=np.polyfit(e**2,T,2); rng=np.random.default_rng(1); B1=[];B2=[]
    for _ in range(4000):
        eb=e+rng.standard_normal(len(e))*de; B1.append(np.polyfit(eb**2,T,1)); B2.append(np.polyfit(eb**2,T,2))
    s1=np.std(B1,0); s2=np.std(B2,0)
    G=globalfit(d)
    lo,hi=e.min(),e.max(); ee=np.linspace(lo,hi,30); p=Pars(r=r)
    mods={}
    Tc2,_=onset_R2(p); b2=branch_R2(p,ee,Tc2)[:,1]
    Tc3=onset3c(p,True); b3=branch3c(p,True,ee,Tc3)[:,1]
    b1=flux_branch(p,ee)
    for name,b,Tc0,c0 in [('R1',b1,1.0,-1/3),('R2',b2,Tc2,criticality_R2(p)[1]),('R3',b3,Tc3,criticality3c(p,True)[1])]:
        ok=~np.isnan(b); q1=np.polyfit(ee[ok]**2,b[ok],1); q2=np.polyfit(ee[ok]**2,b[ok],2)
        mods[name]=dict(Tc=Tc0,c2_small=c0,c2_eff=q1[0],c2_quad=q2[1],c4_quad=q2[0])
    out[r]=dict(npts=len(Z),erange=[lo,hi],eff=dict(c2=p1[0],dc2=s1[0],Tc=p1[1],dTc=s1[1]),
                quad=dict(c2=p2[1],dc2=s2[1],c4=p2[0],dc4=s2[0],Tc=p2[2],dTc=s2[2]),glob=G,models=mods)
    print(f"r={r}: {len(Z)} branch points, eps in [{lo:.2f},{hi:.2f}]")
    print(f"  F eff  c2={p1[0]:+.3f}±{s1[0]:.3f} Tc={p1[1]:.3f}±{s1[1]:.3f}")
    print(f"  F quad c2={p2[1]:+.3f}±{s2[1]:.3f} c4={p2[0]:+.3f}±{s2[0]:.3f} Tc={p2[2]:.3f}±{s2[2]:.3f}")
    print(f"  F glob g3={G['g3']:+.3f}±{G['dg3']:.3f} c2={G['c2']:+.3f}±{G['dc2']:.3f} Tc={G['Tc']:.3f}±{G['dTc']:.3f} chi2/dof={G['chi']:.2f}")
    for k,v in mods.items(): print(f"  {k}: Tc={v['Tc']:.3f} c2_small={v['c2_small']:+.3f} c2_eff={v['c2_eff']:+.3f} c2_quad={v['c2_quad']:+.3f}")
json.dump(out,open('ck2_'+'_'.join(sys.argv[1:])+'.json','w'),default=float)
