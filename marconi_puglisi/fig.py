import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
C=['#257de0','#f47230','#00b894','#f2a600']
fig,ax=plt.subplots(1,2,figsize=(10,4))
a=ax[0]
up=np.loadtxt('up_100.txt'); dn=np.loadtxt('dn_100.txt')
a.plot(up[:,0],up[:,2],'-o',ms=4,lw=1.5,color=C[0],label='sweep up (from clustered)')
a.plot(dn[:,0],dn[:,2],'-s',ms=4,lw=1.5,color=C[1],label='sweep down (from symmetric)')
L=[(float(T),np.abs(np.loadtxt('long_%s.txt'%T)[200:,1]).mean()) for T in ['2.0','2.1','2.2','2.3','2.4']]
L=np.array(L); a.plot(L[:,0],L[:,1],'D',ms=7,color='#222',mfc='white',label='stationary, t = 3000')
br=np.load('mf_branch.npy'); a.plot(br[:,1],br[:,0],'-',color='#888',lw=1.8,label='mean field (continuous)')
a.plot([2.26,3],[0,0],'-',color='#888',lw=1.8); a.plot([1.5,2.26],[0,0],':',color='#888',lw=1.8)
a.axvspan(2.0,2.25,color='#f2a600',alpha=0.12,lw=0); a.text(2.27,0.6,'width of reported\nloop (~10% of $T_{cr}$)',fontsize=8,color='#7a5600',va='top')
a.set_xlabel('bath temperature $T_b$'); a.set_ylabel(r'cluster order $\langle|\varepsilon|\rangle$'); a.set_ylim(0,0.95)
a.set_title('Up and down sweeps agree: no loop',fontsize=10,loc='left'); a.legend(fontsize=8,frameon=False,loc='lower left'); a.set_xlim(1.5,3.0)
b=ax[1]
for k,T in enumerate(['2.0','2.1','2.2','2.3']):
    d=np.loadtxt('burst_%s.txt'%T); s=np.sign(d[:,1]+1e-12); e1=d[:,1]*s; dr=(d[:,3]*s-e1)/2
    bins=np.array([0,0.04,0.08,0.12,0.16,0.2,0.25,0.3,0.4,0.5]); x=[];y=[];er=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        m=(e1>=lo)&(e1<hi)
        if m.sum()>20: x.append(e1[m].mean()); y.append(dr[m].mean()); er.append(dr[m].std()/np.sqrt(m.sum()))
    b.errorbar(x,y,er,fmt='-o',ms=4,lw=1.5,capsize=2,color=C[k],label='$T_b$ = '+T)
b.axhline(0,color='#999',lw=0.8)
b.set_xlabel(r'$|\varepsilon|$'); b.set_ylabel(r'coarse drift $d|\varepsilon|/dt$')
b.set_title('Burst drifts: no stable symmetric state\ncoexisting with a cluster',fontsize=10,loc='left'); b.legend(fontsize=8,frameon=False)
fig.text(0.01,0.01,'DSMC with Marconi–Puglisi rules: N = 1000, α = 0.7, $T_s$ = 1, V = 100, τ_b = 1, τ_s = 0.5. Bursts: 150 replicas per start, drift from t = 1 to 3.',fontsize=7.5,color='#555')
plt.tight_layout(rect=(0,0.04,1,1)); plt.savefig('Marconi-Puglisi rerun.png',dpi=160)
