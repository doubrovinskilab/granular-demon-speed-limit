import json,glob,numpy as np
src=open('gfig.py').read(); exec(src[src.index('def dsmc_zeros'):src.index('fig,axs')])
def c2fit(files):
    Z=dsmc_zeros(files); Z=Z[Z[:,1]>0]
    x=Z[:,1]**2; y=Z[:,0]; sx=2*Z[:,1]*Z[:,2]
    # weighted fit Tb = Tc + c2 eps^2; errors in x propagated via bootstrap
    rng=np.random.default_rng(0); B=[]
    for _ in range(4000):
        xb=(Z[:,1]+rng.standard_normal(len(Z))*Z[:,2])**2
        B.append(np.polyfit(xb,y,1))
    B=np.array(B); c=np.polyfit(x,y,1)
    return Z,c,B.std(0)
if __name__=='__main__':
    for r,fs in [(10,sorted(glob.glob('diag_r10*.json'))),(600,sorted(glob.glob('diag_r600*.json'))),(100,sorted(glob.glob('diag_r100_*.json')))]:
        if not fs: continue
        Z,c,s=c2fit(fs); print(f'r={r}: c2_F={c[0]:+.3f}±{s[0]:.3f}, Tc_F={c[1]:.3f}±{s[1]:.3f}  from {len(Z)} branch points', Z.round(3).tolist())
