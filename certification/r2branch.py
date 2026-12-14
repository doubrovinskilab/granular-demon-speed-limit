from reduced import *
for r in [300,600,1000]:
    p=Pars(r=r); Tc,ev=onset_R2(p)
    br=branch_R2(p,np.linspace(0.01,0.9,90),Tc)
    i=np.nanargmax(br[:,1])
    print(f"r={r}: Tc={Tc:.4f}, fold Tb={br[i,1]:.4f} at eps={br[i,0]:.2f}; Tb at eps=0.5: {np.interp(0.5,br[:,0],br[:,1]):.4f}")
