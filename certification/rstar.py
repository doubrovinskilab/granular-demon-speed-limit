from reduced import *
c2=lambda r: criticality_R2(Pars(r=r))[1]
lo,hi=100,300
for _ in range(25):
    mid=np.sqrt(lo*hi)
    if c2(mid)<0: lo=mid
    else: hi=mid
print("r* (Maxwell, alpha=0.5, kappa=1) =",np.sqrt(lo*hi))
for r in [10,1000]:
    Tc,c,ev,br=criticality_R2(Pars(r=r)); print(r,Tc,c, sorted(ev.real))
