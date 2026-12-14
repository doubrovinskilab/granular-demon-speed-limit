from reduced3 import *
from reduced import criticality_R2
print("   r  | temperature model R2  | extended R3c (Maxwell tail) | extended R3c (measured tail) | DSMC")
dsmc={10:"onset ~0.77, continuous",600:"onset ~0.65-0.67, continuous"}
for r in [0.1,1,10,30,100,300,600,1000]:
    p=Pars(r=r)
    T2,c2=criticality_R2(p)[:2]; T3,c3=criticality3c(p,False); T4,c4=criticality3c(p,True)
    print(f"{r:6} | Tc={T2:.3f} c2={c2:+.3f}  | Tc={T3:.3f} c2={c3:+.3f}      | Tc={T4:.3f} c2={c4:+.3f}       | {dsmc.get(r,'')}")
