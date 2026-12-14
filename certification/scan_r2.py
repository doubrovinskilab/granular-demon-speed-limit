from reduced import *
for beta in [0.0,0.5]:
    print("beta =",beta)
    for r in [0.01,0.1,1,3,10,30,100,300,1000]:
        p=Pars(r=r,beta=beta)
        Tc,c2,ev,br=criticality_R2(p)
        evs=sorted(ev,key=lambda z:-z.real)
        print(f"  r={r:7.2f}: Tc={Tc:.4f} c2={c2:+.4f} ({'super' if c2<0 else 'SUB'}) gap: {evs[1].real:+.2f}")
