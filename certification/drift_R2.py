from reduced import *
from scipy.integrate import solve_ivp
def burst_R2(p,Tb,eps0,T0,t_heal=1.0,t_meas=1.0):
    u0=np.array([1+eps0,T0,T0])
    sol=solve_ivp(lambda t,u: rhs_R2(u,Tb,p),(0,t_heal+t_meas),u0,t_eval=[t_heal,t_heal+t_meas],rtol=1e-9,atol=1e-11)
    e=sol.y[0]-1; return e.mean(), (e[1]-e[0])/t_meas
for r in [10,1000]:
    p=Pars(r=r); Tc,c2,ev,br=criticality_R2(p); T0=sym_state(Tc,p)[1]
    print("r",r,"Tc",Tc)
    for e0 in [0.1,0.2,0.3,0.4,0.5,0.6]:
        em,d=burst_R2(p,Tc,e0,T0); print(f"   eps={em:.3f} deps/dt={d:+.4e}")
