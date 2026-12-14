# Upward ramp of T_b through the printed Marconi-Puglisi mean-field equations, starting clustered.
# Where does |eps| fall below 0.05, compared with the true onset?  (apparent loop from finite ramp rate)
import numpy as np
from scipy.integrate import solve_ivp
exec(open('mf_variants.py').read().split('for kE,kc,name')[0])
rhs,sym=make(2,1.0); Tc=1.1452
for rate in [1e-2,1e-3,1e-4,1e-5]:
    T0=0.9; T1=1.5
    f=lambda t,u: rhs(u,T0+rate*t)
    u0=np.array([0.5*(1+0.8),0.3,0.5])
    sol=solve_ivp(f,(0,(T1-T0)/rate),u0,method='LSODA',rtol=1e-8,atol=1e-10,dense_output=True,max_step=1.0/rate*0.002)
    t=np.linspace(0,(T1-T0)/rate,20001); e=np.abs(2*sol.sol(t)[0]-1); Tb=T0+rate*t
    k=np.argmax(e<0.05)
    if not (e<0.05).any(): print(f'ramp dTb/dt={rate:.0e}: still clustered at Tb={T1} (overshoot > {(T1-Tc)/Tc*100:.0f}%)'); continue
    print(f'ramp dTb/dt={rate:.0e}: |eps|<0.05 first at Tb={Tb[k]:.4f}  (onset {Tc}); overshoot {(Tb[k]-Tc)/Tc*100:.1f}% of Tc')
