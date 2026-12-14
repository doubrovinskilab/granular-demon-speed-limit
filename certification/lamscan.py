from diagram import *
import sys
r=float(sys.argv[1]); Tbs=[float(a) for a in sys.argv[2].split(',')]; N=4000; M=16
p=Pars(r=r)
for Tb in Tbs:
    T0=sym_state(Tb,p)[1]
    with Pool(2) as pool:
        out=np.array(pool.map(one2,[(r,Tb,T0,e0,31*k+int(Tb*1e4)+i,N) for i,e0 in enumerate([0.1,0.3]) for k in range(M)])).reshape(2,M,len(TIMES))
    sl=np.array([[np.polyfit(TIMES,out[i,k],1)[0] for k in range(M)] for i in range(2)])
    print(f"r={r} Tb={Tb}: drift at eps~0.1: {sl[0].mean():+.4f}±{sl[0].std()/4:.4f},  eps~0.3: {sl[1].mean():+.4f}±{sl[1].std()/4:.4f}",flush=True)
