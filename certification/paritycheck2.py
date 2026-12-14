exec(open('paritycheck.py').read().split("r,Tb=600,0.62")[0])
r,Tb,e0,M=600,0.62,0.25,144
for dt,par in [(2e-3,True),(1e-3,True),(1.67e-4,False)]:
    with Pool(2) as pool: sl=np.array(pool.map(one,[(r,Tb,e0,dt,par,5000+k) for k in range(M)]))
    print(f'eps0={e0} dt={dt:.2e} parity={par}: drift {sl.mean():+.5f} ± {sl.std(ddof=1)/np.sqrt(M):.5f}',flush=True)
