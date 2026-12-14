import numpy as np,sys
for T in sys.argv[1:]:
    d=np.loadtxt('burst_%s.txt'%T)
    e1=d[:,1]*np.sign(d[:,1]+1e-12); e3=d[:,3]*np.sign(d[:,1]+1e-12)   # fold by sign at t=1
    dr=(e3-e1)/2
    bins=np.array([0,0.04,0.08,0.12,0.16,0.2,0.25,0.3,0.4,0.5,0.6])
    out=[]
    for a,b in zip(bins[:-1],bins[1:]):
        m=(e1>=a)&(e1<b)
        if m.sum()>20: out.append((e1[m].mean(),dr[m].mean(),dr[m].std()/np.sqrt(m.sum()),m.sum()))
    print('Tb',T); [print('  eps=%.3f drift=%+.4f ± %.4f  (n=%d)'%o) for o in out]
