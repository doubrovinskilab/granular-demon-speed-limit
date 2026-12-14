from reduced import *
for r in [10,300]:
    p=Pars(r=r); Tc,ev=onset_R2(p)
    l=lambda Tb: max(antisym_growth(Tb,p).real)
    print(r,Tc,"dlam/dTb",(l(Tc*1.01)-l(Tc*0.99))/(0.02*Tc))
