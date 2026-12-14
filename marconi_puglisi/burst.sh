P="1000 0.7 1.0 100 1.0 0.5 0.001"
run(){ Tb=$1; T0=$(python3 -c "import numpy as np;from scipy.optimize import brentq;print(brentq(lambda T:2*($Tb-T)-np.sqrt(np.pi)*5.1*T**1.5,1e-9,$Tb))")
  for e in 0.02 0.05 0.08 0.12 0.16 0.20 0.25 0.30 0.40 0.50; do ./mp burst $P 7$RANDOM $Tb $e $T0 1 2 3 -R 150 | sed "s/^/$e /"; done > burst_$Tb.txt; }
run 2.0 & run 2.1 & wait; run 2.2 & run 2.3 & wait
