# r  Ttot  N  dt
run(){ python3 acf.py $1 $2 4000 $3 $4; }
run 0.1 4000 2e-3 1 & run 0.3 2000 2e-3 1 & wait
run 1 1000 2e-3 1 & run 3 600 2e-3 1 & wait
run 10 400 2e-3 1 & run 30 400 1e-3 1 & wait
run 100 400 1e-3 1 & run 300 300 5e-4 1 & wait
run 1000 300 5e-4 1 & run 1000 300 5e-4 2 & wait
