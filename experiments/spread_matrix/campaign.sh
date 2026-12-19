#!/bin/sh
# The campaign of the report: every scheme of `sweep.SCHEMES` on every case, 3 draws at 1000 seeds and one at 4000
cd "$(dirname "$0")/../.."
for job in "bumps 1000 3" "filaments 1000 3" "diracs-clusters 1000 3" "diracs-uniform 1000 3" "bumps 4000 1" "filaments 4000 1" "diracs-clusters 4000 1" "pixels-clusters 1000 1"; do
    errand run -o --env numpy --cpus 4 --ram 6G -n "spread-$(echo $job | tr ' ' '-')" experiments/spread_matrix/sweep.py $job 300 < /dev/null &
done
wait
