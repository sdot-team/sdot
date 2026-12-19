#!/bin/sh
# The scheme chosen on the draws 0, 1, 2 ( `campaign*.sh` ), on draws it has never seen
cd "$(dirname "$0")/../.."
A="anchor = 1, local = True"
for job in "bumps 1000 10:15" "filaments 1000 10:15" "diracs-clusters 1000 10:15" "diracs-uniform 1000 10:15" "bumps 4000 10:12" "filaments 4000 10:12"; do
    errand run -o --env numpy --cpus 4 --ram 6G -n "spread-validate-$(echo $job | tr ' :' '--')" experiments/spread_matrix/sweep.py $job 300 \
        sdot "travelled( 1, 0.5, 1e-2, norm = 'walk_rms' ) ; search_tol = 0.5, $A" "fixed( 0, 1e-2 ) ; search_tol = 0.5, $A" < /dev/null &
done
wait
