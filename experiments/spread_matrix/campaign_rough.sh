#!/bin/sh
# After `campaign.sh`: the rough steps with a width, and the exact finish of the diracs
cd "$(dirname "$0")/../.."
A="anchor = 1, local = True"
RMS="travelled( 1, 0.5, 1e-2, norm = 'walk_rms' )"
for job in "bumps 1000 3" "filaments 1000 3" "diracs-clusters 1000 3" "diracs-uniform 1000 3" "bumps 4000 1" "filaments 4000 1" "diracs-clusters 4000 1" "pixels-clusters 1000 1"; do
    errand run -o --env numpy --cpus 4 --ram 6G -n "spread-rough-$(echo $job | tr ' ' '-')" experiments/spread_matrix/sweep.py $job 300 \
        "fixed( 0, 1e-2 ) ; search_tol = 0.5, $A" "$RMS ; search_tol = 0.5, $A" "fixed( 0, 1e-2 ) ; search_tol = 0.9, $A" "$RMS ; search_tol = 0.9, $A" < /dev/null &
done
for job in "diracs-uniform 1000" "diracs-clusters 1000" "diracs-clusters 4000"; do
    errand run --env numpy --cpus 4 --ram 6G -n "spread-finish-$(echo $job | tr ' ' '-')" experiments/spread_matrix/finish.py $job 0 10 20 40 80 < /dev/null &
done
wait
