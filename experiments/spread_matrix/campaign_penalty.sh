#!/bin/sh
# What to add to the matrix, and the log residual where cells may not disappear: `campaign_penalty.sh`
cd "$(dirname "$0")/../.."
R="travelled( 1, 0.5, 1e-2, norm = 'walk_rms' ) ; search_tol = 0.5"
W="travelled( 1, 0.5, 1e-2, norm = 'want_rms' ) ; search_tol = 0.5"
F="travelled( 1, 0.5, 1e-1, norm = 'walk_rms' ) ; search_tol = 0.5"
for job in "mixed 1000 0:2" "pixels-clusters 1000 0:2" "bumps 1000 0:2" "bumps 4000 0:1" "filaments 1000 0:2" "filaments 4000 0:1" "diracs-clusters 1000 10:13"; do
    errand run -o --env numpy --cpus 4 --ram 6G -n "spread-penalty-$(echo $job | tr ' :' '--')" experiments/spread_matrix/sweep.py $job 150 \
        "$R" "$W" "$F" \
        "$R, stabilizer = uniform( 1 )" "$R, stabilizer = uniform( 0.1 )" \
        "$R, stabilizer = high_frequencies( 1 )" "$R, stabilizer = high_frequencies( 0.1 )" "$R, stabilizer = high_frequencies( 0.01 )" \
        "$R, stabilizer = both( crushed(), high_frequencies( 0.1 ) )" "$W, stabilizer = both( crushed(), high_frequencies( 0.1 ) )" \
        "$R, keep = 0.1" "$R, keep = 0.1, residual = 'log-spread'" "$R, keep = 0.1, residual = 'log'" < /dev/null &
done
wait
