#!/bin/sh
# How strong the penalty of the high frequencies: `campaign_dose.sh`, the draws of `campaign_penalty.sh`
cd "$(dirname "$0")/../.."
W="travelled( 1, 0.5, 1e-2, norm = 'want_rms' ) ; search_tol = 0.5"
for job in "mixed 1000 0:2" "pixels-clusters 1000 0:2" "bumps 1000 0:2" "bumps 4000 0:1" "filaments 1000 0:2" "filaments 4000 0:1" "diracs-clusters 1000 10:13"; do
    errand run -o --env numpy --cpus 4 --ram 6G -n "spread-dose-$(echo $job | tr ' :' '--')" experiments/spread_matrix/sweep.py $job 150 \
        "$W, stabilizer = high_frequencies( 1 )" "$W, stabilizer = high_frequencies( 3 )" "$W, stabilizer = high_frequencies( 10 )" "$W, stabilizer = high_frequencies( 30 )" \
        "$W, stabilizer = uniform( 3 )" "$W, stabilizer = both( crushed(), high_frequencies( 1 ) )" "$W, stabilizer = both( crushed(), high_frequencies( 10 ) )" < /dev/null &
done
wait
