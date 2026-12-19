#!/bin/sh
# The scheme chosen by `campaign_penalty.sh` and `campaign_dose.sh`, on draws it has never seen
cd "$(dirname "$0")/../.."
W="travelled( 1, 0.5, 1e-2, norm = 'want_rms' ) ; search_tol = 0.5"
HF="$W, stabilizer = high_frequencies( 3 )"
BOTH="$W, stabilizer = both( crushed(), high_frequencies( 1 ) )"
CRUSHED="$W"
sweep() { errand run -o --env numpy --cpus 4 --ram 6G -n "spread-valid-$(echo $1-$2-$3 | tr ':@' '--')" experiments/spread_matrix/sweep.py "$@" < /dev/null & }
for c in mixed pixels-clusters bumps filaments diracs-clusters diracs-uniform; do
    sweep $c 1000 20:25 300 sdot "$HF" "$BOTH" "$CRUSHED" "$HF, lift = False"
done
for c in mixed pixels-clusters bumps filaments; do
    sweep $c 4000 20:22 300 sdot "$HF" "$BOTH" "$CRUSHED"
done
for c in mixed@256 mixed@512 mixed@2048; do
    sweep $c 1000 20:22 300 sdot "$HF"
done
wait
