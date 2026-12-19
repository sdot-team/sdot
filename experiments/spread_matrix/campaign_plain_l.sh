#!/bin/sh
# `L` instead of `L D^-1 L` ( no fill-in ), on the graph of Voronoi or on the one of the matrix: `campaign_plain_l.sh tune | validate`
cd "$(dirname "$0")/../.."
W="travelled( 1, 0.5, 1e-2, norm = 'want_rms' ) ; search_tol = 0.5"
sweep() { errand run -o --env numpy --cpus 4 --ram 6G -n "spread-l-$(echo $1-$2-$3 | tr ':@' '--')" experiments/spread_matrix/sweep.py "$@" < /dev/null & }
case "$1" in
tune) for j in "mixed 1000 0:2" "pixels-clusters 1000 0:2" "bumps 1000 0:2" "bumps 4000 0:1" "filaments 1000 0:2" "filaments 4000 0:1"; do set -- $j; 
      sweep $1 $2 $3 150 "$W, stabilizer = uniform( 1 )" "$W, stabilizer = uniform( 10 )" "$W, stabilizer = uniform_here( 1 )" "$W, stabilizer = uniform_here( 3 )" "$W, stabilizer = uniform_here( 10 )" "$W, stabilizer = uniform_here( 30 )" "$W, stabilizer = both( crushed(), uniform_here( 1 ) )"; done;;
esac
wait
