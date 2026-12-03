#!/bin/sh
# The 3D skeleton on n14 ( tents against the multigrid, growing grids ): errand run --env n14-jax --cpus 128 --ram 64G sdot-ffi/bench/grid3d/remote.sh
set -e
cd "$( dirname "$0" )"
CXX=${LOOM_CXX:-${CXX:-c++}}
EIGEN=$( ls -d ../../../errand-outputs/caches/loom/ext/eigen-3.4.0 2>/dev/null || ls -d $HOME/.cache/loom/ext/eigen-3.4.0 2>/dev/null || true )
# ( the binary in errand's build directory, never in the project tree: errand would refuse the next push )
B=${ERRAND_BUILD_DIR:-$( errand build-dir )}
mkdir -p "$B"
$CXX -std=c++23 -O3 -march=native -I ../../src/sdot/include -I ../../../loom/src/loom/include -I $EIGEN solve3.cpp ../linear/gridlin_linear.cpp ../../../loom/src/loom/cpp/runtime/cpu_thread_pool.cpp -o "$B/solve3_r" -pthread
for N in 192 256; do for amp in 10; do for L in tents; do
  [ $L = mg ] && [ $amp != 10 ] && continue
  echo "== N $N amp $amp $L"; SDOT_GRID3_LIN=$L SDOT_SOLVE_TRACE=1 "$B/solve3_r" $N 16 $amp | grep -E "threads|level $N x|moments|pcg|^N " | tail -5
done; done; done
