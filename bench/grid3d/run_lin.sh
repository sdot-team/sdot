#!/bin/sh
# The linear solvers of the 3D skeleton ( tents, jacobi, mg ) on growing grids: errand run --cpus 14 --ram 16G sdot-ffi/bench/grid3d/run_lin.sh
cd "$( dirname "$0" )"
CXX=${LOOM_CXX:-${CXX:-c++}}
EIGEN=$( ls -d ../../../errand-outputs/caches/loom/ext/eigen-3.4.0 2>/dev/null || ls -d $HOME/.cache/loom/ext/eigen-3.4.0 2>/dev/null || true )
# ( the binary in errand's build directory, never in the project tree: errand would refuse the next push )
B=${ERRAND_BUILD_DIR:-$( errand build-dir )}
mkdir -p "$B"
$CXX -std=c++23 -O3 -march=native -I ../../src/sdot/include -I ../../../loom/src/loom/include -I $EIGEN solve3.cpp ../linear/gridlin_linear.cpp ../../../loom/src/loom/cpp/runtime/cpu_thread_pool.cpp -o "$B/solve3" -pthread || exit 1
for N in 64 96 128; do
  for amp in 1 10 100; do
    for L in tents mg jacobi; do
      echo "== N $N amp $amp $L"
      SDOT_GRID3_LIN=$L SDOT_SOLVE_TRACE=1 "$B/solve3" $N 16 $amp | grep -E "level $N x|^N "
    done
  done
done
