#!/usr/bin/env bash
# Runs every measurement and writes raw logs to logs/.
#   bash run_all.sh test               check against the public results.
#   ID=5 bash run_all.sh                your personal ID (REQUIRED for the report)
#   QUICK=1 bash run_all.sh     tiny sizes, only to check that it works
#   Other settings: N (scaling size), BIG (summary size), MAXP, REPS
set -u
cd "$(dirname "$0")"
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
if [ "${1:-}" = test ]; then
    export OMPI_MCA_rmaps_base_oversubscribe=1
    fail=0
    check() {  # expected, command...
        local exp="$1"; shift
        local got; got=$("$@" | sed 's/ time=.*//')
        if [ "$got" = "$exp" ]; then echo "OK   $*"; else echo "FAIL $* -> $got (expected $exp)"; fail=1; fi
    }
    while read -r -u3 n m best i j sum; do
        e="best=$best i=$i j=$j checksum=$sum"
        check "$e" ./wavefront_app seq $n $m
        check "$e" ./wavefront_app omp_diag $n $m
        check "$e" ./wavefront_app omp_tiled $n $m 0 64
        for P in 1 2 3 4; do check "$e" mpirun -np $P ./wavefront_app mpi $n $m 0 100; done
        check "$e" env OMP_NUM_THREADS=2 mpirun -np 2 ./wavefront_app hybrid $n $m 0 256 64
        if [ -x wavefront_app_gpu ] && nvidia-smi -L >/dev/null 2>&1; then
            for g in cuda_naive cuda_tiled cuda_opt; do check "$e" ./wavefront_app_gpu $g $n $m; done
        fi
    done 3<<'T'
10 10 4 3 5 53
1000 1000 22 356 813 1026557
2000 3000 24 1994 2135 6187447
20000 20000 32 4969 18131 411094352
T
    [ $fail = 0 ] && echo "ALL TESTS PASSED" || echo "SOME TESTS FAILED"
    exit $fail
fi
ID=${ID:-0}; REPS=${REPS:-5}; MAXP=${MAXP:-$(nproc)}
if [ "${QUICK:-0}" = 1 ]; then N=${N:-3000}; BIG=${BIG:-4000}; REPS=1; else N=${N:-20000}; BIG=${BIG:-100000}; fi
MPIRUN=${MPIRUN:-"mpirun --oversubscribe"}

make all || exit 1
GPU=0
if command -v nvcc >/dev/null && nvidia-smi -L >/dev/null 2>&1; then make cuda || exit 1; GPU=1; fi
mkdir -p logs; rm -f logs/*.csv logs/*.txt

{ date; echo "ID=$ID N=$N BIG=$BIG REPS=$REPS MAXP=$MAXP"; lscpu; free -h; gcc --version; mpirun --version
  grep -E 'mpicxx|nvcc' Makefile; command -v nvcc >/dev/null && { nvcc --version; nvidia-smi; }; } > logs/hardware.txt 2>&1

HEAD="exp,version,N,M,P,param,rep,best,i,j,checksum,time"
echo "$HEAD" > logs/runs.csv
# run exp version N M P param command...
run() {
    local exp=$1 ver=$2 n=$3 m=$4 p=$5 param=$6; shift 6
    for r in $(seq 1 $REPS); do
        out=$("$@") || { echo "FAILED: $*" >&2; return; }
        vals=$(echo "$out" | sed -E 's/best=([0-9]+) i=([0-9]+) j=([0-9]+) checksum=([0-9]+) time=([0-9.]+)/\1,\2,\3,\4,\5/')
        echo "$exp,$ver,$n,$m,$p,$param,$r,$vals" >> logs/runs.csv
    done
    echo "$exp $ver N=$n M=$m P=$p param=$param: $out"
}

PS=(); for ((p=1; p<MAXP; p*=2)); do PS+=($p); done; PS+=($MAXP)
T=256; BH=256

echo "== Part A: tile size and OpenMP scaling"
run base seq $N $N 1 0 ./wavefront_app seq $N $N $ID
for t in 32 64 128 256 512 1024 2048; do
    OMP_NUM_THREADS=$MAXP run tile omp_tiled $N $N $MAXP $t ./wavefront_app omp_tiled $N $N $ID $t
done
for p in "${PS[@]}"; do
    OMP_NUM_THREADS=$p run omp omp_diag  $N $N $p 0  ./wavefront_app omp_diag  $N $N $ID
    OMP_NUM_THREADS=$p run omp omp_tiled $N $N $p $T ./wavefront_app omp_tiled $N $N $ID $T
done

echo "== Part B: ping-pong, block height, strong and weak scaling"
$MPIRUN -np 2 ./wavefront_app pingpong > logs/pingpong.csv
# if you have two machines: mpirun -np 2 --host nodeA,nodeB ./wavefront_app pingpong > logs/pingpong_nodes.csv
export OMP_NUM_THREADS=1
for bh in 4 16 64 128 256 512 1024 2048 4096; do
    run bh mpi_wave $N $N $MAXP $bh $MPIRUN -np $MAXP ./wavefront_app mpi $N $N $ID $bh
done
for p in "${PS[@]}"; do
    run strong mpi_wave $N $N $p $BH $MPIRUN -np $p ./wavefront_app mpi $N $N $ID $BH
    run weak mpi_wave $N $((N*p)) $p $BH $MPIRUN -np $p ./wavefront_app mpi $N $((N*p)) $ID $BH
done

echo "== Part D2: hybrid (1 rank, MAXP threads) vs pure MPI (MAXP ranks)"
OMP_NUM_THREADS=$MAXP run hybrid mpi_hybrid $N $N $MAXP 1024 \
    $MPIRUN -np 1 --bind-to none ./wavefront_app hybrid $N $N $ID 1024 128
run hybrid mpi_wave $N $N $MAXP $BH $MPIRUN -np $MAXP ./wavefront_app mpi $N $N $ID $BH

if [ $GPU = 1 ]; then
    echo "== Part C: CUDA"
    run cudacmp cuda_naive $N $N 1 0 ./wavefront_app_gpu cuda_naive $N $N $ID
    for t in 32 64 128 256 512 1024; do
        run cudatile cuda_tiled $N $N 1 $t ./wavefront_app_gpu cuda_tiled $N $N $ID $t
        run cudatile cuda_opt   $N $N 1 $t ./wavefront_app_gpu cuda_opt   $N $N $ID $t
    done
fi

echo "== Summary at N = M = $BIG (this is the long part)"
export OMP_NUM_THREADS=$MAXP
run summary seq        $BIG $BIG 1     0    ./wavefront_app seq       $BIG $BIG $ID
run summary omp_diag   $BIG $BIG $MAXP 0    ./wavefront_app omp_diag  $BIG $BIG $ID
run summary omp_tiled  $BIG $BIG $MAXP $T   ./wavefront_app omp_tiled $BIG $BIG $ID $T
export OMP_NUM_THREADS=1
run summary mpi_wave   $BIG $BIG $MAXP $BH  $MPIRUN -np $MAXP ./wavefront_app mpi $BIG $BIG $ID $BH
OMP_NUM_THREADS=$MAXP run summary mpi_hybrid $BIG $BIG $MAXP 1024 \
    $MPIRUN -np 1 --bind-to none ./wavefront_app hybrid $BIG $BIG $ID 1024 128
for v in cuda_naive cuda_tiled cuda_opt; do
    [ $GPU = 1 ] && run summary $v $BIG $BIG 1 0 ./wavefront_app_gpu $v $BIG $BIG $ID
done

echo "== Peak memory"
if [ -x /usr/bin/time ]; then
    for v in seq omp_diag omp_tiled; do
        echo "$v: $(/usr/bin/time -f '%M kB' ./wavefront_app $v $N $N $ID 2>&1 >/dev/null)"
    done > logs/memory.txt
    echo "mpi_wave (largest process): $(/usr/bin/time -f '%M kB' $MPIRUN -np $MAXP ./wavefront_app mpi $N $N $ID 2>&1 >/dev/null)" >> logs/memory.txt
else
    echo "install GNU time (apt install time) to record memory" | tee logs/memory.txt
fi

python3 plot.py
