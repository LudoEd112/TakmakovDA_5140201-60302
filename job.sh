#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=spread OMP_PLACES=threads
export PYTHONUNBUFFERED=1
unset OMPI_MCA_btl OMPI_MCA_pml UCX_TLS
export MATRIX=data/poisson_512.csr
echo "$SLURM_JOB_ID $SLURM_JOB_NODELIST"
hostname
mpirun --version
lscpu
export LAUNCHER='mpirun --map-by core --bind-to core --mca pml ob1 --mca btl self,vader -np'
case "$1" in
  quick)
    rm -f results/quick.ok results/network.ok
    "$PYTHON" scripts/test_all.py --launcher "$LAUNCHER"
    "$PYTHON" scripts/generate.py --kind poisson2d --m 512 --out "$MATRIX"
    head -1 "$MATRIX"
    $LAUNCHER 4 hostname
    for p in 1 4; do
      for rep in 1 2 3; do
        $LAUNCHER "$p" bin/profile "$MATRIX" 1e-8 10000 "results/profile-$SLURM_JOB_ID.txt"
      done
    done
    "$PYTHON" scripts/series.py quick
    touch results/quick.ok ;;
  network)
    rm -f results/network.ok
    export UCX_NET_DEVICES=mlx5_0:1 UCX_TLS='rc,ud,sm,self' UCX_LOG_LEVEL=info UCX_LOG_FILE="$PWD/logs/ucx-$SLURM_JOB_ID-%h-%p.log"
    export LAUNCHER='mpirun --map-by ppr:1:node --bind-to core --mca pml ucx --mca pml_ucx_verbose 10 --mca pml_ucx_tls any --mca pml_ucx_devices any --mca btl self,vader -x UCX_TLS -x UCX_NET_DEVICES -x UCX_LOG_LEVEL -x UCX_LOG_FILE -np'
    $LAUNCHER 2 hostname
    "$PYTHON" scripts/series.py network
    touch results/network.ok ;;
  threads)
    export LAB_PIN=1
    srun -N1 -n1 -c48 --cpu-bind=threads "$PYTHON" scripts/series.py threads ;;
  c1|py1|c2|py2)
    if [[ $1 == *2 ]]; then
      export UCX_NET_DEVICES=mlx5_0:1 UCX_TLS='rc,ud,sm,self'
      transport='--mca pml ucx --mca pml_ucx_tls any --mca pml_ucx_devices any --mca btl self,vader -x UCX_TLS -x UCX_NET_DEVICES'
      count=57
    else
      transport='--mca pml ob1 --mca btl self,vader'
      count=56
    fi
    export LAUNCHER="mpirun --use-hwthread-cpus --map-by slot --bind-to hwthread $transport -np"
    $LAUNCHER "$count" hostname | sort | uniq -c
    "$PYTHON" scripts/series.py "$1" ;;
  report)
    export MPLCONFIGDIR="$PWD/results/mpl-$SLURM_JOB_ID"
    "$PYTHON" scripts/series.py report ;;
esac
echo "SUCCESS $1"
