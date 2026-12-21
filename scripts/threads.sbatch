#!/bin/bash
#SBATCH --job-name=sparse-threads
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=02:00:00
#SBATCH --output=threads-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# Before sbatch, load the site's compiler/Python modules (see README).
PYTHON=${PYTHON:-python}
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LAB_PIN=1
mkdir -p results
{
    hostname
    lscpu
    gcc --version
    "$PYTHON" --version
    env | sort | sed -n '/^SLURM_/p'
} > "results/threads-env-${SLURM_JOB_ID}.txt" 2>&1
MATRIX=${MATRIX:-tests/poisson_512.csr}
COUNTS=${COUNTS:-1:48}
for method in pthread openmp; do
    srun --nodes=1 --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" --cpu-bind=cores \
        "$PYTHON" scripts/benchmark.py --method "$method" --matrix "$MATRIX" \
        --counts "$COUNTS" --repeat 5 --out "results/${method}-${SLURM_JOB_ID}.jsonl"
done
