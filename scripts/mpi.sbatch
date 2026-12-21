#!/bin/bash
#SBATCH --job-name=sparse-mpi
#SBATCH --ntasks=112
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --output=mpi-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PYTHON=${PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p results
{
    hostname
    lscpu
    mpicc --version
    "$PYTHON" --version
    "$PYTHON" -c 'from mpi4py import MPI; import numpy,scipy; print(MPI.Get_library_version()); print(numpy.__version__,scipy.__version__)'
    env | sort | sed -n '/^SLURM_/p'
} > "results/mpi-env-${SLURM_JOB_ID}.txt" 2>&1
MATRIX=${MATRIX:-tests/poisson_512.csr}
COUNTS=${COUNTS:-1:112}
# Range lets Slurm place small steps on fewer nodes than the full allocation.
LAUNCHER=${LAUNCHER:-"srun --nodes=1-${SLURM_JOB_NUM_NODES} --cpu-bind=cores -n"}
for method in c_mpi python_mpi; do
    "$PYTHON" scripts/benchmark.py --method "$method" --matrix "$MATRIX" \
        --counts "$COUNTS" --python "$PYTHON" --launcher "$LAUNCHER" \
        --repeat 5 --out "results/${method}-${SLURM_JOB_ID}.jsonl"
done
