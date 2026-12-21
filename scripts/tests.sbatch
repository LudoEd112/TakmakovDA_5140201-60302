#!/bin/bash
#SBATCH --job-name=sparse-tests
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=tests-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PYTHON=${PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LAUNCHER=${LAUNCHER:-"srun --nodes=1 --cpus-per-task=1 --cpu-bind=cores -n"}
"$PYTHON" scripts/test_all.py --python "$PYTHON" --launcher "$LAUNCHER" \
    --shared-launcher "srun --nodes=1 --ntasks=1 --cpus-per-task=3 --cpu-bind=cores"
