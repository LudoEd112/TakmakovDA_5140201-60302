#!/bin/bash
#SBATCH --job-name=sparse-demo
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=demo-%j.log
set -euxo pipefail
cd "$SLURM_SUBMIT_DIR"
hostname
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/generate.py --suite tests
srun -N 1 -n 1 -c 4 --cpu-bind=cores bin/cg_pthread tests/poisson2d_7.csr 4 1e-10 5000 results/demo_pthread.txt
srun -N 1 -n 1 -c 4 --cpu-bind=cores bin/cg_openmp tests/poisson2d_7.csr 4 1e-10 5000 results/demo_openmp.txt
srun -N 1 -n 4 -c 1 --cpu-bind=cores bin/cg_mpi tests/poisson2d_7.csr 1e-10 5000 results/demo_c_mpi.txt
srun -N 1 -n 4 -c 1 --cpu-bind=cores python src/cg_mpi.py tests/poisson2d_7.csr 1e-10 5000 results/demo_python_mpi.txt
for method in pthread openmp c_mpi python_mpi; do
    python scripts/check.py tests/poisson2d_7.csr "results/demo_${method}.txt" --direct
done
