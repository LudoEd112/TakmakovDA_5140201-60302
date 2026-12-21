from __future__ import print_function
import argparse
import json
import os
import shlex
import subprocess
import sys

p=argparse.ArgumentParser()
p.add_argument("--method",required=True,choices=["pthread","openmp","c_mpi","python_mpi"])
p.add_argument("--matrix",required=True)
p.add_argument("--counts",required=True,help="comma list or 1:48")
p.add_argument("--launcher",default="srun --cpu-bind=cores -n")
p.add_argument("--python",default=sys.executable)
p.add_argument("--repeat",type=int,default=5)
p.add_argument("--tol",default="1e-8")
p.add_argument("--maxit",default="10000")
p.add_argument("--out",required=True)
a=p.parse_args()
if ":" in a.counts:
    lo,hi=map(int,a.counts.split(":"))
    counts=list(range(lo,hi+1))
else:
    counts=list(map(int,a.counts.split(",")))
if not counts or min(counts)<1 or a.repeat<1:
    p.error("positive counts and repeat required")
parent=os.path.dirname(a.out)
if parent and not os.path.isdir(parent):
    os.makedirs(parent)
for workers in counts:
    for rep in range(a.repeat+1):
        # A separate warm-up launch at every worker count; it is not logged.
        sol=a.out+".solution.txt"
        if a.method in ("pthread","openmp"):
            os.environ["OMP_NUM_THREADS"]=str(workers)
            cmd=["bin/cg_"+a.method,a.matrix,str(workers),a.tol,a.maxit,sol]
        else:
            cmd=shlex.split(a.launcher)+[str(workers)]
            cmd+=(["bin/cg_mpi"] if a.method=="c_mpi" else [a.python,"src/cg_mpi.py"])
            cmd += [a.matrix,a.tol,a.maxit,sol]
        output=subprocess.check_output(cmd,universal_newlines=True)
        record=json.loads(output.strip())
        if not record["converged"]:
            raise RuntimeError("True residual exceeds tolerance")
        if rep:
            record.update(matrix=os.path.basename(a.matrix), repetition=rep,
                          slurm_job_id=os.environ.get("SLURM_JOB_ID",""),
                          slurm_nodes=os.environ.get("SLURM_JOB_NODELIST",""))
            with open(a.out,"a") as f:
                f.write(json.dumps(record)+"\n")
            print(json.dumps(record))
