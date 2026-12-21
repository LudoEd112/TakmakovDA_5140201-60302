from __future__ import print_function
import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
from check import check

p=argparse.ArgumentParser()
p.add_argument("--launcher",default="mpiexec -n")
p.add_argument("--python",default=sys.executable)
p.add_argument("--shared-only",action="store_true")
p.add_argument("--shared-launcher",default="",help="Optional srun prefix for shared-memory programs")
p.add_argument("--mpi-single-only",action="store_true",help="Local restricted environment: MPI at one process only")
a=p.parse_args()
out="results/tests"
if not os.path.isdir(out):
    os.makedirs(out)
subprocess.check_call([sys.executable,"scripts/generate.py","--suite","tests"])
records=[]
for path in sorted(glob.glob("tests/*.csr")):
    base=os.path.basename(path)
    bad=base in ("negative_curvature.csr","malformed.csr")
    with open(path) as f:
        n=int(f.readline().split()[0])
    for workers in sorted(set([1,min(3,n)])):
        for method in ("pthread","openmp","c_mpi","python_mpi"):
            if a.shared_only and method.endswith("mpi"):
                continue
            if a.mpi_single_only and method.endswith("mpi") and workers != 1:
                continue
            solution=os.path.join(out,"%s_%s_%d.txt" % (base,method,workers))
            if method in ("pthread","openmp"):
                cmd=shlex.split(a.shared_launcher)+["bin/cg_"+method,path,str(workers),"1e-10","5000",solution]
            else:
                cmd=shlex.split(a.launcher)+[str(workers)]
                cmd+=(["bin/cg_mpi"] if method=="c_mpi" else [a.python,"src/cg_mpi.py"])
                cmd += [path,"1e-10","5000",solution]
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
            stdout,stderr=proc.communicate()
            if bad:
                result={"passed":proc.returncode!=0,"expected_rejection":True}
            else:
                if proc.returncode:
                    raise RuntimeError("%s\n%s\n%s" % (cmd,stdout,stderr))
                result=check(path,solution,tol=1e-8,direct=True)
            record=dict(test=base,method=method,workers=workers,exit_code=proc.returncode,**result)
            records.append(record)
            print(json.dumps(record))
            if not result["passed"]:
                raise RuntimeError("FAILED: "+str(record))
with open(os.path.join(out,"summary.json"),"w") as f:
    json.dump(records,f,indent=2)
print("ALL %d CHECKS PASSED" % len(records))
