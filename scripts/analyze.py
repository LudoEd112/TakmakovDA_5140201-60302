from __future__ import print_function
import argparse
import collections
import csv
import json

def median(x):
    x=sorted(x)
    n=len(x)
    return x[n//2] if n%2 else (x[n//2-1]+x[n//2])/2.0

p=argparse.ArgumentParser()
p.add_argument("files",nargs="+")
p.add_argument("--out",default="results/scaling.csv")
a=p.parse_args()
groups=collections.defaultdict(list)
for path in a.files:
    with open(path) as f:
        for line in f:
            r=json.loads(line)
            if not r["converged"]:
                raise ValueError("Unconverged run in results")
            key=(r["method"],r["matrix"],r["n"],r["nnz"],r["tol"],r["maxit"])
            groups[(key,r["workers"])].append(r)
with open(a.out,"w") as f:
    w=csv.writer(f)
    w.writerow(["method","matrix","n","nnz","tol","maxit","workers","runs","median_s","min_s","max_s","speedup","efficiency","min_iter","max_iter","max_residual"])
    for (key,workers),rows in sorted(groups.items()):
        if (key,1) not in groups:
            raise ValueError("Missing single-worker baseline: "+str(key))
        baseline=median([r["seconds"] for r in groups[(key,1)]])
        times=[r["seconds"] for r in rows]
        t=median(times)
        w.writerow(list(key)+[workers,len(rows),t,min(times),max(times),baseline/t,baseline/t/workers,
                   min(r["iterations"] for r in rows),max(r["iterations"] for r in rows),max(r["relative_residual"] for r in rows)])
print("Saved "+a.out)
