from __future__ import print_function
import argparse
import csv
import collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument("csv")
p.add_argument("--prefix",default="results/scaling")
a=p.parse_args()
groups=collections.defaultdict(list)
with open(a.csv) as f:
    for r in csv.DictReader(f):
        groups[(r["method"],r["matrix"],r["tol"],r["maxit"])].append(r)
for field,label in (("median_s","Time (s)"),("speedup","Speedup"),("efficiency","Efficiency")):
    fig,ax=plt.subplots(figsize=(8,5))
    for key,rows in sorted(groups.items()):
        rows.sort(key=lambda r:int(r["workers"]))
        ax.plot([int(r["workers"]) for r in rows],[float(r[field]) for r in rows],"o-",label=" / ".join(key))
    ax.set_xlabel("Threads / MPI processes")
    ax.set_ylabel(label)
    ax.grid(True,alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.prefix+"_"+field+".png",dpi=180)
    plt.close(fig)
print("Saved timing, speedup and efficiency plots")
