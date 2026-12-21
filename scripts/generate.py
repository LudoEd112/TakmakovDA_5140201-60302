from __future__ import print_function
import argparse
import json
import math
import os
import random


def write(path, rows, x):
    n = len(rows)
    rp, ci, vals = [0], [], []
    b = []
    for row in rows:
        items = sorted((j, v) for j, v in row.items() if v != 0)
        ci.extend(j for j, v in items)
        vals.extend(v for j, v in items)
        rp.append(len(ci))
        b.append(sum(v*x[j] for j, v in items))
    with open(path, "w") as f:
        f.write("%d %d\n" % (n, len(ci)))
        for data in (rp, ci, vals, b):
            f.write(" ".join(str(v) if isinstance(v, int) else "%.17g" % v for v in data)+"\n")
    with open(path+".ref.json", "w") as f:
        json.dump({"x": x, "n": n, "nnz": len(ci)}, f)


def build(kind, m):
    if kind == "poisson2d":
        n = m*m
        rows = []
        for i in range(n):
            row = {i: 4.0}
            y, x = divmod(i, m)
            for yy, xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if 0 <= yy < m and 0 <= xx < m:
                    row[yy*m+xx] = -1.0
            rows.append(row)
    else:
        n = m
        rows = [{i: 1.0} for i in range(n)]
        if kind == "diag":
            rows = [{i: float(i%11+1)} for i in range(n)]
        elif kind in ("tridiag", "zero"):
            rows = [{i: 2.0} for i in range(n)]
            for i in range(n-1):
                rows[i][i+1] = rows[i+1][i] = -1.0
        elif kind == "irregular":
            rng = random.Random(2026)
            for i in range(n):
                for unused in range(1+i%7):
                    j = rng.randrange(n)
                    if j == i:
                        continue
                    w = 0.1+rng.random()
                    rows[i][j] = rows[i].get(j,0.0)-w
                    rows[j][i] = rows[j].get(i,0.0)-w
                    rows[i][i] += w
                    rows[j][j] += w
    x = [0.0 if kind == "zero" else 1.0+math.sin(0.17*i)+0.1*math.cos(0.037*i) for i in range(n)]
    return rows, x


def suite(directory):
    if not os.path.isdir(directory):
        os.makedirs(directory)
    for kind, m in (("diag",1),("diag",17),("tridiag",17),("zero",17),
                    ("poisson2d",7),("irregular",31)):
        rows,x = build(kind,m)
        write(os.path.join(directory,"%s_%d.csr" % (kind,m)), rows,x)
    # Hand-computed system: [4 1;1 3] [1;2] = [6;7].
    write(os.path.join(directory,"hand_2.csr"), [{0:4.,1:1.},{0:1.,1:3.}], [1.,2.])
    write(os.path.join(directory,"negative_curvature.csr"), [{0:-1.}], [1.])
    with open(os.path.join(directory,"malformed.csr"),"w") as f:
        f.write("2 2\n0 2 1\n0 1\n1 1\n1 1\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite")
    p.add_argument("--kind", choices=["poisson2d","diag","tridiag","zero","irregular"], default="poisson2d")
    p.add_argument("--m", type=int, default=128)
    p.add_argument("--out", default="poisson.csr")
    a = p.parse_args()
    if a.suite:
        suite(a.suite)
    else:
        if a.m < 1:
            p.error("m must be positive")
        write(a.out, *build(a.kind,a.m))
