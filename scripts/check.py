from __future__ import print_function
import argparse
import json
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve


def load(path):
    with open(path) as f:
        n,nz = map(int,f.readline().split())
        d = np.fromfile(f,sep=" ")
    rp = d[:n+1].astype(np.int32)
    ci = d[n+1:n+1+nz].astype(np.int32)
    v = d[n+1+nz:n+1+2*nz]
    b = d[n+1+2*nz:]
    return csr_matrix((v,ci,rp),shape=(n,n)), b


def check(matrix, solution, tol=1e-8, direct=False):
    a,b = load(matrix)
    x = np.atleast_1d(np.loadtxt(solution))
    with open(matrix+".ref.json") as f:
        ref = np.array(json.load(f)["x"])
    if x.shape != ref.shape or not np.all(np.isfinite(x)):
        raise ValueError("Invalid solution shape or nonfinite values")
    residual = float(np.linalg.norm(a.dot(x)-b)/max(np.linalg.norm(b),1e-300)) if np.linalg.norm(b)>0 else float(np.linalg.norm(a.dot(x)-b))
    error = float(np.linalg.norm(x-ref)/max(np.linalg.norm(ref),1e-300)) if np.linalg.norm(ref)>0 else float(np.linalg.norm(x-ref))
    ok = residual <= tol and error <= 1e-6
    result = dict(relative_residual=residual, relative_error=error, passed=bool(ok))
    if direct:
        if a.shape[0]>10000:
            raise ValueError("Direct reference is restricted to small tests")
        xd = spsolve(a,b)
        de = float(np.linalg.norm(x-xd)/max(1.0,np.linalg.norm(xd)))
        result["direct_error"] = de
        ok = ok and de <= 1e-6
        result["passed"] = bool(ok)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("matrix")
    p.add_argument("solution")
    p.add_argument("--tol",type=float,default=1e-8)
    p.add_argument("--direct",action="store_true")
    a=p.parse_args()
    result=check(a.matrix,a.solution,a.tol,a.direct)
    print(json.dumps(result))
    sys.exit(0 if result["passed"] else 1)
