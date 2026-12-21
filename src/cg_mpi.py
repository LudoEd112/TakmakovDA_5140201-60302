from __future__ import print_function
import sys
from halo import Halo
import json
import math
import numpy as np
from scipy.sparse import csr_matrix
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()


def fail(message):
    sys.stderr.write(str(message) + "\n")
    comm.Abort(2)


def load(path):
    with open(path) as f:
        n, nz = map(int, f.readline().split())
        raw = np.fromfile(f, dtype=np.float64, sep=" ")
    if n < 1 or nz < 1 or n >= 2147483647 or nz >= 2147483647:
        raise ValueError("Bad CSR dimensions")
    if raw.size != n + 1 + nz + nz + n or not np.all(np.isfinite(raw)):
        raise ValueError("Bad CSR length or nonfinite data")
    rraw, craw = raw[:n+1], raw[n+1:n+1+nz]
    if np.any(rraw != np.floor(rraw)) or np.any(craw != np.floor(craw)):
        raise ValueError("Noninteger CSR indices")
    if rraw[0] != 0 or rraw[-1] != nz or np.any(np.diff(rraw) < 0):
        raise ValueError("Bad rowptr")
    if np.any(craw < 0) or np.any(craw >= n):
        raise ValueError("Bad columns")
    rp, ci = rraw.astype(np.int32), craw.astype(np.int32)
    values = raw[n+1+nz:n+1+2*nz].copy()
    b = raw[n+1+2*nz:].copy()
    return n, nz, rp, ci, values, b


def gdot(x, y):
    local = np.array([np.dot(x, y)], dtype=np.float64)
    result = np.empty(1, dtype=np.float64)
    comm.Allreduce(local, result, op=MPI.SUM)
    return float(result[0])


def main():
    if len(sys.argv) != 5:
        fail("Usage: python cg_mpi.py matrix.csr tolerance maxit solution.txt")
    tol, maxit = float(sys.argv[2]), int(sys.argv[3])
    if not (0 < tol < 1) or maxit < 1:
        fail("Bad solver parameters")
    full = load(sys.argv[1]) if rank == 0 else None
    n, nz = comm.bcast(full[:2] if rank == 0 else None, root=0)
    if size > n:
        fail("Require processes <= rows")
    displs = np.array([n*k//size for k in range(size)], dtype=np.int32)
    counts = np.array([n*(k+1)//size-n*k//size for k in range(size)], dtype=np.int32)
    nzcounts = nzdispls = None
    if rank == 0:
        rp, ci, values, b = full[2:]
        nzdispls = rp[displs].astype(np.int32)
        nzcounts = (rp[displs+counts]-nzdispls).astype(np.int32)
    local_n = int(counts[rank])
    nzbuf = np.empty(1, dtype=np.int32)
    comm.Scatter([nzcounts, MPI.INT] if rank == 0 else None, nzbuf, root=0)
    local_nz = int(nzbuf[0])
    local_rp = np.empty(local_n+1, dtype=np.int32)
    local_ci = np.empty(local_nz, dtype=np.int32)
    local_v = np.empty(local_nz, dtype=np.float64)
    local_b = np.empty(local_n, dtype=np.float64)
    comm.Scatterv([rp, counts, displs, MPI.INT] if rank == 0 else None, local_rp[:-1], root=0)
    local_rp[:-1] -= local_rp[0]
    local_rp[-1] = local_nz
    comm.Scatterv([ci, nzcounts, nzdispls, MPI.INT] if rank == 0 else None, local_ci, root=0)
    comm.Scatterv([values, nzcounts, nzdispls, MPI.DOUBLE] if rank == 0 else None, local_v, root=0)
    comm.Scatterv([b, counts, displs, MPI.DOUBLE] if rank == 0 else None, local_b, root=0)
    if rank == 0:
        del full, rp, ci, values, b
    a = csr_matrix((local_v, local_ci, local_rp), shape=(local_n, n))
    x = np.zeros(local_n, dtype=np.float64)
    r = local_b.copy()
    p = r.copy()
    all_p = np.empty(n, dtype=np.float64)
    halo = Halo(comm, local_ci, displs, counts)
    comm.Barrier()
    start = MPI.Wtime()
    rr = gdot(r, r)
    scale = math.sqrt(rr) if rr > 0 else 1.0
    it = 0
    while math.sqrt(rr) > tol*scale and it < maxit:
        halo.exchange(p, all_p)
        q = a.dot(all_p)
        pq = gdot(p, q)
        if not np.isfinite(pq) or pq <= 0 or not np.isfinite(rr):
            fail("CG breakdown: require SPD matrix and finite arithmetic")
        alpha = rr/pq
        x += alpha*p
        r -= alpha*q
        nr = gdot(r, r)
        it += 1
        if math.sqrt(nr) <= tol*scale:
            rr = nr
            break
        p *= nr/rr
        p += r
        rr = nr
    elapsed = comm.reduce(MPI.Wtime()-start, op=MPI.MAX, root=0)
    halo.close()
    comm.Allgatherv(x, [all_p, counts, displs, MPI.DOUBLE])
    residual = a.dot(all_p)-local_b
    res = math.sqrt(gdot(residual, residual))/scale
    if not np.isfinite(res):
        fail("Nonfinite residual")
    if rank == 0:
        np.savetxt(sys.argv[4], all_p, fmt="%.17g")
        print(json.dumps(dict(method="python_mpi", n=n, nnz=nz, workers=size,
              iterations=it, seconds=elapsed, relative_residual=res,
              converged=bool(res <= tol), tol=tol, maxit=maxit)))
    return 0 if res <= tol else 3


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        fail(exc)
    sys.exit(code)
