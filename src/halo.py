import numpy as np
from mpi4py import MPI

class Halo:
    def __init__(self, comm, columns, starts, counts):
        rank = comm.Get_rank()
        self.start = int(starts[rank])
        self.stop = self.start + int(counts[rank])
        self.indices = np.unique(columns[(columns < self.start) | (columns >= self.stop)])
        owners = np.searchsorted(starts, self.indices, side='right') - 1
        need = np.bincount(owners, minlength=len(starts)).astype(np.int32)
        give = np.empty_like(need)
        comm.Alltoall(need, give)
        rd = (need.cumsum()-need).astype(np.int32)
        sd = (give.cumsum()-give).astype(np.int32)
        self.outgoing = np.empty(int(give.sum()), dtype=np.int32)
        comm.Alltoallv([self.indices, need, rd, MPI.INT], [self.outgoing, give, sd, MPI.INT])
        self.outgoing -= self.start
        self.send = np.empty(len(self.outgoing))
        self.recv = np.empty(len(self.indices))
        self.requests = []
        for k in range(len(starts)):
            if need[k]:
                self.requests.append(comm.Recv_init(self.recv[rd[k]:rd[k]+need[k]], k, 17))
            if give[k]:
                self.requests.append(comm.Send_init(self.send[sd[k]:sd[k]+give[k]], k, 17))

    def exchange(self, p, vector):
        self.send[:] = p[self.outgoing]
        if self.requests:
            MPI.Prequest.Startall(self.requests)
        vector[self.start:self.stop] = p
        if self.requests:
            MPI.Request.Waitall(self.requests)
        vector[self.indices] = self.recv

    def close(self):
        for req in self.requests:
            req.Free()
