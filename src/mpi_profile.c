#define _POSIX_C_SOURCE 200809L
#include <mpi.h>
#define COMMON_MPI
#include "common.h"
static double allgather_seconds, allreduce_seconds, spmv_seconds;
static int inside_solver;

static double global_dot(double *x, double *y, int n) {
    double local = dot_rows(x, y, 0, n);
    double global;
    double start = inside_solver ? MPI_Wtime() : 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (inside_solver) allreduce_seconds += MPI_Wtime() - start;
    return global;
}
int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);int rank,size;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
    if(argc!=5){if(!rank) fprintf(stderr,"Usage: cg_mpi matrix.csr tolerance maxit solution.txt\n");MPI_Abort(MPI_COMM_WORLD,2);}
    double tol=tolerance(argv[2]);int maxit=integer(argv[3]);CSR full={0},a={0};
    /* Failures in root-only I/O must terminate all ranks. */
    if(!rank) full=read_csr(argv[1]);
    int n=full.n,nnz=full.nnz;MPI_Bcast(&n,1,MPI_INT,0,MPI_COMM_WORLD);MPI_Bcast(&nnz,1,MPI_INT,0,MPI_COMM_WORLD);
    if(size>n){if(!rank) fprintf(stderr,"Require processes <= rows\n");MPI_Abort(MPI_COMM_WORLD,2);}
    int *counts=mem(size,sizeof(int)),*displs=mem(size,sizeof(int)),*nzcounts=mem(size,sizeof(int)),*nzdispls=mem(size,sizeof(int));
    for(int k=0;k<size;k++){displs[k]=(long long)n*k/size;counts[k]=(long long)n*(k+1)/size-displs[k];}
    if(!rank) for(int k=0;k<size;k++){nzdispls[k]=full.rp[displs[k]];nzcounts[k]=full.rp[displs[k]+counts[k]]-nzdispls[k];}
    a.n=counts[rank];MPI_Scatter(nzcounts,1,MPI_INT,&a.nnz,1,MPI_INT,0,MPI_COMM_WORLD);
    a.rp=mem((size_t)a.n+1,sizeof(int));a.ci=mem(a.nnz,sizeof(int));a.v=mem(a.nnz,sizeof(double));a.b=mem(a.n,sizeof(double));
    MPI_Scatterv(full.rp,counts,displs,MPI_INT,a.rp,a.n,MPI_INT,0,MPI_COMM_WORLD);
    int offset=a.rp[0];for(int i=0;i<a.n;i++) a.rp[i]-=offset;a.rp[a.n]=a.nnz;
    MPI_Scatterv(full.ci,nzcounts,nzdispls,MPI_INT,a.ci,a.nnz,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Scatterv(full.v,nzcounts,nzdispls,MPI_DOUBLE,a.v,a.nnz,MPI_DOUBLE,0,MPI_COMM_WORLD);
    MPI_Scatterv(full.b,counts,displs,MPI_DOUBLE,a.b,a.n,MPI_DOUBLE,0,MPI_COMM_WORLD);
    if(!rank) release(&full);
    double *x=mem(a.n,sizeof(double)),*r=mem(a.n,sizeof(double)),*p=mem(a.n,sizeof(double)),*q=mem(a.n,sizeof(double)),*all=mem(n,sizeof(double));
    memcpy(r,a.b,a.n*sizeof(double));memcpy(p,r,a.n*sizeof(double));
    MPI_Barrier(MPI_COMM_WORLD);inside_solver=1;double start=MPI_Wtime(),rr=global_dot(r,r,a.n),bn=sqrt(rr),scale=bn>0?bn:1;int it=0;
    while(sqrt(rr)>tol*scale && it<maxit) {
        double phase = MPI_Wtime();
        MPI_Allgatherv(p,a.n,MPI_DOUBLE,all,counts,displs,MPI_DOUBLE,MPI_COMM_WORLD);
        allgather_seconds += MPI_Wtime() - phase;
        phase = MPI_Wtime();
        mv_rows(&a,all,q,0,a.n);
        spmv_seconds += MPI_Wtime() - phase;
        double pq=global_dot(p,q,a.n);if(!isfinite(pq)||pq<=0||!isfinite(rr)) MPI_Abort(MPI_COMM_WORLD,4);
        double alpha=rr/pq;for(int i=0;i<a.n;i++){x[i]+=alpha*p[i];r[i]-=alpha*q[i];}
        double nr=global_dot(r,r,a.n);it++;
        if(sqrt(nr)<=tol*scale){rr=nr;break;}
        double beta=nr/rr;for(int i=0;i<a.n;i++)p[i]=r[i]+beta*p[i];rr=nr;
    }
    double localtime = MPI_Wtime() - start;
    inside_solver = 0;
    // Use all phase times from the same rank for a consistent decomposition.
    struct { double seconds; int rank; } local = {localtime, rank}, slow;
    MPI_Allreduce(&local, &slow, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    double phase_times[3] = {allgather_seconds, allreduce_seconds, spmv_seconds};
    MPI_Bcast(phase_times, 3, MPI_DOUBLE, slow.rank, MPI_COMM_WORLD);
    double elapsed = slow.seconds;
    MPI_Allgatherv(x,a.n,MPI_DOUBLE,all,counts,displs,MPI_DOUBLE,MPI_COMM_WORLD);mv_rows(&a,all,q,0,a.n);
    for(int i=0;i<a.n;i++)q[i]-=a.b[i];
    double res=sqrt(global_dot(q,q,a.n))/scale;
    if(!isfinite(res)) MPI_Abort(MPI_COMM_WORLD,4);
    if (!rank) {
        save_x(argv[4],all,n);
        summary("c_mpi",n,nnz,size,it,elapsed,res,tol,maxit);
        double rest = elapsed - phase_times[0] - phase_times[1] - phase_times[2];
        printf("{\"profile\":true,\"workers\":%d,\"slow_rank\":%d,"
               "\"total_s\":%.9g,\"allgatherv_s\":%.9g,\"allreduce_s\":%.9g,"
               "\"spmv_s\":%.9g,\"other_s\":%.9g}\n",
               size, slow.rank, elapsed, phase_times[0], phase_times[1], phase_times[2], rest);
    }
    free(x);free(r);free(p);free(q);free(all);release(&a);free(counts);free(displs);free(nzcounts);free(nzdispls);
    MPI_Finalize();return res<=tol?0:3;
}
