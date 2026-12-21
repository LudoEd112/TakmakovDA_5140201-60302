#define _GNU_SOURCE
#include "common.h"
#ifdef USE_PTHREAD
#include <pthread.h>
#include <sched.h>
#else
#include <omp.h>
#endif
enum { MATVEC, DOT, UPDATE, DIRECTION, STOP };
static CSR A;
static int workers;
static double *u,*v,*w,*z,scalar;
#ifdef USE_PTHREAD
static int job;
static pthread_barrier_t begin_barrier,end_barrier;
static pthread_t *threads;
static double *partial;
static int *ids;
static void *worker(void *arg) {
    int id=*(int*)arg, lo=(long long)A.n*id/workers, hi=(long long)A.n*(id+1)/workers;
    if(getenv("LAB_PIN")) {
        cpu_set_t allowed,one;int cpus[CPU_SETSIZE],count=0;
        if(sched_getaffinity(0,sizeof(allowed),&allowed)) die("Cannot read CPU affinity");
        for(int k=0;k<CPU_SETSIZE;k++) if(CPU_ISSET(k,&allowed)) cpus[count++]=k;
        if(workers>count) die("More workers than allowed CPUs; unset LAB_PIN only for correctness tests");
        CPU_ZERO(&one);CPU_SET(cpus[(long long)id*count/workers],&one);
        if(pthread_setaffinity_np(pthread_self(),sizeof(one),&one)) die("Cannot pin pthread");
    }
    for(;;) {
        pthread_barrier_wait(&begin_barrier);
        if(job==STOP) break;
        if(job==MATVEC) mv_rows(&A,u,v,lo,hi);
        else if(job==DOT) partial[id]=dot_rows(u,v,lo,hi);
        else if(job==UPDATE) for(int i=lo;i<hi;i++){u[i]+=scalar*v[i];w[i]-=scalar*z[i];}
        else if(job==DIRECTION) for(int i=lo;i<hi;i++) u[i]=v[i]+scalar*u[i];
        pthread_barrier_wait(&end_barrier);
    }
    return NULL;
}
static void setup(void) {
    threads=mem(workers,sizeof(*threads)); ids=mem(workers,sizeof(int)); partial=mem(workers,sizeof(double));
    if(pthread_barrier_init(&begin_barrier,NULL,workers+1) || pthread_barrier_init(&end_barrier,NULL,workers+1)) die("Barrier init failed");
    for(int i=0;i<workers;i++){ids[i]=i; if(pthread_create(threads+i,NULL,worker,ids+i)) die("pthread_create failed");}
}
static double dispatch(int op) {
    job=op; pthread_barrier_wait(&begin_barrier); pthread_barrier_wait(&end_barrier);
    double s=0; if(op==DOT) for(int i=0;i<workers;i++) s+=partial[i]; return s;
}
static void teardown(void) {
    job=STOP; pthread_barrier_wait(&begin_barrier);
    for(int i=0;i<workers;i++) pthread_join(threads[i],NULL);
    pthread_barrier_destroy(&begin_barrier); pthread_barrier_destroy(&end_barrier);
    free(threads);free(ids);free(partial);
}
#else
static void setup(void) {
    omp_set_dynamic(0); omp_set_num_threads(workers);
    int actual=0;
    #pragma omp parallel
    {
        #pragma omp single
        actual=omp_get_num_threads();
    }
    if(actual!=workers) die("OpenMP did not supply requested thread count");
}
static void teardown(void) {}
static double dispatch(int op) {
    double s=0;
    if(op==MATVEC) {
        #pragma omp parallel for schedule(static)
        for(int i=0;i<A.n;i++) mv_rows(&A,u,v,i,i+1);
    } else if(op==DOT) {
        #pragma omp parallel for reduction(+:s) schedule(static)
        for(int i=0;i<A.n;i++) s+=u[i]*v[i];
    } else if(op==UPDATE) {
        #pragma omp parallel for schedule(static)
        for(int i=0;i<A.n;i++){u[i]+=scalar*v[i];w[i]-=scalar*z[i];}
    } else {
        #pragma omp parallel for schedule(static)
        for(int i=0;i<A.n;i++) u[i]=v[i]+scalar*u[i];
    }
    return s;
}
#endif
static double dot(double *a,double *b) {u=a;v=b;return dispatch(DOT);}
static void mv(double *a,double *b) {u=a;v=b;dispatch(MATVEC);}
int main(int argc,char **argv) {
    if(argc!=6) die("Usage: solver matrix.csr workers tolerance maxit solution.txt");
    A=read_csr(argv[1]);workers=integer(argv[2]);double tol=tolerance(argv[3]);int maxit=integer(argv[4]);
    double *x=mem(A.n,sizeof(double)),*r=mem(A.n,sizeof(double)),*p=mem(A.n,sizeof(double)),*q=mem(A.n,sizeof(double));
    memcpy(r,A.b,A.n*sizeof(double));memcpy(p,r,A.n*sizeof(double));setup();
    double start=seconds(),rr=dot(r,r),bn=sqrt(rr),scale=bn>0?bn:1;int it=0;
    while(sqrt(rr)>tol*scale && it<maxit) {
        mv(p,q);double pq=dot(p,q);
        if(!isfinite(pq) || pq<=0 || !isfinite(rr)) die("CG breakdown: require SPD matrix and finite arithmetic");
        scalar=rr/pq;u=x;v=p;w=r;z=q;dispatch(UPDATE);
        double nr=dot(r,r);it++;
        if(sqrt(nr)<=tol*scale){rr=nr;break;}
        scalar=nr/rr;u=p;v=r;dispatch(DIRECTION);rr=nr;
    }
    double elapsed=seconds()-start;
    mv(x,q);for(int i=0;i<A.n;i++) q[i]-=A.b[i];double res=sqrt(dot(q,q))/scale;
    if(!isfinite(res)) die("Nonfinite residual");
    save_x(argv[5],x,A.n);
#ifdef USE_PTHREAD
    summary("pthread",A.n,A.nnz,workers,it,elapsed,res,tol,maxit);
#else
    summary("openmp",A.n,A.nnz,workers,it,elapsed,res,tol,maxit);
#endif
    teardown();free(x);free(r);free(p);free(q);release(&A);return res<=tol?0:3;
}
