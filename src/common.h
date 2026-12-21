#ifndef COMMON_H
#define COMMON_H
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <limits.h>
typedef struct { int n, nnz; int *rp, *ci; double *v, *b; } CSR;
static void die(const char *s) { fprintf(stderr, "%s\n", s);
#ifdef COMMON_MPI
MPI_Abort(MPI_COMM_WORLD,2);
#endif
exit(2); }
static void *mem(size_t n, size_t s) { void *p=calloc(n?n:1,s); if(!p) die("Out of memory"); return p; }
static int integer(const char *s) { char *e; long v=strtol(s,&e,10); if(*e || v<1 || v>INT_MAX) die("Expected positive integer"); return (int)v; }
static double tolerance(const char *s) { char *e; double v=strtod(s,&e); if(*e || !isfinite(v) || v<=0 || v>=1) die("Expected 0 < tolerance < 1"); return v; }
static void release(CSR *a) { free(a->rp);free(a->ci);free(a->v);free(a->b); }
/* Format: n nnz, rowptr[n+1], colidx[nnz], values[nnz], b[n]. */
static CSR read_csr(const char *path) {
    CSR a; FILE *f=fopen(path,"r"); if(!f) die("Cannot open CSR file");
    if(fscanf(f,"%d%d",&a.n,&a.nnz)!=2 || a.n<1 || a.nnz<1 || a.n==INT_MAX) die("Bad CSR header");
    a.rp=mem((size_t)a.n+1,sizeof(int)); a.ci=mem(a.nnz,sizeof(int));
    a.v=mem(a.nnz,sizeof(double)); a.b=mem(a.n,sizeof(double));
    for(int i=0;i<=a.n;i++) if(fscanf(f,"%d",a.rp+i)!=1) die("Bad rowptr");
    if(a.rp[0]!=0 || a.rp[a.n]!=a.nnz) die("Bad rowptr bounds");
    for(int i=0;i<a.n;i++) if(a.rp[i]<0 || a.rp[i]>a.rp[i+1]) die("Bad rowptr order");
    for(int i=0;i<a.nnz;i++) if(fscanf(f,"%d",a.ci+i)!=1 || a.ci[i]<0 || a.ci[i]>=a.n) die("Bad column");
    for(int i=0;i<a.nnz;i++) if(fscanf(f,"%lf",a.v+i)!=1 || !isfinite(a.v[i])) die("Bad value");
    for(int i=0;i<a.n;i++) if(fscanf(f,"%lf",a.b+i)!=1 || !isfinite(a.b[i])) die("Bad rhs");
    char extra[2]; if(fscanf(f,"%1s",extra)==1) die("Extra CSR data"); fclose(f); return a;
}
static void mv_rows(const CSR *a,const double *x,double *y,int lo,int hi) {
    for(int i=lo;i<hi;i++){ double s=0; for(int k=a->rp[i];k<a->rp[i+1];k++) s+=a->v[k]*x[a->ci[k]]; y[i]=s; }
}
static double dot_rows(const double *x,const double *y,int lo,int hi) { double s=0; for(int i=lo;i<hi;i++) s+=x[i]*y[i]; return s; }
static double seconds(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }
static void save_x(const char *path,const double *x,int n) { FILE *f=fopen(path,"w"); if(!f) die("Cannot write solution"); for(int i=0;i<n;i++) fprintf(f,"%.17g\n",x[i]); if(fclose(f)) die("Cannot close solution"); }
static void summary(const char *method,int n,int nnz,int p,int it,double sec,double res,double tol,int maxit) {
    printf("{\"method\":\"%s\",\"n\":%d,\"nnz\":%d,\"workers\":%d,\"iterations\":%d,\"seconds\":%.17g,\"relative_residual\":%.17g,\"converged\":%s,\"tol\":%.17g,\"maxit\":%d}\n",method,n,nnz,p,it,sec,res,res<=tol?"true":"false",tol,maxit);
}
#endif
