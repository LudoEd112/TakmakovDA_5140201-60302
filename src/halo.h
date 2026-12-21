/* One request list per owner. Global CSR column indices are preserved. */
typedef struct {
    int nr,ns,nreq,first,len;
    int *recv_idx,*send_idx;
    double *recv,*send;
    MPI_Request *req;
} Halo;

static Halo plan(const CSR *a,int n,int rank,int size,int *start,int *count){
    Halo h={0};
    h.first=start[rank]; h.len=a->n;
    int *need=mem(size,sizeof(int)), *give=mem(size,sizeof(int));
    int *rd=mem(size,sizeof(int)), *sd=mem(size,sizeof(int));
    unsigned char *seen=mem(n,1);
    for(int i=0;i<a->nnz;i++) seen[a->ci[i]]=1;
    h.recv_idx=mem(a->nnz,sizeof(int));
    for(int k=0;k<size;k++){
        rd[k]=h.nr;
        if(k!=rank) for(int j=start[k];j<start[k]+count[k];j++)
            if(seen[j]) h.recv_idx[h.nr++]=j;
        need[k]=h.nr-rd[k];
    }
    free(seen);
    MPI_Alltoall(need,1,MPI_INT,give,1,MPI_INT,MPI_COMM_WORLD);
    for(int k=0;k<size;k++){
        if(give[k]>INT_MAX-h.ns) die("Halo too large");
        sd[k]=h.ns; h.ns+=give[k];
    }
    h.send_idx=mem(h.ns,sizeof(int));
    MPI_Alltoallv(h.recv_idx,need,rd,MPI_INT,h.send_idx,give,sd,MPI_INT,MPI_COMM_WORLD);
    h.send=mem(h.ns,sizeof(double)); h.recv=mem(h.nr,sizeof(double));
    h.req=mem(2*size,sizeof(MPI_Request));
    for(int k=0;k<size;k++){
        if(need[k]) MPI_Recv_init(h.recv+rd[k],need[k],MPI_DOUBLE,k,17,MPI_COMM_WORLD,&h.req[h.nreq++]);
        if(give[k]) MPI_Send_init(h.send+sd[k],give[k],MPI_DOUBLE,k,17,MPI_COMM_WORLD,&h.req[h.nreq++]);
    }
    free(need); free(give); free(rd); free(sd);
    return h;
}
static void exchange(Halo *h,double *p,double *all){
    for(int i=0;i<h->ns;i++) h->send[i]=p[h->send_idx[i]-h->first];
    if(h->nreq) MPI_Startall(h->nreq,h->req);
    memcpy(all+h->first,p,h->len*sizeof(double));
    if(h->nreq) MPI_Waitall(h->nreq,h->req,MPI_STATUSES_IGNORE);
    for(int i=0;i<h->nr;i++) all[h->recv_idx[i]]=h->recv[i];
}
static void close_plan(Halo *h){
    for(int i=0;i<h->nreq;i++) MPI_Request_free(&h->req[i]);
    free(h->req); free(h->recv); free(h->send); free(h->recv_idx); free(h->send_idx);
}
