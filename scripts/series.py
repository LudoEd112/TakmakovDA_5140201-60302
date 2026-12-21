import os, sys, json, math, shlex, subprocess, statistics, csv, fcntl
from pathlib import Path
from collections import defaultdict

mode=sys.argv[1]
root=Path("results")
matrix="data/poisson_512.csr"
methods=["pthread","openmp","c_mpi","python_mpi"]
sets={"threads":[(m,1,48) for m in methods[:2]],"c1":[("c_mpi",1,56)],
      "py1":[("python_mpi",1,56)],"c2":[("c_mpi",57,112)],"py2":[("python_mpi",57,112)]}
files=[root/(key+".jsonl") for key in sets]
def validate(r,m,w,tol=1e-8):
    if not (r["method"]==m and r["workers"]==w and r["n"]==262144 and r["nnz"]==1308672
            and r["tol"]==tol and r["maxit"]==10000 and r["converged"] is True
            and 0<=r["relative_residual"]<=tol and 0<r["seconds"]<math.inf):
        raise ValueError(r)

def run(m,w,variant="halo",verify=False):
    sol=str(root/(mode+"-"+os.getenv("SLURM_JOB_ID","local")+".txt"))
    if m in methods[:2]:
        os.environ["OMP_NUM_THREADS"]=str(w)
        cmd=["bin/cg_"+m,matrix,str(w)]
    else:
        cmd=shlex.split(os.environ["LAUNCHER"])+[str(w)]
        if m=="c_mpi":
            cmd+=["bin/baseline" if variant=="original" else "bin/cg_mpi"]
        else:
            cmd+=[sys.executable,"src/baseline.py" if variant=="original" else "src/cg_mpi.py"]
        cmd+=[matrix]
    tol="1e-10" if verify else "1e-8"
    cmd+=[tol,"10000",sol]
    out=subprocess.check_output(cmd,text=True)
    records=[json.loads(line) for line in out.splitlines() if line.startswith('{') and '"method"' in line]
    if len(records)!=1: raise ValueError(out)
    r=records[0]
    validate(r,m,w,float(tol))
    if verify:
        subprocess.run([sys.executable,"scripts/check.py",matrix,sol],check=True)
    r.update(matrix=Path(matrix).name,variant=variant,slurm_job_id=os.getenv("SLURM_JOB_ID",""),
             slurm_nodes=os.getenv("SLURM_JOB_NODELIST",""),launcher=os.getenv("LAUNCHER","") if m.endswith("mpi") else "")
    return r

def read(key):
    expected={(m,w,i) for m,a,b in sets[key] for w in range(a,b+1) for i in range(1,6)}
    path=root/(key+".jsonl")
    seen=set()
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line)
            t=(r["method"],r["workers"],r["repetition"])
            validate(r,*t[:2])
            if t not in expected or t in seen or r["matrix"]!=Path(matrix).name or r["variant"]!=("halo" if t[0].endswith("mpi") else "shared"):
                raise ValueError((path,t))
            seen.add(t)
    print(key,len(seen),"/",len(expected))
    return expected-seen

def save(path,r):
    # Atomic replacement leaves the preceding checkpoint intact on interruption.
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        if path.exists(): f.write(path.read_bytes())
        f.write((json.dumps(r)+"\n").encode())
    tmp.replace(path)
    print(json.dumps(r),flush=True)

if mode in sets:
    lock=(root/(mode+".lock")).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    missing=read(mode)
    for m,a,b in sets[mode]:
        for w in range(a,b+1):
            todo=[i for i in range(1,6) if (m,w,i) in missing]
            if not todo: continue
            v="halo" if m.endswith("mpi") else "shared"
            run(m,w,v)
            for i in todo:
                r=run(m,w,v)
                r["repetition"]=i
                save(root/(mode+".jsonl"),r)
    if read(mode): raise RuntimeError("Incomplete")
elif mode in ("quick","network"):
    path=root/(mode+".jsonl")
    path.write_text("")
    if mode=="quick":
        for m in methods[:2]:
            run(m,4,"shared",True)
            save(path,run(m,4,"shared"))
    for m in methods[2:]:
        for w in ([1,4] if mode=="quick" else [2]):
            variants=["original","halo"] if mode=="quick" else ["halo"]
            for v in variants:
                run(m,w,v,True)
            for i in range(3 if mode=="quick" else 1):
                for v in variants:
                    r=run(m,w,v)
                    r["repetition"]=i+1
                    save(path,r)
    for m in methods[2:]:
        for v in variants:
            times=defaultdict(list)
            for line in path.read_text().splitlines():
                r=json.loads(line)
                if r["method"]==m and r["variant"]==v: times[r["workers"]].append(r["seconds"])
            med={w:statistics.median(t) for w,t in times.items()}
            print(m,v,med,"speedup",med[1]/med[4] if mode=="quick" else "-")
elif mode in ("status","report"):
    missing=sum(len(read(k)) for k in sets)
    if mode=="status": sys.exit()
    if missing: raise RuntimeError(f"Missing {missing} measurements")
    subprocess.run([sys.executable,"scripts/analyze.py",*files],check=True)
    import report
