"""Classic offline autotuner (a competitor): per application (workflow), Bayesian optimisation over the
fixed stacks with N trial runs of the workflow each, in the line of HPC I/O autotuners (H5Tuner, CAPES,
Bayesian I/O tuning). Gaussian process with a Hamming kernel on the stack's one-hot encoding, expected
improvement; the first two trials are random. A trial run = the workflow's windows over the evaluation
schedules under one stack, each window a random repeat of its grid cell (measurement noise). The final
stack per workflow is the best measured one. Writes one row per window, as the other controllers.

    python3 compet_bo.py <node> <out.jsonl> [--budgets 5,10]
"""

import sys,os,math,json,random,collections; sys.path.insert(0,os.getcwd())
import numpy as np
import ablate_ssc as A, workload, e2e
R=os.environ["RES"]
STACKS=[(p,c,z) for p in("dram","disk") for c in(False,True) for z in("none","lz4","zstd")]
def onehot(s): return np.array([s[0]=="dram", s[1], s[2]=="none", s[2]=="lz4", s[2]=="zstd"],float)
def gp_ei(X,y,cand):
    if len(X)<2: return random.choice(cand)
    Xa=np.array([onehot(s) for s in X]); ya=np.log(np.array(y)); mu0=ya.mean(); ys=ya-mu0
    K=lambda a,b: np.exp(-np.sum(np.abs(a[:,None,:]-b[None,:,:]),axis=2)/1.5)
    Kxx=K(Xa,Xa)+1e-3*np.eye(len(Xa)); Ki=np.linalg.inv(Kxx)
    C=np.array([onehot(s) for s in cand]); Ks=K(C,Xa)
    mu=Ks@Ki@ys; var=np.clip(1-np.sum(Ks@Ki*Ks,axis=1),1e-9,None); sd=np.sqrt(var)
    best=ys.min(); z=(best-mu)/sd
    from math import erf
    Phi=0.5*(1+np.vectorize(erf)(z/np.sqrt(2))); phi=np.exp(-z*z/2)/np.sqrt(2*np.pi)
    ei=(best-mu)*Phi+sd*phi
    return cand[int(np.argmax(ei))]
def run(n,N,method,trials=20,rows=None):
    cell,_,_=A.grid_table(f"{R}/grid/grid_{n}.jsonl")
    reps=collections.defaultdict(list)
    for l in open(f"{R}/grid/grid_{n}.jsonl"):
        r=json.loads(l); c=r["composition"]; reps[(r["phase"],(c["placement"],c["cache"],c["indexer"],c["compression"]))].append(1e9 if r.get("failed_puts",0) else r["wall_s"])
    sched=[ph for s in range(101,111) for it in e2e.random_schedule(s,phases=workload.WF_PHASES).split(",") for ph in [it.split(":")[0]]*int(it.split(":")[1])]
    idx=lambda ph: A.DECLARED[ph]["searched_later"]=="yes"
    key=lambda ph,s:(s[0],s[1],idx(ph),s[2])
    bt={ph:min(t for (p,k),(t,l) in cell.items() if p==ph and not l and k[2]==idx(ph)) for ph in workload.WF_PHASES}
    fam=collections.defaultdict(list)
    for ph in sched: fam[workload.family(ph)].append(ph)
    out=[]
    for tr in range(trials):
        rng=random.Random(1000*tr+N); random.seed(1000*tr+N)
        pick={}
        for f,phs in fam.items():
            ok=[s for s in STACKS if all((ph,key(ph,s)) in reps for ph in set(phs))]
            X,y=[],[]
            for t in range(min(N,len(ok))):
                cand=[s for s in ok if s not in X]
                s=rng.choice(cand) if method=="random" else gp_ei(X,y,cand)
                X.append(s); y.append(sum(rng.choice(reps[(ph,key(ph,s))]) for ph in phs))
            pick[f]=X[int(np.argmin(y))]
        for j,ph in enumerate(sched):
            t,l=cell[(ph,key(ph,pick[workload.family(ph)]))]; out.append(10.0 if l else t/bt[ph])
            if rows is not None:
                s=pick[workload.family(ph)]
                rows.append({"variant":f"bo{N}","tuner_run":tr,"step":j,"phase":ph,"recommended":{"placement":s[0],"cache":s[1],"indexer":idx(ph),"compression":s[2]},"latency_s":0.0,"trial_runs_per_workflow":N})
    return 100*sum(x<=1.25 for x in out)/len(out), math.exp(sum(map(math.log,out))/len(out))



if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("node"); ap.add_argument("out"); ap.add_argument("--budgets",default="5,10")
    a=ap.parse_args(); workload.MEMORY_PHASES, workload.LEAVE_OUT = workload.WF_PHASES, "workflow"
    rows=[]
    for N in map(int,a.budgets.split(",")):
        acc,g=run(a.node,N,"bo",rows=rows); print(f"{a.node} bo{N}: {acc:.0f}% {g:.2f}x (mean over 20 tuner runs)")
    # seeds: rows follow the schedule order of seeds 101-110
    lens=[sum(int(it.split(":")[1]) for it in e2e.random_schedule(s,phases=workload.WF_PHASES).split(",")) for s in range(101,111)]
    with open(a.out,"w") as f:
        for N in map(int,a.budgets.split(",")):
            rs=[r for r in rows if r["variant"]==f"bo{N}"]; k=0
            while k < len(rs):                     # one block of schedules per tuner run
                for s,L in zip(range(101,111),lens):
                    for i in range(L):
                        r=dict(rs[k]); r["seed"]=s; r["step"]=i; f.write(json.dumps(r)+"\n"); k+=1
