import sys, numpy as np, torch
sys.path.insert(0,'scratch'); sys.path.insert(0,'scripts')
torch.set_grad_enabled(False)
from exact_classes import ExactSig, build
from extract_bfs import T
import audit_trigger as AT
from reads_spectrum import load_one_layer
which, seed = sys.argv[1], int(sys.argv[2])
m = load_one_layer(which, seed, 100_000, 128, 0.1)[1] if which.startswith('flipflop') else AT.load(which, seed)
es=ExactSig(m); sc=es.sc; NAME="012B"
def ranges(ds):
    out=[]; i=0
    while i<len(ds):
        j=i
        while j+1<len(ds) and ds[j+1]==ds[j]+1: j+=1
        out.append(f"{ds[i]}" if i==j else f"{ds[i]}-{ds[j]}"); i=j+1
    return ",".join(out)
print(f"=== {which} seed {seed}: priority lists (token: distances), highest first; atoms below every BOS distance are cut")
for h in range(2):
    for a in range(3):
        atoms=[(sc[h,a,x,d],x,d) for x in range(4) for d in range(24) if not (x!=3 and d==0 and x!=a)]
        atoms.sort(key=lambda t:-t[0])
        runs=[]; 
        for s,x,d in atoms:
            if runs and runs[-1][0]==x: runs[-1][1].append(d)
            else: runs.append([x,[d]])
        txt=" > ".join(f"{NAME[x]}:{ranges(sorted(ds))}" if len(ds)>1 else f"{NAME[x]}:{ds[0]}" for x,ds in runs[:int(sys.argv[3])])
        print(f" head {h}, query {a}: {len(runs)} runs; top score {atoms[0][0]:.0f}; {txt}")
if len(sys.argv)>4:
    reps,delta=build(es); N=len(reps); ld=AT.label_dists(es)
    lab=[es.own_label(r) for r in reps]
    cents=[]; dof={}
    for l in sorted(set(lab)):
        for i,c in enumerate(cents):
            if AT.tv(ld[l],c)<=0.005: dof[l]=i; break
        else: dof[l]=len(cents); cents.append(ld[l])
    dot=np.array([dof[l] for l in lab]); out=np.array([ld[l] for l in lab]); out/=out.sum(1,keepdims=True)
    D=np.full((3,N),-1)
    for (c,x),c2 in delta.items(): D[x,c]=c2
    K=24; S=K+1               # cell = distance to the most recent 2 (K = no 2 yet)
    def step(s,x):
        return 0 if x==2 else (K if s==K else min(s+1,K))
    mass=np.zeros((S,len(cents))); cur={(0,K):1.0}
    for t in range(T):
        nxt={}
        for (c,s),p in cur.items():
            mass[s,dot[c]]+=p
            if t<T-1:
                for x in range(3):
                    if D[x,c]>=0:
                        k=(int(D[x,c]),step(s,x)); nxt[k]=nxt.get(k,0)+p*out[c,x]
        cur=nxt
    mass/=T
    print("dots:", [np.round(c,3).tolist() for c in cents])
    print("cells by distance to the most recent 2: share of positions, split between dots")
    tot=0; bad=0
    for s in range(S):
        mm=mass[s]
        if mm.sum()<1e-9: continue
        fr=mm/mm.sum(); pred=1 if s<=14 else 0
        bad+=mm[1-pred]; tot+=mm.sum()
        print(f"   d2={'none' if s==K else s}: {mm.sum():.2e} [" + " ".join(f"{v:.4f}" for v in fr)+"]")
    print(f"phrase 'B-like iff a 2 occurred within the last 14 symbols': disagrees on {bad:.2e} of positions (total {tot:.3f})")
