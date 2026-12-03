"""Value-first view of a one-layer hard model: which outputs it can ever produce (dots), how much of
the model's own probability mass each takes, and suffix contexts that guarantee each output."""
import sys, numpy as np, torch
sys.path.insert(0,'scratch'); sys.path.insert(0,'scripts')
torch.set_grad_enabled(False)
from exact_classes import ExactSig, build
from extract_bfs import T
import audit_trigger as AT
from reads_spectrum import load_one_layer

def rle(s):
    out=[]; i=0
    while i<len(s):
        j=i
        while j<len(s) and s[j]==s[i]: j+=1
        out.append(f"{s[i]}^{j-i}" if j-i>2 else " ".join(str(s[i]) for _ in range(j-i))); i=j
    return " ".join(out) if out else "(anything)"

def run(which, seed, tol):
    m = load_one_layer(which, seed, 100_000, 128, 0.1)[1] if which.startswith('flipflop') else AT.load(which, seed)
    es=ExactSig(m); reps,delta=build(es); N=len(reps); ld=AT.label_dists(es)
    lab=np.array([es.own_label(r) for r in reps])
    centres=[]; dot_of={}
    for l in sorted(set(lab.tolist())):
        for i,c in enumerate(centres):
            if AT.tv(ld[l],c)<=tol: dot_of[l]=i; break
        else: dot_of[l]=len(centres); centres.append(ld[l])
    dot=np.array([dot_of[l] for l in lab.tolist()])
    D=np.full((3,N),-1)
    for (c,x),c2 in delta.items(): D[x,c]=c2
    L=np.array([len(r)-1 for r in reps])
    out=np.array([ld[l] for l in lab.tolist()]); out=out/out.sum(1,keepdims=True)
    vis=np.zeros((T,N)); vis[0,0]=1
    for t in range(T-1):
        for x in range(3):
            src=np.flatnonzero((vis[t]>0)&(D[x]>=0))
            np.add.at(vis[t+1], D[x,src], vis[t,src]*out[src,x])
    cum=np.cumsum(vis,0); tot=vis.sum(0)/T
    spread=[max(AT.tv(ld[l],centres[i]) for l in dot_of if dot_of[l]==i) for i in range(len(centres))]
    print(f"\n=== {which} seed {seed}: {N} exact classes, {len(set(lab.tolist()))} distinct table outputs reached, "
          f"{len(centres)} dots at tolerance {tol}")
    order=np.argsort([-tot[dot==i].sum() for i in range(len(centres))])
    for i in order:
        print(f"  dot {i}: {np.round(centres[i],3)}  share of positions (model's own measure) {tot[dot==i].sum():.2e}, "
              f"classes {int((dot==i).sum())}, spread {spread[i]:.4f}")
    leaves=[]; stack=[((), np.arange(N), np.ones(N))]; nodes=0
    while stack:
        s,F,W=stack.pop(); k=len(s); nodes+=1
        ok=(L<=23-k)&(F>=0)
        ds=set(dot[F[ok]].tolist()); mass=float(cum[23-k][ok]@W[ok])/T
        if len(ds)<=1 or k>=23 or nodes>20000:
            leaves.append((s,ds,mass,False)); continue
        if F[0]>=0: leaves.append((s,{int(dot[F[0]])},float(W[0])/T,True))
        for x in range(3):
            Dx=np.maximum(D[x],0); good=(D[x]>=0)
            F2=np.where(good,F[Dx],-1); W2=out[:,x]*W[Dx]*good
            stack.append(((x,)+s,F2,W2))
    print(f"  suffix contexts that fix the output: {len(leaves)} (tree nodes {nodes}); unresolved {sum(len(l[1])>1 for l in leaves)}")
    for i in order:
        mine=sorted([l for l in leaves if l[1]=={int(i)}], key=lambda l:-l[2])
        print(f"  -> dot {i} {np.round(centres[i],2)}: {len(mine)} contexts; depth {min([len(l[0]) for l in mine],default=0)}..{max([len(l[0]) for l in mine],default=0)}")
        for s,_,ms,anch in mine[:int(sys.argv[4]) if len(sys.argv)>4 else 8]:
            print(f"       {'BOS ' if anch else '... '}{rle(s)}    [{ms:.1e}]")

run(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
