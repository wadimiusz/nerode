"""Check only (3.12.2026): how many distinct layer-1 share patterns (own token x rounded shares) occur at each position over ALL strings of length T; are both heads hard (one token type > 0.99)?"""
import sys, itertools, torch
sys.path.insert(0,'.')
from blind_search import load_ckpt
from alpha import Layer1
sd=load_ckpt('../../blind/1425f0bb.pt'); L=Layer1(sd)
T=9
X=torch.tensor([[3]+list(c) for c in itertools.product(range(3),repeat=T)])
for p in range(1,T+1):
    # alpha by token type at position p for every string (exact), then distinct (own token, rounded alpha)
    A={}
    for tp in range(3):
        S=L.scores(p,tp)                                  # (H, p+1, 4)
        sel=X[:,p]==tp; Xs=X[sel][:, :p+1]
        s=torch.stack([S[h][torch.arange(p+1)[None,:].expand(len(Xs),-1), Xs] for h in range(2)],1)  # (N,H,p+1)
        w=torch.softmax(s,-1)
        a=torch.zeros(len(Xs),2,4); a.scatter_add_(2, Xs[:,None,:].expand(-1,2,-1), w)
        A[tp]=a
    hard=sum(int((a.max(2).values>0.99).all(1).sum()) for a in A.values())
    ndist=sum(len({tuple((x*100).round().int().flatten().tolist()) for x in a}) for a in A.values())
    print(f'p={p}: strings {len(X)}, distinct layer-1 share patterns (rounded 0.01) {ndist}, strings where both heads have one type >0.99: {hard}')
