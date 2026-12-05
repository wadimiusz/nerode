"""Check only (4.12.2026): does the TELESCOPING decomposition have slack?
Cell: fixed suffix, k free prefix positions. Reference string z*. For any z:
    P(z) - P(z*) = sum_i [P(h_i) - P(h_{i-1})],   h_i = (z_1..z_i, z*_{i+1}..z*_k)
term i changes ONLY position i; its context = positions < i (any tokens), positions > i at the reference.
D_i = max over contexts and both tokens of |P(.., t, ..) - P(.., t', ..)|  (max over the 3 output probabilities).
Here D_i is computed EXACTLY by enumerating contexts (not the method: a test of whether sum_i D_i <= delta at
all, and whether it stays bounded as k grows). Reference: the all-zeros prefix and a 'typical' one.
Usage: python telescope_check.py CKPT T SUFFIX [SUFFIX ...]"""
import sys, os, itertools, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blind_search import load_ckpt
from truth_spec import model
torch.set_grad_enabled(False)
sd = load_ckpt(sys.argv[1]); T = int(sys.argv[2]); g = model(sd)

def probs(X):
    out = []
    for b in range(0, len(X), 4096): out.append(torch.softmax(g(X[b:b + 4096])[:, -1], -1)[:, :3])
    return torch.cat(out)

for suf in sys.argv[3:]:
    s = [int(c) for c in suf]; k = T - len(s)
    for ref_name, ref in (('zeros', [0] * k), ('1s', [1] * k)):
        D = []
        for i in range(k):                                   # position i+1 changes; contexts: positions 1..i free
            ctx = torch.tensor(list(itertools.product(range(3), repeat=i))) if i else torch.zeros(1, 0, dtype=torch.long)
            Ps = []
            for t in range(3):
                X = torch.cat([torch.full((len(ctx), 1), 3), ctx, torch.full((len(ctx), 1), t),
                               torch.tensor([ref[i + 1:] + s] * len(ctx)).reshape(len(ctx), -1)], 1)
                Ps.append(probs(X))
            P = torch.stack(Ps)                              # (3 tokens, contexts, 3)
            D.append(float((P.max(0).values - P.min(0).values).max()))
        X = torch.cat([torch.full((3 ** k, 1), 3), torch.tensor(list(itertools.product(range(3), repeat=k))),
                       torch.tensor([s] * 3 ** k)], 1) if k <= 11 else None
        spread = float((probs(X).max(0).values - probs(X).min(0).values).max()) if X is not None else float('nan')
        print(f'T={T} ..{suf} k={k} ref={ref_name}: sum D = {sum(D):.4f}  (true spread {spread:.4f})  D by position: {" ".join(f"{d:.4f}" for d in D)}', flush=True)
