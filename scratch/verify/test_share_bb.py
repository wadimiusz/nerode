"""Soundness test for share_bb (design doc 5.3): every string of the window cell lies in some leaf (mask + share
constraints), and its true three probabilities lie inside the bounds of every leaf that contains it.
Usage: python test_share_bb.py T suffix budget"""
import sys, itertools, torch
sys.path.insert(0, '.')
from search import Search, Cell, ff_state, load
from share_bb import settle
from truth_spec import model, probs
sd = load(); T = int(sys.argv[1]); suf = sys.argv[2]; budget = int(sys.argv[3])
S = Search(sd, delta=0.1); S.sd_raw = sd
mask = torch.zeros(T + 1, 4, dtype=torch.bool); mask[0, 3] = True; mask[1:, :3] = True
S.prepare(Cell(mask))
m = mask.clone()
for i, t in enumerate(suf[::-1]): m[T - i] = False; m[T - i, int(t)] = True
st, _ = ff_state(m)
out, leaves, ne, ok = settle(S, Cell(m), st, budget)
print('settle:', out, 'evals', ne, flush=True)
k = T - len(suf)
X = torch.tensor([list(c) + [int(x) for x in suf] for c in itertools.product(range(3), repeat=k)])
P = probs(model(sd), X)
uncovered = bad = members = 0
for i, row in enumerate(X.tolist()):
    toks = [3] + row; inside = []
    for c, ev, v in leaves:
        if not all(c.mask[j, t] for j, t in enumerate(toks)): continue
        okc = True
        for p, (clo, chi) in c.cons.items():
            a = S.L.alpha_of(toks, p)
            if (a < clo - 1e-9).any() or (a > chi + 1e-9).any(): okc = False; break
        if okc: inside.append(ev)
    if not inside: uncovered += 1; continue
    members += len(inside)
    for ev in inside:
        if ((P[i] < ev['plo'] - 1e-9) | (P[i] > ev['phi'] + 1e-9)).any(): bad += 1
print(f'strings {len(X)}, uncovered {uncovered}, memberships {members}, outside bounds {bad}')
print('PASS' if uncovered == 0 and bad == 0 else 'FAIL')
