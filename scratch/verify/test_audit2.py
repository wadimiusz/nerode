"""Soundness test for audit2.py (design doc 5.3): enumerate every string of the input set, and check that
(1) it lies in at least one leaf cell (mask + share constraints), and (2) its true P(2) lies inside the
interval of every leaf that contains it. Also: true layer-1 shares lie in the leaf's share boxes.
Usage: python test_audit2.py k budget [near]"""
import os, sys, itertools, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit2 import Audit, load, PAT
from cg.model import GPT
from cg.config import Config
torch.set_default_dtype(torch.float64)

sd = load(); k = int(sys.argv[1]); budget = int(sys.argv[2])
suf = PAT[:-1] + [2] if len(sys.argv) > 3 else PAT
g = GPT(Config(d_model=64, n_layers=2, n_heads=2, vocab_size=4, max_seq_len=24, seed=1)); g.load_state_dict(sd); g.eval().double()
A = Audit(sd); allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
target, mode = (0.8, 'lo') if len(sys.argv) <= 3 else (0.3, 'hi')
r = A.run(allowed, target, mode, budget=budget, keep_leaves=True)
print(f'run: {r["verdict"]} [{r["lo"]:.4f}, {r["hi"]:.4f}] cells {r["cells"]} evals {r["evals"]}')
leaves = r['leaves']
X = torch.tensor([[3] + list(c) + suf for c in itertools.product(range(3), repeat=k)])
with torch.no_grad(): P = torch.softmax(g(X)[:, -1], -1)[:, 2]
bad = 0; uncovered = 0; members = 0; share_bad = 0
for i, toks in enumerate(X.tolist()):
    inside = []
    for cell, ev in leaves:
        if not all(cell.mask[j, t] for j, t in enumerate(toks)): continue
        ok = True
        for p, (clo, chi) in cell.cons.items():
            a = A.L.alpha_of(toks, p)
            if (a < clo - 1e-9).any() or (a > chi + 1e-9).any(): ok = False; break
        if ok: inside.append(ev)
    if not inside: uncovered += 1; continue
    members += len(inside)
    for ev in inside:
        if not (ev['lo'] - 1e-9 <= P[i].item() <= ev['hi'] + 1e-9): bad += 1
        for p, (lo, hi, info, parts) in ev['boxes'].items():
            if len(info) != 1: continue
            t, alo, ahi, _ = info[0]
            a = A.L.alpha_of(toks, p)
            if (a < alo - 1e-9).any() or (a > ahi + 1e-9).any(): share_bad += 1
print(f'strings {len(X)}, true P(2) in [{P.min():.4f}, {P.max():.4f}]; uncovered {uncovered}; '
      f'(string, leaf) memberships {members}; P outside the leaf interval: {bad}; shares outside the box: {share_bad}')
print('PASS' if bad == 0 and uncovered == 0 and share_bad == 0 else 'FAIL')
