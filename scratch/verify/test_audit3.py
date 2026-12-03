"""Soundness test for audit3.py against enumeration (same checks as test_audit2.py).
Usage: python test_audit3.py <ckpt name> <depth> <k> <budget>"""
import os, sys, itertools, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit3 import AuditN, load, PAT
from cg.model import GPT
from cg.config import Config
torch.set_default_dtype(torch.float64)

name, depth, k, budget = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sd = load(name)
g = GPT(Config(d_model=64, n_layers=depth, n_heads=2, vocab_size=4, max_seq_len=24, seed=1)); g.load_state_dict(sd); g.eval().double()
# the reference applies RoPE in float32 even in double mode (x.float()); the audit bounds the exact model,
# so the reference here applies RoPE in float64 (otherwise differences of ~1e-7 in P(2) show up)
def rope64(self, x):
    B_, H_, T_, D_ = x.size()
    j = torch.arange(0, D_ // 2, dtype=torch.float64); inv = self.rope_base ** (-2 * j / D_)
    ang = torch.outer(torch.arange(T_, dtype=torch.float64), inv)
    z = torch.view_as_complex(x.reshape(B_, H_, T_, D_ // 2, 2).contiguous()) * torch.polar(torch.ones_like(ang), ang)
    return torch.view_as_real(z).reshape(B_, H_, T_, D_)
import cg.model as cm; cm.CausalMultiheadAttention.apply_rope = rope64
# nn.RMSNorm with eps=None uses the eps of the input dtype; the trained (float32) model and the audit use float32 eps
for m in g.modules():
    if isinstance(m, torch.nn.RMSNorm): m.eps = torch.finfo(torch.float32).eps
A = AuditN(sd, depth); allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in PAT]
r = A.run(allowed, float(os.environ.get('TARGET', 0.8)), 'lo', budget=budget, keep_leaves=True)
print(f'run: {r["verdict"]} [{r["lo"]:.4f}, {r["hi"]:.4f}] cells {r["cells"]} evals {r["evals"]}')
X = torch.tensor([[3] + list(c) + PAT for c in itertools.product(range(3), repeat=k)])
with torch.no_grad(): P = torch.softmax(g(X)[:, -1], -1)[:, 2]
bad = uncovered = members = share_bad = 0
for i, toks in enumerate(X.tolist()):
    inside = []
    for cell, ev in r['leaves']:
        if not all(cell.mask[j, t] for j, t in enumerate(toks)): continue
        ok = all(not ((A.L.alpha_of(toks, p) < clo - 1e-9).any() or (A.L.alpha_of(toks, p) > chi + 1e-9).any())
                 for p, (clo, chi) in cell.cons.items())
        if ok: inside.append(ev)
    if not inside: uncovered += 1; continue
    members += len(inside)
    for ev in inside:
        if not (ev['lo'] - 1e-9 <= P[i].item() <= ev['hi'] + 1e-9):
            bad += 1; worst = max(globals().get('worst', 0), ev['lo'] - P[i].item(), P[i].item() - ev['hi']); globals()['worst'] = worst
        for a in ev['A2'].values():
            for p, (lo, hi, info, parts) in a['boxes'].items():
                if len(info) != 1: continue
                _, alo, ahi, _ = info[0]; al = A.L.alpha_of(toks, p)
                if (al < alo - 1e-9).any() or (al > ahi + 1e-9).any(): share_bad += 1
print(f'strings {len(X)}, true P(2) in [{P.min():.4f}, {P.max():.4f}]; uncovered {uncovered}; memberships {members}; '
      f'P outside: {bad}; shares outside: {share_bad}')
print('largest violation', globals().get('worst', 0))
print('PASS' if bad == 0 and uncovered == 0 and share_bad == 0 else 'FAIL')
