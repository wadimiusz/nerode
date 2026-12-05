"""Where does precision get lost (3.12.2026)? For one window cell (fixed suffix, free prefix), compare the method's
boxes (audit2.evaluate, weights only) with the TRUE range over all strings of the window (forward passes; check only,
small windows). Stages at the last position: layer-1 state, layer-2 shares per position, layer-2 attention output,
input of the layer-2 MLP block (= state + attention), state after the layer-2 MLP, probabilities.
Usage: python stage_diag.py CKPT T SUFFIX [SUFFIX ...]"""
import sys, os, math, itertools, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blind_search import load_ckpt
from search import Search, Cell, ff_state
from soft import SoftSearch
if os.environ.get('SOFT'): Search = SoftSearch
from truth_spec import model
torch.set_default_dtype(torch.float64)

path, T = sys.argv[1], int(sys.argv[2])
sd = load_ckpt(path); S = Search(sd, delta=0.1); S.sd_raw = sd; g = model(sd)
rec = {}
def sdpa(Q, K, V, is_causal=True):
    n = Q.shape[-2]; s = Q @ K.transpose(-1, -2) / math.sqrt(Q.shape[-1])
    s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), -float('inf'))
    a = torch.softmax(s, -1); rec.setdefault('att', []).append(a[:, :, -1]); rec.setdefault('sc', []).append(s[:, :, -1]); return a @ V
F.scaled_dot_product_attention = sdpa
g.blocks[0].register_forward_hook(lambda m, i, o: rec.__setitem__('r1', o[:, -1].detach()))
g.blocks[1].attn.register_forward_hook(lambda m, i, o: rec.__setitem__('a2', o[:, -1].detach()))
g.blocks[1].register_forward_hook(lambda m, i, o: rec.__setitem__('r2', o[:, -1].detach()))
mask = torch.zeros(T + 1, 4, dtype=torch.bool); mask[0, 3] = True; mask[1:, :3] = True
S.prepare(Cell(mask))

def w(lo, hi): return f'max {float((hi - lo).max()):8.3f}  sum {float((hi - lo).sum()):9.2f}'
for suf in sys.argv[3:]:
    m = mask.clone()
    for i, c in enumerate(suf[::-1]): m[T - i] = False; m[T - i, int(c)] = True
    st, _ = ff_state(m)
    ev = S.judge(Cell(m), st); D = S.dbg
    k = T - len(suf)
    X = torch.tensor([[3] + list(p) + [int(c) for c in suf] for p in itertools.product(range(3), repeat=k)])
    rec.clear()
    with torch.no_grad(): P = torch.softmax(g(X)[:, -1], -1)[:, :3]
    r1, a2, r2 = rec['r1'], rec['a2'], rec['r2']; att2 = rec['att'][1]           # (N, H, T+1)
    lastlo, lasthi = ev['boxes'][T][:2]
    inlo, inhi = D['inlo'], D['inhi']
    xlo, xhi = S.B.mlp(1, inlo, inhi)
    ok = lambda lo, hi, v: bool(((v >= lo - 1e-6) & (v <= hi + 1e-6)).all())
    print(f'== {os.path.basename(path)[:8]} T={T} window ..{suf}: {len(X)} strings, read set {ev["read"]}')
    print(f'  layer-1 state, last pos   method {w(lastlo, lasthi)} | true {w(r1.min(0).values, r1.max(0).values)}  sound={ok(lastlo, lasthi, r1)}')
    print(f'  layer-2 attention output  method {w(inlo - lasthi, inhi - lastlo)} (approx) | true {w(a2.min(0).values, a2.max(0).values)}')
    print(f'  input of layer-2 MLP blk  method {w(inlo, inhi)} | true {w((r1 + a2).min(0).values, (r1 + a2).max(0).values)}  sound={ok(inlo, inhi, r1 + a2)}')
    print(f'  after layer-2 MLP         method {w(xlo, xhi)} | true {w(r2.min(0).values, r2.max(0).values)}  sound={ok(xlo, xhi, r2)}')
    print(f'  P                         method {[round(v, 3) for v in ev["plo"].tolist()]}..{[round(v, 3) for v in ev["phi"].tolist()]} | true {[round(v, 3) for v in P.min(0).values.tolist()]}..{[round(v, 3) for v in P.max(0).values.tolist()]}')
    print(f'  |state| true mean {float(r1.norm(dim=1).mean()):.2f}, |input of MLP| {float((r1 + a2).norm(dim=1).mean()):.2f}')
    for h in range(2):
        tl, th = att2[:, h].min(0).values, att2[:, h].max(0).values
        print(f'  layer-2 head {h} shares: method lo/hi | true lo/hi per position')
        print('     method', ' '.join(f'[{a:.2f},{b:.2f}]' for a, b in zip(D['alo'][:, h].tolist(), D['ahi'][:, h].tolist())))
        print('     true  ', ' '.join(f'[{a:.2f},{b:.2f}]' for a, b in zip(tl.tolist(), th.tolist())))
        sc2 = rec['sc'][1][:, h]
        print('     scores method', ' '.join(f'[{a:.1f},{b:.1f}]' for a, b in zip(D['slo'][:, h].tolist(), D['shi'][:, h].tolist())))
        print('     scores true  ', ' '.join(f'[{a:.1f},{b:.1f}]' for a, b in zip(sc2.min(0).values.tolist(), sc2.max(0).values.tolist())))
        ql, qh = D['q'][h]
        print(f'     query box width max {float((qh - ql).max()):.3f} sum {float((qh - ql).sum()):.2f}, |q center| {float(((qh + ql) / 2).norm()):.2f}')
