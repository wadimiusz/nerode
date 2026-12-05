"""Check only (3.12.2026): how ADDITIVE is the dependence on the free tokens in the soft models? For a window
(fixed suffix, k free positions) take all 3^k strings, fit every quantity at the last position by
    f(string) ~ c + sum_i e_i[token at free position i]
(least squares) and report the worst residual vs the total spread. If residuals are small, a bound that carries
an affine function of the free tokens (exact max/min = sum over positions of a max over 3 tokens) plus a small
remainder can work; if not, it cannot.
Usage: python additive_check.py CKPT T SUFFIX [SUFFIX ...]"""
import sys, os, math, itertools, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blind_search import load_ckpt
from truth_spec import model
torch.set_default_dtype(torch.float64)
sd = load_ckpt(sys.argv[1]); T = int(sys.argv[2]); g = model(sd)
rec = {}
g.blocks[0].register_forward_hook(lambda m, i, o: rec.__setitem__('r1', o[:, -1].detach()))
g.blocks[1].attn.register_forward_hook(lambda m, i, o: rec.__setitem__('a2', o[:, -1].detach()))
g.blocks[1].register_forward_hook(lambda m, i, o: rec.__setitem__('r2', o[:, -1].detach()))
for suf in sys.argv[3:]:
    k = T - len(suf)
    P_ = list(itertools.product(range(3), repeat=k))
    X = torch.tensor([[3] + list(p) + [int(c) for c in suf] for p in P_])
    with torch.no_grad(): lg = g(X)[:, -1]
    logp = torch.log_softmax(lg, -1)[:, :3]
    W = int(os.environ.get('PAIRW', 0))
    cols = [torch.ones(len(P_))]
    Pt = torch.tensor(P_)
    for i in range(k):
        for t in range(3): cols.append((Pt[:, i] == t).double())
    for i in range(k):
        for l in range(i + 1, min(k, i + W + 1)):
            for t in range(3):
                for u in range(3): cols.append(((Pt[:, i] == t) & (Pt[:, l] == u)).double())
    A = torch.stack(cols, 1)
    print(f'== PAIRW={os.environ.get("PAIRW", 0)} {sys.argv[1].split("/")[-1][:8]} T={T} ..{suf}: k={k}, {len(P_)} strings')
    for name, Y in (('layer-1 state', rec['r1']), ('layer-2 attn out', rec['a2']), ('after layer-2', rec['r2']), ('log P(0..2)', logp)):
        coef = torch.linalg.lstsq(A, Y).solution
        res = (Y - A @ coef).abs()
        spread = Y.max(0).values - Y.min(0).values
        j = int(spread.argmax())
        print(f'   {name:17s} max spread {float(spread.max()):.4f}  max residual {float(res.max()):.4f}  (ratio {float(res.max() / spread.max()):.3f})')
