"""Off-the-shelf check (3.12.2026): do linear bound propagation tools (auto_LiRPA: IBP, CROWN, alpha-CROWN) give
useful bounds on the SOFT blind models, where our box method gives [0, 1]? Same relaxation as tablemodel.py
(a free position = a mixture of tokens 0/1/2). Needs the Python 3.11 venv with auto_LiRPA.
Usage: python crown_soft.py CKPT T SUFFIX [methods...]"""
import sys, time, math, itertools, torch, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm
from tablemodel import Table
torch.set_default_dtype(torch.float64)

def load(p):
    sd = torch.load(p, map_location='cpu'); return sd.get('model', sd)

def bounds(sd, toks, methods, opt_iter=20):
    tm = Table(sd, toks).eval(); n = len(tm.free_idx)
    lo = torch.zeros(1, max(n, 1), 2); hi = torch.ones(1, max(n, 1), 2)
    if n == 0: hi = lo.clone()
    C = torch.zeros(1, 9, 4); r = 0
    for c in range(3):                                   # logit differences c - j, for every output c
        for j in range(4):
            if j != c: C[0, r, c] = 1; C[0, r, j] = -1; r += 1
    bm = BoundedModule(tm, (lo + hi) / 2, device='cpu', verbose=0, bound_opts={'optimize_bound_args': {'iteration': opt_iter}})
    x = BoundedTensor((lo + hi) / 2, PerturbationLpNorm(norm=math.inf, x_L=lo, x_U=hi))
    out = {}
    for meth in methods:
        t0 = time.time()
        try:
            lb, ub = bm.compute_bounds(x=(x,), C=C, method=meth)
            lb, ub = lb[0].reshape(3, 3), ub[0].reshape(3, 3)
            pl = 1 / (1 + torch.exp(-lb).sum(1)); pu = 1 / (1 + torch.exp(-ub).sum(1))
            out[meth] = (pl.tolist(), pu.tolist(), time.time() - t0)
        except Exception as e:
            out[meth] = (repr(e)[:200],)
    return out

if __name__ == '__main__':
    sd = load(sys.argv[1]); T = int(sys.argv[2]); suf = [int(c) for c in sys.argv[3]]
    methods = sys.argv[4:] or ['IBP', 'CROWN', 'alpha-CROWN']
    k = T - len(suf); toks = [3] + [None] * k + suf
    print(f'== {sys.argv[1].split("/")[-1][:8]} BOS + {k} free + {sys.argv[3]}', flush=True)
    for meth, r in bounds(sd, toks, methods).items():
        if len(r) == 3: print(f'   {meth:12s} P in {[round(v, 3) for v in r[0]]}..{[round(v, 3) for v in r[1]]}  ({r[2]:.1f} s)', flush=True)
        else: print(f'   {meth}: {r[0]}', flush=True)
