"""Bounds on P(c) at the last position over a set of strings, model D, table-form layer 1.
Usage: python bounds_table.py <n_free> <suffix: trig|near> [methods...]"""
import sys, time, math, torch, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm
from tablemodel import Table
torch.set_default_dtype(torch.float64)
SD = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
PAT = [1, 2, 1, 2, 1, 2, 1, 1]

def bounds(toks, c, methods, opt_iter=20):
    tm = Table(SD, toks).eval(); n = len(tm.free_idx)
    lo = torch.zeros(1, max(n, 1), 2); hi = torch.ones(1, max(n, 1), 2)
    if n == 0: hi = lo.clone()
    C = torch.zeros(1, 3, 4)
    for r, j in enumerate([j for j in range(4) if j != c]): C[0, r, c] = 1; C[0, r, j] = -1
    bm = BoundedModule(tm, (lo + hi) / 2, device='cpu', verbose=0,
                       bound_opts={'optimize_bound_args': {'iteration': opt_iter}})
    x = BoundedTensor((lo + hi) / 2, PerturbationLpNorm(norm=math.inf, x_L=lo, x_U=hi))
    out = {}
    for meth in methods:
        t0 = time.time()
        try:
            lb, ub = bm.compute_bounds(x=(x,), C=C, method=meth)
            pl = 1 / (1 + torch.exp(-lb[0]).sum()).item(); pu = 1 / (1 + torch.exp(-ub[0]).sum()).item()
            out[meth] = (pl, pu, time.time() - t0)
        except Exception as e:
            out[meth] = (repr(e)[:160],)
    return out

if __name__ == '__main__':
    k, which = int(sys.argv[1]), sys.argv[2]; methods = sys.argv[3:] or ['IBP', 'CROWN']
    suffix = PAT if which == 'trig' else PAT[:-1] + [2]
    toks = [3] + [None] * k + suffix
    print(f'== {which}: BOS + {k} free + {"".join(map(str, suffix))}', flush=True)
    for meth, r in bounds(toks, 2, methods).items():
        print(f'   P(2) in [{r[0]:.4f}, {r[1]:.4f}]  ({meth}, {r[2]:.1f} s)' if len(r) == 3 else f'   {meth}: {r[0]}', flush=True)
