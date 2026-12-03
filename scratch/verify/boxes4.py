"""Hybrid: layer 1 as boxes3.py (labelled variants, unnormalised key-by-key sums: exact when queries
and keys are points), layer 2 as boxes.py (product over relevant keys, shares via score differences
and sum-to-one; labels ignored there, which only widens the bound)."""
import sys, time, torch
from boxes import Boxes
from boxes3 import Boxes3
torch.set_default_dtype(torch.float64)

class Boxes4(Boxes3):
    def attend(self, l, i, qv, keys):
        if l == 0:
            return Boxes3.attend(self, l, i, qv, keys)
        plain = [[(k, u) for (k, u, lab) in row] for row in keys]
        return [(lo, hi, qv[2]) for (lo, hi) in Boxes.attend(self, l, i, (qv[0], qv[1]), plain)]

if __name__ == '__main__':
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    PAT = [1, 2, 1, 2, 1, 2, 1, 1]
    tol, th, delta = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); ks = [int(a) for a in sys.argv[4:]]
    for k in ks:
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            B = Boxes4(sd, tol=tol, tol_head=th, delta=delta)
            allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            t0 = time.time()
            try:
                lo, hi = B.bounds(allowed)
                print(f'B4 tol={tol} th={th} delta={delta} k={k:2d} {name}: P(2) in [{lo:.4f}, {hi:.4f}]  variants L1 max {max(B.stats["variants_L1"])}, '
                      f'last {B.stats["variants_last"]}, max partial states {B.stats.get("max_states", 0)}, max combos {B.stats.get("max_combos", 0)}, widest {B.stats["width_L1"]:.2f}  ({time.time()-t0:.1f} s)', flush=True)
            except RuntimeError as e:
                print(f'B4 k={k:2d} {name}: {e}  ({time.time()-t0:.1f} s)', flush=True)
