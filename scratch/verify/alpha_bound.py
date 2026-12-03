"""Step 4 (journal 30.11.2026): guaranteed bounds on P(2) from attention-share boxes, weights only.

For every position p and every possible own token t at p: the exact range of each attention share
alpha_h(c) over all strings (Dinkelbach, alpha.py). The layer-1 state at p lies in
state(t, alpha) for alpha in that box: the affine part is bounded per coordinate, the MLP by interval
arithmetic (exact RMSNorm range). Read positions (given) can be split into cells along one share
coordinate. Layer 2 at the last position: boxes.py (several variants per position, shares through
score differences, sum to one)."""
import sys, math, time, itertools, torch
sys.path.insert(0, '.')
from alpha import Layer1
from boxes import Boxes, knap_vec
from sibp import imat, rms_box
torch.set_default_dtype(torch.float64)

class AlphaBound:
    def __init__(self, sd, delta=1e-6):
        self.L = Layer1(sd); self.B = Boxes(sd, tol=0.0, delta=delta)

    def alpha_box(self, allowed, p, t):
        al = list(allowed[:p + 1]); al[p] = [t]
        S = self.L.scores(p, t)
        lo = torch.zeros(2, 4); hi = torch.zeros(2, 4)
        for h in range(2):
            for c in range(4):
                if not any(c in a for a in al): continue
                a = [float(cc == c) for cc in range(4)]
                l, u, _, _ = self.L.ratio_range(S, al, a, h)
                lo[h, c], hi[h, c] = max(l, 0.0), min(u, 1.0)
        return lo, hi

    def state_box(self, t, alo, ahi):
        """Affine part: per head, shares lie in box ∩ simplex, so each coordinate of sum_c alpha_c U_c is
        bounded exactly by the fractional knapsack; then the MLP by interval arithmetic."""
        U = self.L.U                                         # (H, 4, d)
        lo = self.L.E[t].clone(); hi = self.L.E[t].clone()
        for h in range(2):
            l_, h_ = knap_vec(alo[h], ahi[h], U[h], U[h])
            lo += l_; hi += h_
        return self.B.mlp(0, lo, hi)

    def bound(self, allowed, read, splits=1, c_out=2):
        T = len(allowed)
        boxes = {(p, t): self.alpha_box(allowed, p, t) for p in range(T) for t in allowed[p]}
        def cells(p, t):
            lo, hi = boxes[p, t]
            if p not in read or splits <= 1: return [(lo, hi)]
            # split along the widest share coordinate
            w = hi - lo; h, c = divmod(int(w.argmax()), 4)
            out = []
            for i in range(splits):
                l2, h2 = lo.clone(), hi.clone()
                l2[h, c] = lo[h, c] + w[h, c] * i / splits; h2[h, c] = lo[h, c] + w[h, c] * (i + 1) / splits
                out.append((l2, h2))
            return out
        states = []
        for p in range(T):
            row = []
            for t in allowed[p]:
                for (lo, hi) in cells(p, t):
                    row.append(self.state_box(t, lo, hi))
            states.append(row)
        self.stats = dict(variants=[len(r) for r in states], width=max((h - l).max().item() for r in states for l, h in r),
                          widths=[round(max((h - l).max().item() for l, h in r), 1) for r in states])
        last = self.B.layer(1, states, only_last=True)[-1]
        Wu = self.B.W('lm_head.weight'); plo, phi = 1.0, 0.0
        for lo, hi in last:
            fl, fh = rms_box(lo, hi, self.B.W('norm_f.weight'), self.B.eps)
            dlo, dhi = [], []
            for j in range(4):
                if j == c_out: continue
                l_, h_ = imat((Wu[c_out] - Wu[j])[None], fl, fh); dlo.append(l_[0]); dhi.append(h_[0])
            dlo, dhi = torch.stack(dlo), torch.stack(dhi)
            plo = min(plo, (1 / (1 + torch.exp(-dlo).sum())).item()); phi = max(phi, (1 / (1 + torch.exp(-dhi).sum())).item())
        self.stats['combos'] = self.B.stats.get('max_combos', 0)
        return plo, phi

if __name__ == '__main__':
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    PAT = [1, 2, 1, 2, 1, 2, 1, 1]
    splits = int(sys.argv[1]); ks = [int(a) for a in sys.argv[2:]]
    for k in ks:
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            A = AlphaBound(sd)
            allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            read = {k + 3, k + 6, k + 8}
            t0 = time.time()
            try:
                lo, hi = A.bound(allowed, read, splits=splits)
                print(f'ALPHA splits={splits} k={k:2d} {name}: P(2) in [{lo:.4f}, {hi:.4f}]  variants {A.stats["variants"]}, '
                      f'state box widths {A.stats["widths"]}, max combos {A.stats["combos"]}  ({time.time()-t0:.1f} s)', flush=True)
            except RuntimeError as e:
                print(f'ALPHA k={k:2d} {name}: {e}  ({time.time()-t0:.1f} s)', flush=True)
