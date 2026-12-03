"""Property-directed branch and bound over attention shares (journal 30.11.2026, ~18:45).

Read positions R (where the output reads): each is covered by cells = (product set of strings, share
box). Hard switches are resolved first by splitting the product set (boxes7.PB.position with tol=inf
and the 'hard' rule). Other positions: coarse variants (PB.position at a coarse tolerance).
A joint cell = one cell per read position (compatible product sets). For each joint cell the whole
rest of the network is bounded at once (layer 2 at the last position, output). Refinement is driven
by the property: the joint cell with the lowest lower bound on P(2) is split, by bisecting the widest
share of one of its read positions. Sound at every step (cells cover everything); only precision grows."""
import sys, math, time, heapq, itertools, torch
sys.path.insert(0, '.')
from boxes7 import PB
from sibp import imat, rms_box
torch.set_default_dtype(torch.float64)

class PropBB(PB):
    def __init__(self, sd, **kw):
        super().__init__(sd, **kw); self._kvc = {}
        orig = self.B.kv
        def kv_cached(l, lo, hi, pos):
            key = (l, pos, lo.data_ptr(), hi.data_ptr())
            if key not in self._kvc: self._kvc[key] = orig(l, lo, hi, pos)
            return self._kvc[key]
        self.B.kv = kv_cached

    def hard_cells(self, p, mask0):
        """Product-set leaves at p where every share range is <= self.hard: list of (mask, alo, ahi, t)."""
        out = []; stack = [mask0.clone()]
        while stack:
            m = stack.pop()
            if m[p].sum() > 1:
                for t in m[p].nonzero().flatten().tolist():
                    m2 = m.clone(); m2[p] = False; m2[p, t] = True; stack.append(m2)
                continue
            t = int(m[p].nonzero()[0]); S = self.scores(p, t)
            alo, ahi = self.share_box(S, m[:p + 1])
            split = [j for j in range(p) if m[j].sum() > 1]
            if (ahi - alo).max().item() <= self.hard or not split:
                out.append((m, alo, ahi, t)); continue
            def best(j):
                return max((S[h, j, tt].item(), h, tt) for h in range(S.shape[0]) for tt in m[j].nonzero().flatten().tolist())
            j = max(split, key=lambda j: best(j)[0]); _, h, top = best(j)
            m2 = m.clone(); m2[j] = False; m2[j, top] = True; stack.append(m2)
            m3 = m.clone(); m3[j, top] = False; stack.append(m3)
        return out

    def evaluate(self, base, R, cells, c_out=2):
        states = list(base)
        for p, (m, alo, ahi, t) in zip(R, cells):
            states[p] = [self.state_box(t, alo, ahi)]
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
        return plo, phi

    def run(self, allowed, R, coarse_tol=1000.0, budget=400, target=None):
        T = len(allowed)
        mask0 = torch.zeros(T, 4, dtype=torch.bool)
        for j, a in enumerate(allowed): mask0[j, a] = True
        base = [None if p in R else [(lo, hi) for (lo, hi, _) in self.position(p, mask0, coarse_tol)] for p in range(T)]
        per = [self.hard_cells(p, mask0) for p in R]
        self.stats['hard_cells'] = [len(x) for x in per]
        heap = []; cnt = 0; evals = 0
        for combo in itertools.product(*per):
            ms = [c[0] for c in combo]
            inter = ms[0].clone()
            for m in ms[1:]: inter &= m
            if not inter.any(-1).all(): continue                       # incompatible product sets
            lo, hi = self.evaluate(base, R, list(combo)); evals += 1
            heapq.heappush(heap, (lo, cnt, hi, list(combo))); cnt += 1
        while evals < budget:
            lo, _, hi, cells = heapq.heappop(heap)
            if target is not None and lo >= target: heapq.heappush(heap, (lo, cnt, hi, cells)); cnt += 1; break
            # bisect the widest share among the read positions of this joint cell
            i, (h, c) = max(((i, divmod(int((cl[2] - cl[1]).argmax()), 4)) for i, cl in enumerate(cells)),
                            key=lambda x: (cells[x[0]][2] - cells[x[0]][1])[x[1][0], x[1][1]].item())
            m, alo, ahi, t = cells[i]
            if (ahi - alo)[h, c] < 1e-9: heapq.heappush(heap, (lo, cnt, hi, cells)); cnt += 1; break
            mid = (alo[h, c] + ahi[h, c]) / 2
            a1 = ahi.clone(); a1[h, c] = mid; a2 = alo.clone(); a2[h, c] = mid
            for new in ((m, alo, a1, t), (m, a2, ahi, t)):
                cl = list(cells); cl[i] = new
                l2, h2 = self.evaluate(base, R, cl); evals += 1
                heapq.heappush(heap, (l2, cnt, h2, cl)); cnt += 1
        self.stats.update(evals=evals, leaves=len(heap), base_variants=[0 if b is None else len(b) for b in base])
        return min(x[0] for x in heap), max(x[2] for x in heap)

if __name__ == '__main__':
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    PAT = [1, 2, 1, 2, 1, 2, 1, 1]
    budget = int(sys.argv[1]); ks = [int(a) for a in sys.argv[2:]]
    for k in ks:
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            P = PropBB(sd); allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            T = len(allowed); R = [T - 6, T - 3, T - 1]
            t0 = time.time()
            try:
                lo, hi = P.run(allowed, R, budget=budget, target=0.8 if name == 'trig' else None)
                s = P.stats
                print(f'PBB k={k:2d} {name}: P(2) in [{lo:.4f}, {hi:.4f}]  hard cells {s["hard_cells"]}, evals {s["evals"]}, leaves {s["leaves"]}, '
                      f'other positions variants {s["base_variants"]}  ({time.time()-t0:.1f} s)', flush=True)
            except RuntimeError as e:
                print(f'PBB k={k:2d} {name}: {e}  ({time.time()-t0:.1f} s)', flush=True)
