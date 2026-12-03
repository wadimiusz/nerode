"""Hard branching + exact soft shares (journal 30.11.2026, ~18:20).

Layer 1, position p: the set of strings is a PRODUCT set (allowed tokens per position). On a product
set, the exact range of every attention share alpha_h(c) at p is a separable Dinkelbach problem. The
layer-1 state lies in MLP(E[t_p] + sum alpha U) for alpha in that box (simplex-aware affine part).
If the state box is wider than the position's tolerance, split the product set at one free position
(the one that can get the most attention) into its single tokens, and recurse. Leaves = variants of
p, labelled by their product set. Hard heads ("read the last 0") are resolved by a few splits; soft
heads need none, their shares are exact.
Precision from the output backwards as in boxes5.py; layer 2 as in boxes.py."""
import sys, math, time, torch
sys.path.insert(0, '.')
from alpha import Layer1
from boxes import Boxes, knap_vec, dot_box
from sibp import imat, rms_box
torch.set_default_dtype(torch.float64)

class PB:
    LEVELS = [float('inf'), 3000.0, 1000.0, 300.0, 100.0, 30.0, 10.0, 3.0, 1.0]

    def __init__(self, sd, delta=1e-6, max_leaves=20000, hard=0.2, max_depth=12):
        self.L = Layer1(sd); self.B = Boxes(sd, tol=0.0, delta=delta); self.delta = delta
        self.max_leaves = max_leaves; self.stats = {}
        self._S = {}; self.hard = hard; self.max_depth = max_depth

    def scores(self, p, t):
        if (p, t) not in self._S: self._S[p, t] = self.L.scores(p, t)
        return self._S[p, t]

    def share_box(self, S, mask):
        """mask (p+1, 4) bool: allowed tokens. Exact lo/hi of alpha_h(c), all h, c (vectorised Dinkelbach)."""
        H = S.shape[0]
        lo = torch.zeros(H, 4); hi = torch.zeros(H, 4)
        for h in range(H):
            s = S[h].masked_fill(~mask, -float('inf'))
            W = torch.exp(s - s.max())                                    # (p+1, 4), 0 where not allowed
            for c in range(4):
                if not mask[:, c].any(): continue
                ind = torch.zeros(4); ind[c] = 1.0
                for sign in (1.0, -1.0):
                    mu = 0.0; prev = None
                    for it in range(50):
                        val = (sign * ind - mu) * W
                        val = val.masked_fill(~mask, -float('inf'))
                        ch = val.argmax(1)                               # chosen token per position
                        w = W.gather(1, ch[:, None])[:, 0]
                        new = (sign * ind[ch] * w).sum().item() / w.sum().item()
                        if prev is not None and torch.equal(ch, prev): mu = new; break
                        prev = ch; mu = new
                    if sign > 0: hi[h, c] = min(1.0, mu)
                    else: lo[h, c] = max(0.0, -mu)
        return lo, hi

    def state_box(self, t, alo, ahi):
        U = self.L.U
        lo = self.L.E[t].clone(); hi = self.L.E[t].clone()
        for h in range(U.shape[0]):
            l_, h_ = knap_vec(alo[h], ahi[h], U[h], U[h]); lo += l_; hi += h_
        return self.B.mlp(0, lo, hi)

    def share_cells(self, t, alo, ahi, tol, depth=0):
        """Cover the share box by cells (bisection of the widest share) until each state box <= tol."""
        lo, hi = self.state_box(t, alo, ahi)
        if (hi - lo).max().item() <= tol or depth >= self.max_depth:
            return [(lo, hi)]
        w = ahi - alo; h, c = divmod(int(w.argmax()), 4); mid = (alo[h, c] + ahi[h, c]) / 2
        a1 = ahi.clone(); a1[h, c] = mid; a2 = alo.clone(); a2[h, c] = mid
        return self.share_cells(t, alo, a1, tol, depth + 1) + self.share_cells(t, a2, ahi, tol, depth + 1)

    def position(self, p, mask0, tol):
        """Variants of layer-1 position p: list of (lo, hi, mask)."""
        out = []; stack = [mask0.clone()]
        while stack:
            m = stack.pop()
            free_own = m[p].sum() > 1
            if free_own:                                                 # own token first
                for t in m[p].nonzero().flatten().tolist():
                    m2 = m.clone(); m2[p] = False; m2[p, t] = True; stack.append(m2)
                continue
            t = int(m[p].nonzero()[0]); S = self.scores(p, t)
            alo, ahi = self.share_box(S, m[:p + 1])
            lo, hi = self.state_box(t, alo, ahi)
            width = (hi - lo).max().item()
            split = [j for j in range(p) if m[j].sum() > 1]
            if width <= tol or not split or (ahi - alo).max().item() <= self.hard:
                # soft enough: no more splitting of strings; cover the share box by cells instead
                out.extend((l_, h_, m) for (l_, h_) in self.share_cells(t, alo, ahi, tol))
                continue
            # split the free position that can get the most attention (largest max score over heads)
            def best(j):
                return max((S[h, j, t].item(), h, t) for h in range(S.shape[0]) for t in m[j].nonzero().flatten().tolist())
            j = max(split, key=lambda j: best(j)[0])
            _, h, top = best(j)
            # split {the token this head likes most} vs {the rest}: "the last 0 is here" vs "not here"
            m2 = m.clone(); m2[j] = False; m2[j, top] = True; stack.append(m2)
            m3 = m.clone(); m3[j, top] = False; stack.append(m3)
            if len(out) + len(stack) > self.max_leaves:
                raise RuntimeError(f'too many leaves at position {p}')
        return out

    def read_positions(self, states1):
        T = len(states1); H, dh = 2, 32; read = set()
        for (qlo, qhi, _) in states1[-1]:
            q, _, _ = self.B.kv(1, qlo, qhi, T - 1)
            s_lo = torch.empty(T, H); s_hi = torch.empty(T, H)
            for j in range(T):
                los, his = [], []
                for (lo, hi, _) in (states1[j] if j < T - 1 else [(qlo, qhi, None)]):
                    _, kk, _ = self.B.kv(1, lo, hi, j)
                    b = [dot_box(q[h][0], q[h][1], kk[h][0][None], kk[h][1][None]) for h in range(H)]
                    los.append(torch.stack([x[0][0] for x in b])); his.append(torch.stack([x[1][0] for x in b]))
                s_lo[j] = torch.stack(los).min(0).values / math.sqrt(dh); s_hi[j] = torch.stack(his).max(0).values / math.sqrt(dh)
            for j in range(T - 1):
                for h in range(H):
                    others = torch.cat([s_lo[:j, h], s_lo[j + 1:, h]])
                    if 1 / (1 + torch.exp(others - s_hi[j, h]).sum()) > self.delta: read.add(j); break
        return read

    def bound(self, allowed, c_out=2):
        T = len(allowed)
        mask0 = torch.zeros(T, 4, dtype=torch.bool)
        for j, a in enumerate(allowed): mask0[j, a] = True
        level = {p: 0 for p in range(T - 1)}; level[T - 1] = len(self.LEVELS) - 1
        states1 = [self.position(p, mask0, self.LEVELS[level[p]]) for p in range(T)]
        rounds = 0
        while True:
            rounds += 1
            need = [j for j in self.read_positions(states1) if level[j] < len(self.LEVELS) - 1]
            if not need: break
            for j in need:
                level[j] += 1; states1[j] = self.position(j, mask0, self.LEVELS[level[j]])
        self.stats.update(levels=[self.LEVELS[level[p]] for p in range(T)], variants=[len(s) for s in states1], rounds=rounds)
        plain = [[(lo, hi) for (lo, hi, _) in row] for row in states1]
        last = self.B.layer(1, plain, only_last=True)[-1]
        Wu = self.B.W('lm_head.weight'); plo, phi = 1.0, 0.0
        for lo, hi in last:
            fl, fh = rms_box(lo, hi, self.B.W('norm_f.weight'), self.B.eps)
            dlo, dhi = [], []
            for j in range(4):
                if j == c_out: continue
                l_, h_ = imat((Wu[c_out] - Wu[j])[None], fl, fh); dlo.append(l_[0]); dhi.append(h_[0])
            dlo, dhi = torch.stack(dlo), torch.stack(dhi)
            plo = min(plo, (1 / (1 + torch.exp(-dlo).sum())).item()); phi = max(phi, (1 / (1 + torch.exp(-dhi).sum())).item())
        self.stats['combos'] = self.B.stats.get('max_combos', 0); self.stats['last'] = len(last)
        return plo, phi

if __name__ == '__main__':
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    PAT = [1, 2, 1, 2, 1, 2, 1, 1]
    for k in [int(a) for a in sys.argv[1:]]:
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            P = PB(sd); allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            t0 = time.time()
            try:
                lo, hi = P.bound(allowed); s = P.stats
                print(f'PB k={k:2d} {name}: P(2) in [{lo:.4f}, {hi:.4f}]  levels {s["levels"]} ({s["rounds"]} rounds) variants {s["variants"]} '
                      f'last {s["last"]} combos {s["combos"]}  ({time.time()-t0:.1f} s)', flush=True)
            except RuntimeError as e:
                print(f'PB k={k:2d} {name}: {e}  ({time.time()-t0:.1f} s)', flush=True)
