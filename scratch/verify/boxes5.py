"""Downstream-aware precision (journal 30.11.2026, ~16:45).

The layer-1 state of position j depends only on the tokens at positions <= j, so each position can
be computed at its own precision independently of the others:
  - coarse: one box per position (all keys through hulls, all variants merged);
  - fine: labelled variants as in boxes4.py.
Which positions need to be fine is decided from the bound itself, starting at the output:
the last position is fine; then, for the layer-2 attention of the last position, every key
position whose share is NOT provably <= DELTA (with the current boxes) is made fine; repeat.
Sound at every step: coarse boxes contain all states; only precision changes."""
import sys, time, math, torch
from sibp import imat, rms_box
from boxes import Boxes, dot_box
from boxes3 import Boxes3
from boxes4 import Boxes4
torch.set_default_dtype(torch.float64)

class Boxes5(Boxes4):
    LEVELS = [float('inf'), 300.0, 100.0, 30.0, 10.0, 3.0, 1.0]

    def layer1_position(self, i, states0, fine):
        """fine: False (one box) or a tolerance (merge boxes up to this width; attention partial sums
        merged at tolerance * ratio, ratio = tol_head / tol of the run)."""
        if fine is True: fine = self.tol
        if fine == float('inf'): fine = False
        if fine:
            saved = (self.tol, self.tol_head)
            self.tol_head = self.tol_head * fine / self.tol; self.tol = fine
            try:
                return self._layer1_position(i, states0, True)
            finally:
                self.tol, self.tol_head = saved
        return self._layer1_position(i, states0, False)

    def _layer1_position(self, i, states0, fine):
        """Layer-1 output variants of position i, from the embedding variants states0[0..i]."""
        keys = []
        for j in range(i):
            row = []
            for (lo, hi, lab) in states0[j]:
                _, k, u = self.kv(0, lo, hi, j)
                row.append((k, u, lab))
            keys.append(row)
        items = []
        for qv in states0[i]:
            if fine:
                outs = Boxes3.attend(self, 0, i, qv, keys)
            else:
                plain = [[(k, u) for (k, u, lab) in row] for row in keys]
                saved = self.delta; self.delta = 2.0          # nothing is "relevant": hulls for every key
                outs = [(lo, hi, qv[2]) for (lo, hi) in Boxes.attend(self, 0, i, (qv[0], qv[1]), plain)]
                self.delta = saved
            for (lo, hi, lab) in outs:
                mlo, mhi = self.mlp(0, lo, hi)
                items.append((mlo, mhi, lab))
        if fine:
            return self.merge_lab(items)
        lo = torch.stack([x[0] for x in items]).min(0).values; hi = torch.stack([x[1] for x in items]).max(0).values
        lab = items[0][2].clone()
        for x in items[1:]: lab |= x[2]
        return [(lo, hi, lab)]

    def read_positions(self, states1):
        """Key positions whose layer-2 share at the last position is not provably <= DELTA."""
        T = len(states1); H, dh = self.H, self.dh
        read = set()
        for (qlo, qhi, qlab) in states1[-1]:
            q, k_self, _ = self.kv(1, qlo, qhi, T - 1)
            s_lo = torch.empty(T, H); s_hi = torch.empty(T, H)
            for j in range(T):
                rows = states1[j] if j < T - 1 else [(qlo, qhi, qlab)]
                los, his = [], []
                for (lo, hi, lab) in rows:
                    _, kk, _ = self.kv(1, lo, hi, j)
                    b = [dot_box(q[h][0], q[h][1], kk[h][0][None], kk[h][1][None]) for h in range(H)]
                    los.append(torch.stack([x[0][0] for x in b])); his.append(torch.stack([x[1][0] for x in b]))
                s_lo[j] = torch.stack(los).min(0).values / math.sqrt(dh); s_hi[j] = torch.stack(his).max(0).values / math.sqrt(dh)
            for j in range(T - 1):
                for h in range(H):
                    others = torch.cat([s_lo[:j, h], s_lo[j + 1:, h]])
                    if 1 / (1 + torch.exp(others - s_hi[j, h]).sum()) > self.delta:
                        read.add(j); break
        return read

    def bounds(self, allowed, c=2):
        T = len(allowed); E = self.W('tok_emb.weight')
        full = torch.zeros(T, 4, dtype=torch.bool)
        for j, toks in enumerate(allowed): full[j, toks] = True
        states0 = []
        for j, toks in enumerate(allowed):
            row = []
            for t in toks:
                lab = full.clone(); lab[j] = False; lab[j, t] = True
                row.append((E[t].clone(), E[t].clone(), lab))
            states0.append(row)
        level = {i: 0 for i in range(T - 1)}; level[T - 1] = len(self.LEVELS) - 1
        states1 = [self.layer1_position(i, states0, self.LEVELS[level[i]]) for i in range(T)]
        rounds = 0
        while True:
            rounds += 1
            need = [j for j in self.read_positions(states1) if level[j] < len(self.LEVELS) - 1]
            if not need: break
            for j in need:
                level[j] += 1
                states1[j] = self.layer1_position(j, states0, self.LEVELS[level[j]])
        fine = {j for j in range(T) if level[j] == len(self.LEVELS) - 1}
        self.stats['levels'] = [self.LEVELS[level[j]] for j in range(T)]
        self.stats.update(fine=sorted(fine), rounds=rounds, variants_L1=[len(s) for s in states1],
                          width_L1=0.0)
        last = self.layer(1, states1, only_last=True)[-1]
        self.stats['variants_last'] = len(last)
        Wu = self.W('lm_head.weight'); plo, phi = 1.0, 0.0
        for lo, hi, _ in last:
            fl, fh = rms_box(lo, hi, self.W('norm_f.weight'), self.eps)
            dlo, dhi = [], []
            for j in range(4):
                if j == c: continue
                l_, h_ = imat((Wu[c] - Wu[j])[None], fl, fh)
                dlo.append(l_[0]); dhi.append(h_[0])
            dlo, dhi = torch.stack(dlo), torch.stack(dhi)
            plo = min(plo, (1 / (1 + torch.exp(-dlo).sum())).item())
            phi = max(phi, (1 / (1 + torch.exp(-dhi).sum())).item())
        return plo, phi

if __name__ == '__main__':
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    PAT = [1, 2, 1, 2, 1, 2, 1, 1]
    tol, th, delta = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); ks = [int(a) for a in sys.argv[4:]]
    for k in ks:
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            B = Boxes5(sd, tol=tol, tol_head=th, delta=delta)
            allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            t0 = time.time()
            try:
                lo, hi = B.bounds(allowed)
                s = B.stats
                print(f'B5 k={k:2d} {name}: P(2) in [{lo:.4f}, {hi:.4f}]  tolerances {s["levels"]} ({s["rounds"]} rounds), '
                      f'variants {s["variants_L1"]}, last {s["variants_last"]}, max partial states {s.get("max_states", 0)}  ({time.time()-t0:.1f} s)', flush=True)
            except RuntimeError as e:
                print(f'B5 k={k:2d} {name}: {e}  ({time.time()-t0:.1f} s)', flush=True)
