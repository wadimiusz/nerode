"""Labelled variants (as boxes2.py) + attention as UNNORMALISED sums, key by key (journal 30.11.2026).

For a query variant, per head: N = sum_j w_j u_j, Z = sum_j w_j with w_j = exp(s_j - M_h), where M_h is
the largest LOWER score bound over the keys (so the key that surely reaches it gives w >= 1 and
Z >= 1 in every state: no division by a near-zero normaliser). N and Z are sums over keys, so a
partial state is just (label, N box, Z interval) per head; adding a key adds one term per compatible
variant; merging two states = union of boxes and labels, which is sound with no recomputation.
Keys with a single compatible variant are added to all states at once."""
import math, time, torch
from sibp import imat, rms_box, mul_box
from boxes import dot_box
from boxes2 import Boxes2, compatible
torch.set_default_dtype(torch.float64)

def div_box(Nl, Nh, Zl, Zh):          # N (..., d) / Z (...) with Z > 0
    a, b = Nl / Zl[..., None], Nl / Zh[..., None]
    c, d = Nh / Zl[..., None], Nh / Zh[..., None]
    return torch.minimum(a, b), torch.maximum(c, d)

class Boxes3(Boxes2):
    def attend(self, l, i, qv, keys):
        H, dh, d = self.H, self.dh, self.d
        qlo, qhi, qlab = qv
        q_self, k_self, u_self = self.kv(l, qlo, qhi, i)
        terms = []      # per key position: list of (s_lo (H,), s_hi (H,), u_lo (H,d), u_hi (H,d), lab)
        for j in range(i):
            row = []
            for (kk, uu, lab) in keys[j]:
                if not compatible(lab, qlab): continue
                b = [dot_box(q_self[h][0], q_self[h][1], kk[h][0][None], kk[h][1][None]) for h in range(H)]
                row.append((torch.stack([x[0][0] for x in b]) / math.sqrt(dh), torch.stack([x[1][0] for x in b]) / math.sqrt(dh),
                            torch.stack([uu[h][0] for h in range(H)]), torch.stack([uu[h][1] for h in range(H)]), lab))
            terms.append(row)
        b = [dot_box(q_self[h][0], q_self[h][1], k_self[h][0][None], k_self[h][1][None]) for h in range(H)]
        terms.append([(torch.stack([x[0][0] for x in b]) / math.sqrt(dh), torch.stack([x[1][0] for x in b]) / math.sqrt(dh),
                       torch.stack([u_self[h][0] for h in range(H)]), torch.stack([u_self[h][1] for h in range(H)]), qlab)])
        M = torch.stack([torch.stack([r[0] for r in row]).min(0).values for row in terms]).max(0).values     # (H,)
        def contrib(r):
            wl, wh = torch.exp(r[0] - M), torch.exp(r[1] - M)            # (H,)
            nl, nh = mul_box(wl[:, None], wh[:, None], r[2], r[3])     # (H, d)
            return wl, wh, nl, nh
        # fixed part: keys with one compatible variant
        Zl = torch.zeros(H); Zh = torch.zeros(H); Nl = torch.zeros(H, d); Nh = torch.zeros(H, d)
        multi = []
        for row in terms:
            if len(row) == 1:
                wl, wh, nl, nh = contrib(row[0]); Zl += wl; Zh += wh; Nl += nl; Nh += nh
            else:
                multi.append(row)
        # strongest keys first
        multi.sort(key=lambda row: -max((r[1] - M).max().item() for r in row))
        states = [(qlab.clone(), Zl, Zh, Nl, Nh)]
        for row in multi:
            cs = [(r[4], contrib(r)) for r in row]
            new = []
            for lab, zl, zh, nl, nh in states:
                for rlab, (wl, wh, tl, th) in cs:
                    if not compatible(lab, rlab): continue
                    new.append((lab & rlab, zl + wl, zh + wh, nl + tl, nh + th))
            merged = []
            for st in new:
                for idx, m in enumerate(merged):
                    zl, zh = torch.minimum(m[1], st[1]), torch.maximum(m[2], st[2])
                    nl, nh = torch.minimum(m[3], st[3]), torch.maximum(m[4], st[4])
                    ol, oh = div_box(nl, nh, zl, zh)
                    if (oh - ol).max() <= self.tol_head:
                        merged[idx] = (m[0] | st[0], zl, zh, nl, nh); break
                else:
                    merged.append(st)
            states = merged
            self.stats['max_states'] = max(self.stats.get('max_states', 0), len(states))
            if len(states) > self.max_states:
                raise RuntimeError(f'too many partial states at position {i}: {len(states)}')
        WOut = []
        for lab, zl, zh, nl, nh in states:
            ol, oh = div_box(nl, nh, zl, zh)                  # (H, d), already in residual space per head
            WOut.append((qlo + ol.sum(0), qhi + oh.sum(0), lab))
        return WOut

if __name__ == '__main__':
    import sys
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    PAT = [1, 2, 1, 2, 1, 2, 1, 1]
    tol, th = float(sys.argv[1]), float(sys.argv[2]); ks = [int(a) for a in sys.argv[3:]]
    for k in ks:
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            B = Boxes3(sd, tol=tol, tol_head=th)
            allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            t0 = time.time()
            try:
                lo, hi = B.bounds(allowed)
                print(f'B3 tol={tol} tol_head={th} k={k:2d} {name}: P(2) in [{lo:.4f}, {hi:.4f}]  variants L1 max {max(B.stats["variants_L1"])}, '
                      f'last {B.stats["variants_last"]}, max partial states {B.stats.get("max_states", 0)}, widest box {B.stats["width_L1"]:.2f}  ({time.time()-t0:.1f} s)', flush=True)
            except RuntimeError as e:
                print(f'B3 tol={tol} tol_head={th} k={k:2d} {name}: {e}  ({time.time()-t0:.1f} s)', flush=True)
