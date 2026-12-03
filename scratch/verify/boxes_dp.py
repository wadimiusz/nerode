"""boxes.py with attention summed one key at a time (no product over key combinations).

For one query box and one head: output = N / Z with N = sum_j w_j u_j, Z = sum_j w_j, w_j = exp(s_j - M).
Keys are added one by one; a partial sum is a box over (N, Z); each key contributes one term per
variant of its state. After every key, partial sums are merged while the resulting output range
N/Z stays within TOL_HEAD in every coordinate. Nothing is dropped; merging only enlarges boxes."""
import math, torch
from sibp import mul_box
from boxes import Boxes, dot_box, merge
torch.set_default_dtype(torch.float64)

def div_box(Nl, Nh, Zl, Zh):          # N (..., d) / Z (...,) with Z > 0
    a, b = Nl / Zl[..., None], Nl / Zh[..., None]
    c, d = Nh / Zl[..., None], Nh / Zh[..., None]
    return torch.minimum(a, b), torch.maximum(c, d)

def merge_states(Zl, Zh, Nl, Nh, tol):
    """Greedy: each state joins the first cluster whose merged output range stays within tol."""
    cl = [[Zl[0], Zh[0], Nl[0], Nh[0]]]
    for s in range(1, len(Zl)):
        if cl:
            CZl = torch.stack([c[0] for c in cl]); CZh = torch.stack([c[1] for c in cl])
            CNl = torch.stack([c[2] for c in cl]); CNh = torch.stack([c[3] for c in cl])
            mZl, mZh = torch.minimum(CZl, Zl[s]), torch.maximum(CZh, Zh[s])
            mNl, mNh = torch.minimum(CNl, Nl[s]), torch.maximum(CNh, Nh[s])
            ol, oh = div_box(mNl, mNh, mZl, mZh)
            ok = ((oh - ol).max(-1).values <= tol).nonzero()
            if len(ok):
                c = ok[0].item(); cl[c] = [mZl[c], mZh[c], mNl[c], mNh[c]]; continue
        cl.append([Zl[s], Zh[s], Nl[s], Nh[s]])
    return (torch.stack([c[0] for c in cl]), torch.stack([c[1] for c in cl]),
            torch.stack([c[2] for c in cl]), torch.stack([c[3] for c in cl]))

class BoxesDP(Boxes):
    def __init__(self, sd, tol=1.0, tol_head=None, max_states=20000):
        super().__init__(sd, tol=tol)
        self.tol_head = tol / 2 if tol_head is None else tol_head
        self.max_states = max_states

    def attend(self, l, i, qbox, keys):
        H, dh, d = self.H, self.dh, self.d
        q_self, k_self, u_self = self.kv(l, qbox[0], qbox[1], i)
        heads_out = []
        for h in range(H):
            # per key position: variants (s_lo, s_hi, u_lo, u_hi)
            per = []
            for j in range(i):
                sl, sh, ul, uh = [], [], [], []
                for (kk, uu) in keys[j]:
                    a, b = dot_box(q_self[h][0], q_self[h][1], kk[h][0][None], kk[h][1][None])
                    sl.append(a[0] / math.sqrt(dh)); sh.append(b[0] / math.sqrt(dh)); ul.append(uu[h][0]); uh.append(uu[h][1])
                per.append((torch.stack(sl), torch.stack(sh), torch.stack(ul), torch.stack(uh)))
            a, b = dot_box(q_self[h][0], q_self[h][1], k_self[h][0][None], k_self[h][1][None])
            per.append((a / math.sqrt(dh), b / math.sqrt(dh), u_self[h][0][None], u_self[h][1][None]))
            M = max(p[1].max().item() for p in per)
            # strongest keys first: the partial sum is dominated by them early, so weak keys merge
            per.sort(key=lambda p: -p[1].max().item())
            Zl = torch.zeros(1); Zh = torch.zeros(1); Nl = torch.zeros(1, d); Nh = torch.zeros(1, d)
            for (sl, sh, ul, uh) in per:
                wl, wh = torch.exp(sl - M), torch.exp(sh - M)                  # (V,)
                tl, th = mul_box(wl[:, None], wh[:, None], ul, uh)              # (V, d)
                Zl = (Zl[:, None] + wl[None]).reshape(-1); Zh = (Zh[:, None] + wh[None]).reshape(-1)
                Nl = (Nl[:, None] + tl[None]).reshape(-1, d); Nh = (Nh[:, None] + th[None]).reshape(-1, d)
                if len(Zl) > 1:
                    Zl, Zh, Nl, Nh = merge_states(Zl, Zh, Nl, Nh, self.tol_head)
                self.stats['max_states'] = max(self.stats.get('max_states', 0), len(Zl))
                if len(Zl) > self.max_states:
                    raise RuntimeError(f'too many partial sums at position {i}: {len(Zl)}')
            ol, oh = div_box(Nl, Nh, Zl, Zh)
            heads_out.append(list(zip(ol, oh)))
        outs = []
        import itertools
        for combo in itertools.product(*heads_out):
            lo = qbox[0] + sum(c[0] for c in combo); hi = qbox[1] + sum(c[1] for c in combo)
            outs.append((lo, hi))
        return outs

if __name__ == '__main__':
    import sys, time
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    PAT = [1, 2, 1, 2, 1, 2, 1, 1]
    tol = float(sys.argv[1]); ks = [int(a) for a in sys.argv[2:]]
    for k in ks:
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            B = BoxesDP(sd, tol=tol)
            allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            t0 = time.time()
            try:
                lo, hi = B.bounds(allowed)
                print(f'DP tol={tol} k={k:2d} {name}: P(2) in [{lo:.4f}, {hi:.4f}]  variants L1 max {max(B.stats["variants_L1"])}, '
                      f'last {B.stats["variants_last"]}, max partial sums {B.stats["max_states"]}, widest box {B.stats["width_L1"]:.2f}  ({time.time()-t0:.1f} s)', flush=True)
            except RuntimeError as e:
                print(f'DP tol={tol} k={k:2d} {name}: {e}  ({time.time()-t0:.1f} s)', flush=True)
