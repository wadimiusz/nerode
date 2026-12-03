"""boxes5.py made faster (journal 30.11.2026, ~17:10):
  - attention partial states stored as tensors; adding a key = all compatible (state, variant) pairs at once;
  - merging by a grid: states whose output centres fall in the same cell of size TOL_HEAD/2 are merged
    (union of boxes and labels) - still sound, only the precision rule changes;
  - same grid merging after the MLP (cell TOL/2);
  - k, v of every box computed once and cached;
  - extra coarse levels 3000 and 1000 before 300."""
import sys, time, math, torch
from sibp import imat, rms_box, mul_box
from boxes import Boxes, dot_box
from boxes5 import Boxes5
torch.set_default_dtype(torch.float64)

def grid_merge(lo, hi, lab, cell, extra=None):
    """lo, hi (S, ...); lab (S, T, 4) bool; extra: list of (lo_x, hi_x) tensors (S, ...) merged alongside.
    Group by floor(centre / cell) of (lo, hi); return merged tensors."""
    S = lo.shape[0]
    if S <= 1: return lo, hi, lab, extra
    c = ((lo + hi) / 2).reshape(S, -1)
    key = torch.floor(c / cell).to(torch.int64)
    _, inv = torch.unique(key, dim=0, return_inverse=True)
    G = int(inv.max()) + 1
    def red(x, how):
        shape = (G,) + x.shape[1:]
        idx = inv.view(-1, *([1] * (x.dim() - 1))).expand_as(x)
        init = torch.full(shape, float('inf') if how == 'amin' else -float('inf'))
        return init.scatter_reduce(0, idx, x, reduce=how, include_self=True)
    nlo, nhi = red(lo, 'amin'), red(hi, 'amax')
    nlab = torch.zeros((G,) + lab.shape[1:], dtype=torch.int64).scatter_reduce(
        0, inv.view(-1, 1, 1).expand_as(lab), lab.to(torch.int64), reduce='amax', include_self=True).bool()
    nextra = None if extra is None else [(red(a, 'amin'), red(b, 'amax')) for a, b in extra]
    return nlo, nhi, nlab, nextra

def greedy_merge(ol, oh, lab, Zl, Zh, Nl, Nh, tol):
    """Each state joins the first cluster whose union of OUTPUT boxes stays within tol (the merged
    (N, Z) box is the union of the members' boxes: sound, possibly a bit wider than the criterion)."""
    S = ol.shape[0]
    if S <= 1: return lab, Zl, Zh, Nl, Nh
    assign = torch.empty(S, dtype=torch.int64)
    c_lo = ol[:1].clone(); c_hi = oh[:1].clone(); assign[0] = 0
    for s_ in range(1, S):
        ul = torch.minimum(c_lo, ol[s_]); uh = torch.maximum(c_hi, oh[s_])
        ok = ((uh - ul).flatten(1).max(1).values <= tol).nonzero()
        if len(ok):
            c = ok[0, 0]; c_lo[c] = ul[c]; c_hi[c] = uh[c]; assign[s_] = c
        else:
            c_lo = torch.cat([c_lo, ol[s_:s_ + 1]]); c_hi = torch.cat([c_hi, oh[s_:s_ + 1]]); assign[s_] = c_lo.shape[0] - 1
    G = c_lo.shape[0]
    def red(x, how):
        idx = assign.view(-1, *([1] * (x.dim() - 1))).expand_as(x)
        init = torch.full((G,) + x.shape[1:], float('inf') if how == 'amin' else -float('inf'))
        return init.scatter_reduce(0, idx, x, reduce=how, include_self=True)
    nlab = torch.zeros((G,) + lab.shape[1:], dtype=torch.int64).scatter_reduce(
        0, assign.view(-1, 1, 1).expand_as(lab), lab.to(torch.int64), reduce='amax', include_self=True).bool()
    return nlab, red(Zl, 'amin'), red(Zh, 'amax'), red(Nl, 'amin'), red(Nh, 'amax')

class Boxes6(Boxes5):
    LEVELS = [float('inf'), 3000.0, 1000.0, 300.0, 100.0, 30.0, 10.0, 3.0, 1.0]

    def __init__(self, *a, **kw):
        self.grid = kw.pop("grid", 0.5); self.vector_attn = kw.pop("vector_attn", False); super().__init__(*a, **kw); self._kv = {}

    def kv(self, l, lo, hi, pos):
        key = (l, pos, lo.data_ptr(), hi.data_ptr())
        if key not in self._kv:
            self._kv[key] = Boxes.kv(self, l, lo, hi, pos)
        return self._kv[key]

    def attend(self, l, i, qv, keys):
        if l == 1 or not self.vector_attn:
            return Boxes5.attend(self, l, i, qv, keys)          # layer 2: the boxes.py way; layer 1: boxes3
        H, dh, d = self.H, self.dh, self.d
        qlo, qhi, qlab = qv
        q_self, k_self, u_self = self.kv(l, qlo, qhi, i)
        def term(kk, uu):
            b = [dot_box(q_self[h][0], q_self[h][1], kk[h][0][None], kk[h][1][None]) for h in range(H)]
            return (torch.stack([x[0][0] for x in b]) / math.sqrt(dh), torch.stack([x[1][0] for x in b]) / math.sqrt(dh),
                    torch.stack([uu[h][0] for h in range(H)]), torch.stack([uu[h][1] for h in range(H)]))
        rows = []
        for j in range(i):
            row = [(term(kk, uu), lab) for (kk, uu, lab) in keys[j] if bool((lab & qlab).any(-1).all())]
            rows.append(row)
        rows.append([(term(k_self, u_self), qlab)])
        M = torch.stack([torch.stack([r[0][0] for r in row]).min(0).values for row in rows]).max(0).values
        def contrib(t):
            wl, wh = torch.exp(t[0] - M), torch.exp(t[1] - M)
            nl, nh = mul_box(wl[:, None], wh[:, None], t[2], t[3])
            return wl, wh, nl, nh
        Zl = torch.zeros(1, H); Zh = torch.zeros(1, H); Nl = torch.zeros(1, H, d); Nh = torch.zeros(1, H, d)
        multi = []
        for row in rows:
            if len(row) == 1:
                wl, wh, nl, nh = contrib(row[0][0]); Zl += wl; Zh += wh; Nl += nl; Nh += nh
            else: multi.append(row)
        multi.sort(key=lambda row: -max((r[0][1] - M).max().item() for r in row))
        lab = qlab[None].clone()
        for row in multi:
            V = len(row)
            vlab = torch.stack([r[1] for r in row])                                   # (V, T, 4)
            c = [contrib(r[0]) for r in row]
            vwl = torch.stack([x[0] for x in c]); vwh = torch.stack([x[1] for x in c])
            vnl = torch.stack([x[2] for x in c]); vnh = torch.stack([x[3] for x in c])
            comp = (lab[:, None] & vlab[None]).any(-1).all(-1)                         # (S, V)
            s_idx, v_idx = comp.nonzero(as_tuple=True)
            lab = lab[s_idx] & vlab[v_idx]
            Zl, Zh = Zl[s_idx] + vwl[v_idx], Zh[s_idx] + vwh[v_idx]
            Nl, Nh = Nl[s_idx] + vnl[v_idx], Nh[s_idx] + vnh[v_idx]
            # merge by the grid of output centres
            ol = torch.minimum(Nl / Zl[..., None], Nl / Zh[..., None]); oh = torch.maximum(Nh / Zl[..., None], Nh / Zh[..., None])
            lab, Zl, Zh, Nl, Nh = greedy_merge(ol, oh, lab, Zl, Zh, Nl, Nh, self.tol_head)
            self.stats['max_states'] = max(self.stats.get('max_states', 0), Zl.shape[0])
            if Zl.shape[0] > self.max_states:
                raise RuntimeError(f'too many partial states at position {i}: {Zl.shape[0]}')
        ol = torch.minimum(Nl / Zl[..., None], Nl / Zh[..., None]).sum(1)
        oh = torch.maximum(Nh / Zl[..., None], Nh / Zh[..., None]).sum(1)
        return [(qlo + ol[s], qhi + oh[s], lab[s]) for s in range(ol.shape[0])]

    def merge_lab_grid(self, items):
        if not items: return items
        lo = torch.stack([x[0] for x in items]); hi = torch.stack([x[1] for x in items]); lab = torch.stack([x[2] for x in items])
        lo, hi, lab, _ = grid_merge(lo, hi, lab, self.tol * self.grid)
        return [(lo[s], hi[s], lab[s]) for s in range(lo.shape[0])]

if __name__ == '__main__':
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    PAT = [1, 2, 1, 2, 1, 2, 1, 1]
    tol, th, delta = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); ks = [int(a) for a in sys.argv[4:]]
    for k in ks:
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            B = Boxes6(sd, tol=tol, tol_head=th, delta=delta, max_states=200000, grid=float(__import__("os").environ.get("GRID", "0.5")))
            allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            t0 = time.time()
            try:
                lo, hi = B.bounds(allowed)
                s = B.stats
                print(f'B6 k={k:2d} {name}: P(2) in [{lo:.4f}, {hi:.4f}]  tolerances {s["levels"]} ({s["rounds"]} rounds), '
                      f'variants {s["variants_L1"]}, last {s["variants_last"]}, max partial states {s.get("max_states", 0)}  ({time.time()-t0:.1f} s)', flush=True)
            except RuntimeError as e:
                print(f'B6 k={k:2d} {name}: {e}  ({time.time()-t0:.1f} s)', flush=True)
