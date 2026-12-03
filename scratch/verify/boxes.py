"""Bounds for a 2-layer model over a SET of strings, weights only: several boxes per position.

The state of position i (residual stream) is not one interval box but a list of boxes; for every
string of the set, the true state lies in one of them. Boxes come from:
  - embedding: one point per allowed token;
  - attention: one output per combination of variants of the keys that can matter (a key whose
    share is provably <= DELTA in every head enters through the hull of its variants);
  - merging: boxes whose union is narrower than TOL in every coordinate are replaced by the union.
Nothing is dropped: merging only enlarges boxes. TOL is the precision axis.
Inside each box: interval arithmetic with exact RMSNorm ranges, attention shares bounded through
score differences with shares summing to 1 (fractional knapsack), W_O applied per candidate.
Layer 2 is evaluated at the last position only."""
import math, itertools, time, torch
from sibp import imat, rms_box, silu_box, mul_box
torch.set_default_dtype(torch.float64)

def knap_vec(alo, ahi, vlo, vhi):
    """alo, ahi (n,); vlo, vhi (n, m). min / max over a in box ∩ simplex, v in box of sum a_j v_j."""
    def best(v):                                         # max of sum a_j v_j, v (n, m)
        order = torch.argsort(v, dim=0, descending=True)
        vs = torch.gather(v, 0, order)
        cap = (ahi - alo)[order]                         # (n, m)
        rest = 1 - alo.sum()
        before = torch.cumsum(cap, 0) - cap
        alloc = torch.clamp(rest - before, min=0.0)
        alloc = torch.minimum(alloc, cap)
        return (alo[:, None] * v).sum(0) + (alloc * vs).sum(0)
    return -best(-vlo), best(vhi)

def dot_box(ql, qh, kl, kh):                             # q (dh,), k (n, dh) -> (n,)
    lo, hi = mul_box(ql[None], qh[None], kl, kh)
    return lo.sum(-1), hi.sum(-1)

def merge(boxes, tol):
    out = []
    for lo, hi in boxes:
        for idx, (ol, oh) in enumerate(out):
            ul, uh = torch.minimum(ol, lo), torch.maximum(oh, hi)
            if (uh - ul).max() <= tol:
                out[idx] = (ul, uh); break
        else:
            out.append((lo.clone(), hi.clone()))
    return out

class Boxes:
    def __init__(self, sd, tol=1.0, delta=1e-6, max_combos=4096):
        self.sd = {k: v.double() for k, v in sd.items()}
        self.d, self.H, self.dh = 64, 2, 32
        self.eps = torch.finfo(torch.float32).eps
        self.tol, self.delta, self.max_combos = tol, delta, max_combos
        j = torch.arange(self.dh // 2, dtype=torch.float64)
        self.inv = 10000.0 ** (-2 * j / self.dh)
        R = torch.zeros(self.dh, self.dh)
        for i in range(self.dh // 2): R[2 * i + 1, 2 * i] = -1.0; R[2 * i, 2 * i + 1] = 1.0
        self.Rm = R
        self.stats = {}

    def W(self, k): return self.sd[k]

    def rope_box(self, lo, hi, pos):
        ang = pos * self.inv
        cos = torch.repeat_interleave(torch.cos(ang), 2); sin = torch.repeat_interleave(torch.sin(ang), 2)
        M = torch.diag(cos) + self.Rm * sin[None, :]
        c, r = (lo + hi) / 2, (hi - lo) / 2
        cc, rr = c @ M, r @ M.abs()
        return cc - rr, cc + rr

    def kv(self, l, lo, hi, pos):
        """q, k (per head, roped) and u = W_O-mapped values (per head, residual space) of one state box."""
        p = f'blocks.{l}.'
        nl, nh = rms_box(lo, hi, self.W(p + 'norm1.weight'), self.eps)
        out = {}
        for name in ('Q', 'K', 'V'):
            out[name] = imat(self.W(p + f'attn.W_{name}.weight'), nl, nh)
        WO = self.W(p + 'attn.W_O.weight')
        q, k, u = [], [], []
        for h in range(self.H):
            sl = slice(h * self.dh, (h + 1) * self.dh)
            q.append(self.rope_box(out['Q'][0][sl], out['Q'][1][sl], pos))
            k.append(self.rope_box(out['K'][0][sl], out['K'][1][sl], pos))
            u.append(imat(WO[:, sl], out['V'][0][sl], out['V'][1][sl]))
        return q, k, u

    def attend(self, l, i, qbox, keys):
        """qbox: state box of query position i (one variant). keys[j] for j < i: list of (k, u) per variant.
        Returns list of state boxes after attention (residual added)."""
        H, dh = self.H, self.dh
        q_self, k_self, u_self = self.kv(l, qbox[0], qbox[1], i)
        n = i + 1
        # score intervals per key position and variant, per head
        S = []                                           # S[j][v] = (lo (H,), hi (H,))
        for j in range(i):
            row = []
            for (kk, uu) in keys[j]:
                lo = torch.stack([dot_box(q_self[h][0], q_self[h][1], kk[h][0][None], kk[h][1][None])[0][0] for h in range(H)])
                hi = torch.stack([dot_box(q_self[h][0], q_self[h][1], kk[h][0][None], kk[h][1][None])[1][0] for h in range(H)])
                row.append((lo / math.sqrt(dh), hi / math.sqrt(dh)))
            S.append(row)
        s_self = [dot_box(q_self[h][0], q_self[h][1], k_self[h][0][None], k_self[h][1][None]) for h in range(H)]
        s_self = (torch.stack([s[0][0] for s in s_self]) / math.sqrt(dh), torch.stack([s[1][0] for s in s_self]) / math.sqrt(dh))
        hull_lo = torch.stack([torch.stack([r[0] for r in S[j]]).min(0).values for j in range(i)] + [s_self[0]])   # (n, H)
        hull_hi = torch.stack([torch.stack([r[1] for r in S[j]]).max(0).values for j in range(i)] + [s_self[1]])
        # which keys can matter: upper share bound from hulls
        relevant = []
        for j in range(i):
            if len(keys[j]) < 2: continue
            for h in range(H):
                others = torch.cat([hull_lo[:j, h], hull_lo[j + 1:, h]])
                if 1 / (1 + torch.exp(others - hull_hi[j, h]).sum()) > self.delta:
                    relevant.append(j); break
        sizes = [len(keys[j]) for j in relevant]
        ncomb = math.prod(sizes) if sizes else 1
        self.stats['max_combos'] = max(self.stats.get('max_combos', 0), ncomb)
        if ncomb > self.max_combos:
            raise RuntimeError(f'too many combinations at position {i}: {ncomb} ({sizes})')
        def hull_u(j, h):
            return (torch.stack([kv[1][h][0] for kv in keys[j]]).min(0).values,
                    torch.stack([kv[1][h][1] for kv in keys[j]]).max(0).values)
        base_u = {(j, h): hull_u(j, h) for j in range(i) for h in range(H)}
        outs = []
        for combo in itertools.product(*[range(s) for s in sizes]):
            pick = dict(zip(relevant, combo))
            att_lo = torch.zeros(self.d); att_hi = torch.zeros(self.d)
            for h in range(H):
                slo = hull_lo[:, h].clone(); shi = hull_hi[:, h].clone()
                ulo = []; uhi = []
                for j in range(i):
                    if j in pick:
                        slo[j], shi[j] = S[j][pick[j]][0][h], S[j][pick[j]][1][h]
                        ulo.append(keys[j][pick[j]][1][h][0]); uhi.append(keys[j][pick[j]][1][h][1])
                    else:
                        ulo.append(base_u[j, h][0]); uhi.append(base_u[j, h][1])
                ulo.append(u_self[h][0]); uhi.append(u_self[h][1])
                D_lo = slo[:, None] - shi[None, :]; D_hi = shi[:, None] - slo[None, :]     # bounds on s_k - s_j
                eye = torch.eye(n, dtype=torch.bool)
                alo = 1 / (1 + torch.where(eye, 0.0, torch.exp(D_hi)).sum(0))
                ahi = 1 / (1 + torch.where(eye, 0.0, torch.exp(D_lo)).sum(0))
                lo_h, hi_h = knap_vec(alo, ahi, torch.stack(ulo), torch.stack(uhi))
                att_lo += lo_h; att_hi += hi_h
            outs.append((qbox[0] + att_lo, qbox[1] + att_hi))
        return outs

    def mlp(self, l, lo, hi):
        p = f'blocks.{l}.'
        nl, nh = rms_box(lo, hi, self.W(p + 'norm2.weight'), self.eps)
        gl, gh = imat(self.W(p + 'mlp.w_gate.weight'), nl, nh)
        ul, uh = imat(self.W(p + 'mlp.w_up.weight'), nl, nh)
        sl, sh = silu_box(gl, gh)
        ml, mh = mul_box(sl, sh, ul, uh)
        dl, dh_ = imat(self.W(p + 'mlp.w_down.weight'), ml, mh)
        return lo + dl, hi + dh_

    def layer(self, l, states, only_last=False):
        T = len(states)
        keys = []
        for j in range(T):
            keys.append([self.kv(l, lo, hi, j)[1:] for (lo, hi) in states[j]])
        new = []
        for i in range(T):
            if only_last and i < T - 1: new.append(None); continue
            boxes = []
            for qb in states[i]:
                for (lo, hi) in self.attend(l, i, qb, keys[:i]):
                    boxes.append(self.mlp(l, lo, hi))
            new.append(merge(boxes, self.tol))
        return new

    def bounds(self, allowed, c=2):
        E = self.W('tok_emb.weight')
        states = [merge([(E[t].clone(), E[t].clone()) for t in toks], self.tol) for toks in allowed]
        states = self.layer(0, states)
        self.stats['variants_L1'] = [len(s) for s in states]
        self.stats['width_L1'] = max((hi - lo).max().item() for s in states for lo, hi in s)
        last = self.layer(1, states, only_last=True)[-1]
        self.stats['variants_last'] = len(last)
        Wu = self.W('lm_head.weight'); plo, phi = 1.0, 0.0
        for lo, hi in last:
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
    import sys
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    PAT = [1, 2, 1, 2, 1, 2, 1, 1]
    tol, delta = float(sys.argv[1]), float(sys.argv[2]); ks = [int(a) for a in sys.argv[3:]]
    for k in ks:
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            B = Boxes(sd, tol=tol, delta=delta)
            allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            t0 = time.time()
            try:
                lo, hi = B.bounds(allowed)
                print(f'tol={tol} delta={delta} k={k:2d} {name}: P(2) in [{lo:.4f}, {hi:.4f}]  variants L1 max {max(B.stats["variants_L1"])}, '
                      f'last {B.stats["variants_last"]}, max combos {B.stats["max_combos"]}, widest box {B.stats["width_L1"]:.2f}  ({time.time()-t0:.1f} s)', flush=True)
            except RuntimeError as e:
                print(f'tol={tol} delta={delta} k={k:2d} {name}: {e}  ({time.time()-t0:.1f} s)', flush=True)
