"""Structured interval bounds for model D over a set of strings (weights only, no sampling).

A set: for each position, the allowed tokens (one token = fixed, {0,1,2} = free).
Rules beyond plain interval arithmetic:
  1. Layer 1 works per token: embedding, RMSNorm, q, k, v (with RoPE) are exact per (position, token).
  2. Attention shares are bounded through score DIFFERENCES s_k - s_j, computed exactly by enumerating
     the tokens at the (at most three) positions involved; share_j in
     [1 / (1 + sum_k exp(max(s_k - s_j))), 1 / (1 + sum_k exp(min(s_k - s_j)))].
  3. Attention output = sum_j share_j v_j with shares summing to 1: each coordinate is bounded by the
     best way to spread the probability mass inside the share bounds (a fractional knapsack).
  4. RMSNorm: exact per-coordinate range of x_i / rms(x) over a box (largest |x_i|, smallest others).
  5. Logit differences are bounded directly ((W_c - W_j) . y), not as differences of two intervals.
Layer 2 is evaluated only at the last position (scores q.k by interval dot products)."""
import math, itertools, numpy as np, torch
torch.set_default_dtype(torch.float64)

def imat(W, lo, hi):                      # y = x @ W.T for x in [lo, hi]
    c, r = (lo + hi) / 2, (hi - lo) / 2
    yc, yr = c @ W.T, r @ W.T.abs()
    return yc - yr, yc + yr

def rms_box(lo, hi, g, eps):
    """Exact range of x_i / sqrt(mean(x^2) + eps) * g_i over the box, per coordinate."""
    d = lo.shape[-1]
    absmin = torch.where((lo <= 0) & (hi >= 0), torch.zeros_like(lo), torch.minimum(lo.abs(), hi.abs()))
    sq_min = absmin ** 2
    tot = sq_min.sum(-1, keepdim=True)
    def val(xi):                          # x_i fixed at xi, others at smallest magnitude
        rest = tot - sq_min
        return xi / torch.sqrt((xi ** 2 + rest) / d + eps)
    up, dn = val(hi), val(lo)             # monotone increasing in x_i
    ylo, yhi = torch.minimum(dn, up), torch.maximum(dn, up)
    gl, gh = ylo * g, yhi * g
    return torch.minimum(gl, gh), torch.maximum(gl, gh)

def silu_box(lo, hi):
    f = lambda t: t * torch.sigmoid(t)
    a, b = f(lo), f(hi)
    m = torch.tensor(-1.2784645)
    fmin = f(m)
    mn = torch.where((lo <= m) & (hi >= m), fmin, torch.minimum(a, b))
    return mn, torch.maximum(a, b)

def mul_box(al, ah, bl, bh):
    c = torch.stack([al * bl, al * bh, ah * bl, ah * bh])
    return c.min(0).values, c.max(0).values

def knap(alo, ahi, vlo, vhi):
    """max / min of sum_j a_j v_j with a_j in [alo, ahi], sum a = 1, v_j in [vlo_j, vhi_j] (per column).
    alo, ahi: (n,), vlo, vhi: (n, m). Returns (m,), (m,)."""
    def best(v, sign):
        out = torch.empty(v.shape[1])
        for col in range(v.shape[1]):
            vv = v[:, col] * sign
            order = torch.argsort(vv, descending=True)
            a = alo.clone(); rest = 1 - a.sum()
            for j in order:
                add = min(rest.item(), (ahi[j] - alo[j]).item())
                if add <= 0: continue
                a[j] += add; rest -= add
            out[col] = (a * vv).sum() * sign
        return out
    return best(vlo, -1.0), best(vhi, 1.0)

def share_bounds(D_lo, D_hi):
    """D_lo/D_hi[k, j] = bounds on s_k - s_j (diag ignored). Returns alo, ahi over j."""
    n = D_lo.shape[0]; eye = torch.eye(n, dtype=torch.bool)
    hi_sum = torch.where(eye, torch.zeros_like(D_hi), torch.exp(D_hi)).sum(0)
    lo_sum = torch.where(eye, torch.zeros_like(D_lo), torch.exp(D_lo)).sum(0)
    return 1 / (1 + hi_sum), 1 / (1 + lo_sum)

class SIBP:
    def __init__(self, sd):
        self.sd = {k: v.double() for k, v in sd.items()}
        self.d = 64; self.H = 2; self.dh = 32; self.eps = torch.finfo(torch.float32).eps
        j = torch.arange(self.dh // 2, dtype=torch.float64)
        inv = 10000.0 ** (-2 * j / self.dh)
        self.inv = inv
        R = torch.zeros(self.dh, self.dh)
        for i in range(self.dh // 2): R[2 * i + 1, 2 * i] = -1.0; R[2 * i, 2 * i + 1] = 1.0
        self.Rm = R

    def rope(self, x, pos):               # x (..., dh); exact for points, also for boxes via cos/sin linearity
        ang = pos * self.inv
        cos = torch.repeat_interleave(torch.cos(ang), 2); sin = torch.repeat_interleave(torch.sin(ang), 2)
        return x * cos + (x @ self.Rm) * sin

    def W(self, k): return self.sd[k]

    def norm_pt(self, x, k):
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.W(k)

    def bounds(self, allowed, c=2):
        """allowed: list of token lists per position (BOS first). Bounds on P(c) at the last position."""
        T = len(allowed); sd = self.sd; H, dh = self.H, self.dh
        E = self.W('tok_emb.weight')
        n1 = self.norm_pt(E, 'blocks.0.norm1.weight')
        p = 'blocks.0.attn.'
        Q = (n1 @ self.W(p + 'W_Q.weight').T).reshape(4, H, dh)
        K = (n1 @ self.W(p + 'W_K.weight').T).reshape(4, H, dh)
        V = (n1 @ self.W(p + 'W_V.weight').T).reshape(4, H, dh)
        # per (position, token) rotated q, k
        q = {(i, t): self.rope(Q[t], i) for i in range(T) for t in allowed[i]}
        k = {(i, t): self.rope(K[t], i) for i in range(T) for t in allowed[i]}
        sc = lambda i, ti, j, tj: (q[i, ti] * k[j, tj]).sum(-1) / math.sqrt(dh)   # (H,)
        x_lo = torch.zeros(T, self.d); x_hi = torch.zeros(T, self.d)
        for i in range(T):
            # layer 1 attention at query i
            n = i + 1
            D_lo = torch.full((H, n, n), float('inf')); D_hi = torch.full((H, n, n), -float('inf'))
            for kk in range(n):
                for jj in range(n):
                    if kk == jj: continue
                    pos = sorted({i, kk, jj})
                    for combo in itertools.product(*[allowed[pp] for pp in pos]):
                        tok = dict(zip(pos, combo))
                        dlt = sc(i, tok[i], kk, tok[kk]) - sc(i, tok[i], jj, tok[jj])
                        D_lo[:, kk, jj] = torch.minimum(D_lo[:, kk, jj], dlt)
                        D_hi[:, kk, jj] = torch.maximum(D_hi[:, kk, jj], dlt)
            # value vectors mapped to the residual stream first (W_O applied per candidate, no box blow-up)
            WO = self.W(p + 'W_O.weight')
            al = torch.zeros(self.d); ah = torch.zeros(self.d)
            for h in range(H):
                alo, ahi = share_bounds(D_lo[h], D_hi[h])
                U = {t: V[t, h] @ WO[:, h * dh:(h + 1) * dh].T for t in range(4)}
                ulo = torch.stack([torch.stack([U[t] for t in allowed[j]]).min(0).values for j in range(n)])
                uhi = torch.stack([torch.stack([U[t] for t in allowed[j]]).max(0).values for j in range(n)])
                lo_h, hi_h = knap(alo, ahi, ulo, uhi)
                al += lo_h; ah += hi_h
            el = torch.stack([E[t] for t in allowed[i]]).min(0).values
            eh = torch.stack([E[t] for t in allowed[i]]).max(0).values
            x_lo[i], x_hi[i] = el + al, eh + ah
        x_lo, x_hi = self.mlp_box(x_lo, x_hi, 0)
        # layer 2, last position only
        p = 'blocks.1.attn.'
        nl, nh = rms_box(x_lo, x_hi, self.W('blocks.1.norm1.weight'), self.eps)
        ql, qh = imat(self.W(p + 'W_Q.weight'), nl[-1:], nh[-1:])
        kl, kh = imat(self.W(p + 'W_K.weight'), nl, nh)
        vl, vh = imat(self.W(p + 'W_V.weight'), nl, nh)
        def rope_box(lo, hi, pos):         # linear map per position: interval through center/radius
            c, r = (lo + hi) / 2, (hi - lo) / 2
            ang = pos * self.inv
            cos = torch.repeat_interleave(torch.cos(ang), 2); sin = torch.repeat_interleave(torch.sin(ang), 2)
            M = torch.diag(cos) + self.Rm * sin[None, :]     # x @ M
            cc, rr = c @ M, r @ M.abs()
            return cc - rr, cc + rr
        o_lo, o_hi = [], []
        for h in range(H):
            sl = slice(h * dh, (h + 1) * dh)
            qlo, qhi = rope_box(ql[0, sl], qh[0, sl], T - 1)
            klo = torch.empty(T, dh); khi = torch.empty(T, dh)
            for j in range(T): klo[j], khi[j] = rope_box(kl[j, sl], kh[j, sl], j)
            s_lo, s_hi = mul_box(qlo[None], qhi[None], klo, khi)
            s_lo, s_hi = s_lo.sum(-1) / math.sqrt(dh), s_hi.sum(-1) / math.sqrt(dh)
            D_lo = s_lo[:, None] - s_hi[None, :]; D_hi = s_hi[:, None] - s_lo[None, :]
            alo, ahi = share_bounds(D_lo, D_hi)
            lo_h, hi_h = knap(alo, ahi, vl[:, sl], vh[:, sl])
            o_lo.append(lo_h); o_hi.append(hi_h)
        al, ah = imat(self.W(p + 'W_O.weight'), torch.cat(o_lo), torch.cat(o_hi))
        yl, yh = x_lo[-1:] + al, x_hi[-1:] + ah
        yl, yh = self.mlp_box(yl, yh, 1)
        fl, fh = rms_box(yl, yh, self.W('norm_f.weight'), self.eps)
        Wu = self.W('lm_head.weight')
        dlo, dhi = [], []
        for j in range(4):
            if j == c: continue
            l, h_ = imat((Wu[c] - Wu[j])[None], fl, fh)
            dlo.append(l[0, 0]); dhi.append(h_[0, 0])
        dlo, dhi = torch.stack(dlo), torch.stack(dhi)
        self.last_widths = dict(x1=(x_hi - x_lo).max().item(), y=(yh - yl).max().item())
        return (1 / (1 + torch.exp(-dlo).sum())).item(), (1 / (1 + torch.exp(-dhi).sum())).item()

    def mlp_box(self, lo, hi, l):
        p = f'blocks.{l}.'
        nl, nh = rms_box(lo, hi, self.W(p + 'norm2.weight'), self.eps)
        gl, gh = imat(self.W(p + 'mlp.w_gate.weight'), nl, nh)
        ul, uh = imat(self.W(p + 'mlp.w_up.weight'), nl, nh)
        sl, sh = silu_box(gl, gh)
        ml, mh = mul_box(sl, sh, ul, uh)
        dl, dh_ = imat(self.W(p + 'mlp.w_down.weight'), ml, mh)
        return lo + dl, hi + dh_

if __name__ == '__main__':
    import sys, time
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    S = SIBP(sd); PAT = [1, 2, 1, 2, 1, 2, 1, 1]
    for k in [int(a) for a in sys.argv[1:]] or [0, 1, 2, 4]:
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            t0 = time.time(); lo, hi = S.bounds(allowed)
            print(f'k={k:2d} {name}: P(2) in [{lo:.4f}, {hi:.4f}]  widths {S.last_widths}  ({time.time()-t0:.1f} s)', flush=True)
