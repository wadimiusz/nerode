"""Mean-value bound on the tail (layer-2 MLP + final norm + logit differences) over an input box.

g(x) = g(c) + J(xi) (x - c) for some xi on the segment [c, x], which lies in the box. So
g(x) in g(c) +- sum_j max|J_ij over the box| * r_j, with r = half-width. J over the box is bounded by
forward-mode interval arithmetic (value interval and Jacobian interval carried together).
Plain interval arithmetic multiplies widths layer by layer; this form pays only |dg/dx| * width."""
import math, torch
from sibp import imat, rms_box, silu_box, mul_box
torch.set_default_dtype(torch.float64)

T_CRIT = 2.399357280515467          # zeros of silu''; extremes of silu' on an interval are at ends or +-T_CRIT

def dsilu(t):
    s = torch.sigmoid(t); return s * (1 + t * (1 - s))

def dsilu_box(lo, hi):
    cands = [dsilu(lo), dsilu(hi)]
    for tc in (-T_CRIT, T_CRIT):
        inside = (lo <= tc) & (hi >= tc)
        v = dsilu(torch.tensor(tc))
        cands.append(torch.where(inside, v, dsilu(lo)))
    c = torch.stack(cands)
    return c.min(0).values, c.max(0).values

def imm(Al, Ah, Bl, Bh):
    """Interval matrix product (A in [Al, Ah]) @ (B in [Bl, Bh]) by centre-radius."""
    Ac, Ar = (Al + Ah) / 2, (Ah - Al) / 2; Bc, Br = (Bl + Bh) / 2, (Bh - Bl) / 2
    C = Ac @ Bc; R = Ac.abs() @ Br + Ar @ Bc.abs() + Ar @ Br
    return C - R, C + R

def pmm(W, Bl, Bh):
    """Point matrix @ interval matrix."""
    Bc, Br = (Bl + Bh) / 2, (Bh - Bl) / 2
    C = W @ Bc; R = W.abs() @ Br
    return C - R, C + R

def norm_jac(xlo, xhi, g, eps):
    """Interval Jacobian of n(x) = g * x / sqrt(mean(x^2) + eps) over the box: dn_i/dx_j =
    g_i (delta_ij / r - x_i x_j / (d r^3))."""
    d = xlo.shape[0]
    absmin = torch.where((xlo <= 0) & (xhi >= 0), torch.zeros_like(xlo), torch.minimum(xlo.abs(), xhi.abs()))
    absmax = torch.maximum(xlo.abs(), xhi.abs())
    rmin = torch.sqrt((absmin ** 2).mean() + eps); rmax = torch.sqrt((absmax ** 2).mean() + eps)
    # x_i x_j interval
    pl, ph = mul_box(xlo[:, None], xhi[:, None], xlo[None, :], xhi[None, :])
    # diagonal uses x_i^2 (non-negative), tighter than the product of two independent copies
    sq_lo = absmin ** 2; sq_hi = absmax ** 2
    pl = pl.clone(); ph = ph.clone(); pl.diagonal().copy_(sq_lo); ph.diagonal().copy_(sq_hi)
    inv3l, inv3h = 1 / rmax ** 3, 1 / rmin ** 3
    tl, th = mul_box(pl, ph, torch.full_like(pl, inv3l), torch.full_like(ph, inv3h))
    Jl = -th / d; Jh = -tl / d
    eye = torch.eye(d, dtype=torch.bool)
    Jl = torch.where(eye, Jl + 1 / rmax, Jl); Jh = torch.where(eye, Jh + 1 / rmin, Jh)
    gl = torch.minimum(g[:, None] * Jl, g[:, None] * Jh); gh = torch.maximum(g[:, None] * Jl, g[:, None] * Jh)
    return gl, gh

def block_jac(lo, hi, g, Wg, Wu, Wd, eps):
    """Residual SwiGLU block y = x + Wd (silu(Wg n(x)) * Wu n(x)): plain value box of y and interval Jacobian
    dy/dx over the input box."""
    nl, nh = rms_box(lo, hi, g, eps)
    Jnl, Jnh = norm_jac(lo, hi, g, eps)
    al, ah = imat(Wg, nl, nh); bl, bh = imat(Wu, nl, nh)
    Jal, Jah = pmm(Wg, Jnl, Jnh); Jbl, Jbh = pmm(Wu, Jnl, Jnh)
    sl, sh = silu_box(al, ah); dsl, dsh = dsilu_box(al, ah)
    c1l, c1h = mul_box(dsl, dsh, bl, bh)
    t1l, t1h = mul_box(c1l[:, None], c1h[:, None], Jal, Jah)
    t2l, t2h = mul_box(sl[:, None], sh[:, None], Jbl, Jbh)
    hl, hh = mul_box(sl, sh, bl, bh)
    yl, yh = imat(Wd, hl, hh)
    Jyl, Jyh = pmm(Wd, t1l + t2l, t1h + t2h)
    eye = torch.eye(lo.shape[0])
    return lo + yl, hi + yh, Jyl + eye, Jyh + eye

def block_point(x, g, Wg, Wu, Wd, eps):
    n = g * x / torch.sqrt((x * x).mean() + eps)
    a = Wg @ n; b = Wu @ n
    return x + Wd @ (a * torch.sigmoid(a) * b)

class TailMV:
    def __init__(self, sd, c=2, layer=1):
        p = f'blocks.{layer}.'
        self.g2 = sd[p + 'norm2.weight']; self.Wg = sd[p + 'mlp.w_gate.weight']; self.Wu = sd[p + 'mlp.w_up.weight']
        self.Wd = sd[p + 'mlp.w_down.weight']; self.gf = sd['norm_f.weight']
        W = sd['lm_head.weight']; self.C = torch.stack([W[c] - W[j] for j in range(4) if j != c])
        self.eps = torch.finfo(torch.float32).eps

    def y_point(self, x):
        n = self.g2 * x / torch.sqrt((x * x).mean() + self.eps)
        a = self.Wg @ n; b = self.Wu @ n
        return x + self.Wd @ (a * torch.sigmoid(a) * b)

    def point(self, x):
        n = self.g2 * x / torch.sqrt((x * x).mean() + self.eps)
        a = self.Wg @ n; b = self.Wu @ n
        y = x + self.Wd @ (a * torch.sigmoid(a) * b)
        f = self.gf * y / torch.sqrt((y * y).mean() + self.eps)
        return self.C @ f

    def jac_box(self, lo, hi):
        # values (plain intervals) and Jacobians (interval matrices), forward mode
        nl, nh = rms_box(lo, hi, self.g2, self.eps)
        Jnl, Jnh = norm_jac(lo, hi, self.g2, self.eps)                      # (d, d)
        al, ah = imat(self.Wg, nl, nh); bl, bh = imat(self.Wu, nl, nh)
        Jal, Jah = pmm(self.Wg, Jnl, Jnh); Jbl, Jbh = pmm(self.Wu, Jnl, Jnh)   # (256, d)
        sl, sh = silu_box(al, ah); dsl, dsh = dsilu_box(al, ah)
        # dh = silu'(a) b da + silu(a) db
        c1l, c1h = mul_box(dsl, dsh, bl, bh)                                  # (256,)
        t1l, t1h = mul_box(c1l[:, None], c1h[:, None], Jal, Jah)
        t2l, t2h = mul_box(sl[:, None], sh[:, None], Jbl, Jbh)
        Jhl, Jhh = t1l + t2l, t1h + t2h
        hl, hh = mul_box(sl, sh, bl, bh)
        yl, yh = imat(self.Wd, hl, hh); yl, yh = lo + yl, hi + yh
        Jyl, Jyh = pmm(self.Wd, Jhl, Jhh)
        eye = torch.eye(lo.shape[0]); Jyl, Jyh = Jyl + eye, Jyh + eye
        # tighter value box for y by the mean-value form itself, intersected with the plain one
        c = (lo + hi) / 2; r = (hi - lo) / 2; yc = self.y_point(c)
        dev = (torch.maximum(Jyl.abs(), Jyh.abs()) * r[None]).sum(1)
        yl, yh = torch.maximum(yl, yc - dev), torch.minimum(yh, yc + dev)
        Jfl, Jfh = norm_jac(yl, yh, self.gf, self.eps)
        Jl, Jh = imm(Jfl, Jfh, Jyl, Jyh)
        return pmm(self.C, Jl, Jh)                                            # (3, d)

    def bounds(self, lo, hi):
        c = (lo + hi) / 2; r = (hi - lo) / 2
        g0 = self.point(c)
        Jl, Jh = self.jac_box(lo, hi)
        dev = (torch.maximum(Jl.abs(), Jh.abs()) * r[None]).sum(1)
        return g0 - dev, g0 + dev

    def p_bounds(self, lo, hi):
        l, u = self.bounds(lo, hi)
        return (1 / (1 + torch.exp(-l).sum())).item(), (1 / (1 + torch.exp(-u).sum())).item()

if __name__ == '__main__':
    import sys
    from audit2 import Audit, load, PAT
    sd = load(); k = int(sys.argv[1]); budget = int(sys.argv[2])
    A = Audit(sd); allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in PAT]
    r = A.run(allowed, 0.8, 'lo', budget=budget, keep_leaves=True)
    tm = TailMV(A.B.sd)
    # check the Jacobian at a point against autograd
    x0 = (A.root_box[T := len(allowed) - 1][0][0] + A.root_box[T][0][1]) / 2
    J = torch.autograd.functional.jacobian(tm.point, x0); Jl, Jh = tm.jac_box(x0, x0)
    print('jacobian check (point box):', (J - Jl).abs().max().item(), (J - Jh).abs().max().item())
    for cell, ev in sorted(r['leaves'], key=lambda x: x[1]['lo'])[:3]:
        A.evaluate(cell); lo, hi = A.dbg['inlo'], A.dbg['inhi']
        X = torch.where(torch.rand(20000, 64) < 0.5, lo, hi)
        ps = torch.tensor([1 / (1 + torch.exp(-tm.point(x)).sum()) for x in X[:2000]])
        print(f'interval {ev["lo"]:.4f}..{ev["hi"]:.4f} | mean-value {tm.p_bounds(lo, hi)} | sampled corners [{ps.min():.4f}, {ps.max():.4f}] | width {(hi-lo).max():.1f}')
