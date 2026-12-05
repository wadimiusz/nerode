"""Additive forms (3.12.2026; candidate of journal 13:06 in the concrete form of 16:00).

A cell = fixed tokens at some positions, k FREE positions (any of 0, 1, 2). Every quantity of the network is
carried as an additive form (AF) in the free tokens z_1..z_k:

    value(z)  in  c + sum_i E[i, z_i] + [rl, rh]          c (m,), E (k, 3, m), remainder box rl, rh (m,)

The additive part is a table: what each free token adds. Its max / min over the cell is exact and cheap
(sum over positions of a max over 3 tokens), and a linear map of an AF is again an AF with no loss: the fact
that one free token moves many quantities TOGETHER is kept (boxes lose it, journal 3.12 ~16:00).
Nonlinear steps keep the first-order part in the table and put a rigorous second-order bound into the remainder:
  - smooth maps (RMSNorm, SwiGLU block): mean-value form, f(x) - f(x0) - J(x0)(x - x0) = (J(xi) - J(x0))(x - x0)
    with J(xi) inside the interval Jacobian over the AF's box;
  - products (q . k, weight x value): a b = a0 b0 + (a - a0) b0 + a0 (b - b0) + (a - a0)(b - b0), the last term
    by intervals;
  - exp: e^s = e^s0 (1 + (s - s0)) + e^s0 (e^d - 1 - d), d = s - s0 in an interval;
  - ratio N / Z (attention): N/Z = N/Z0 - N0 (Z - Z0)/Z0^2 + ((Z - Z0)/Z0) (N0/Z0 - N/Z), the last term by
    intervals with N/Z inside a box known separately (a convex combination of the values).
Free variables are the TOKENS, not mixtures of tokens (mixtures are what makes CROWN vacuous here)."""
import math, torch
from sibp import imat, mul_box
from tail_mv import imm, norm_jac, block_jac, block_point
torch.set_default_dtype(torch.float64)


class AF:
    __slots__ = ('c', 'E', 'rl', 'rh')

    def __init__(self, c, E, rl=None, rh=None):
        self.c, self.E = c, E
        self.rl = torch.zeros_like(c) if rl is None else rl
        self.rh = torch.zeros_like(c) if rh is None else rh

    @staticmethod
    def const(v, k, V=3):
        return AF(v.clone(), torch.zeros(k, V, v.shape[0]))

    @property
    def k(self): return self.E.shape[0]

    def bounds(self):
        return self.c + self.E.min(1).values.sum(0) + self.rl, self.c + self.E.max(1).values.sum(0) + self.rh

    def add_part(self, Z):
        """Additive part at token assignments Z (n, k) -> (n, m). For tests."""
        idx = Z[:, :, None, None].expand(-1, -1, 1, self.E.shape[2])
        return self.c + self.E[None].expand(Z.shape[0], -1, -1, -1).gather(2, idx)[:, :, 0].sum(1)

    def center(self):
        return self.c + self.E.mean(1).sum(0) + (self.rl + self.rh) / 2

    def lin(self, W):
        """y = W x, W (n, m)."""
        rl, rh = imat(W, self.rl, self.rh)
        return AF(W @ self.c, self.E @ W.T, rl, rh)

    def shift(self, v):
        return AF(self.c + v, self.E, self.rl, self.rh)

    def scale(self, s):
        """multiply by a constant scalar s (float)."""
        if s >= 0: return AF(self.c * s, self.E * s, self.rl * s, self.rh * s)
        return AF(self.c * s, self.E * s, self.rh * s, self.rl * s)

    def __add__(self, o):
        return AF(self.c + o.c, self.E + o.E, self.rl + o.rl, self.rh + o.rh)

    def widen(self, rl, rh):
        return AF(self.c, self.E, self.rl + rl, self.rh + rh)

    def sel(self, idx):
        return AF(self.c[idx], self.E[:, :, idx], self.rl[idx], self.rh[idx])


def mv(x, fpt, jbox, J0=None):
    """Mean-value form of a smooth map f: R^m -> R^n on an AF. fpt(point) -> (n,), jbox(lo, hi) -> interval
    Jacobian (n, m) over the box."""
    x0 = x.center()
    if J0 is None: J0 = torch.autograd.functional.jacobian(fpt, x0)
    y0 = fpt(x0)
    lo, hi = x.bounds()
    Jl, Jh = jbox(lo, hi, x0)
    out = x.shift(-x0).lin(J0).shift(y0)
    rl, rh = imm(Jl - J0, Jh - J0, (lo - x0)[:, None], (hi - x0)[:, None])
    return out.widen(rl[:, 0], rh[:, 0])


def dot(a, b):
    """scalar AF a . b (vectors of the same size)."""
    a0, b0 = a.center(), b.center()
    out = a.shift(-a0).lin(b0[None]) + b.shift(-b0).lin(a0[None])
    out = out.shift(torch.tensor([a0 @ b0]))
    al, ah = a.bounds(); bl, bh = b.bounds()
    pl, ph = mul_box(al - a0, ah - a0, bl - b0, bh - b0)
    return out.widen(pl.sum()[None], ph.sum()[None])


def smul(w, u):
    """scalar AF w (m = 1) times vector AF u."""
    w0, u0 = w.center()[0], u.center()
    out = w.shift(-w.center()).lin(u0[:, None]) + u.shift(-u0).scale(float(w0))
    out = out.shift(w0 * u0)
    wl, wh = w.bounds(); ul, uh = u.bounds()
    pl, ph = mul_box((wl - w0).expand_as(ul), (wh - w0).expand_as(uh), ul - u0, uh - u0)
    return out.widen(pl, ph)


def exp_af(s, M):
    """exp(s - M) for a scalar AF s."""
    s0 = s.center()[0]; e0 = math.exp(float(s0 - M))
    sl, sh = s.bounds()
    dl, dh = float(sl - s0), float(sh - s0)
    g = lambda d: (math.exp(d) - 1 - d) if d < 700 else float('inf')
    gmin = g(min(max(0.0, dl), dh)); gmax = max(g(dl), g(dh))
    out = s.shift(-s0).scale(e0).shift(torch.tensor([e0]))
    return out.widen(torch.tensor([e0 * gmin]), torch.tensor([e0 * gmax]))


def ratio(N, Z, olo, ohi):
    """N / Z for a vector AF N and a positive scalar AF Z, with N/Z known to lie in [olo, ohi]."""
    Z0 = float(Z.center()[0]); N0 = N.center()
    out = N.scale(1 / Z0) + Z.shift(-Z.center()).lin((-N0 / Z0 ** 2)[:, None])
    zl, zh = Z.bounds()
    al, ah = (zl - Z0) / Z0, (zh - Z0) / Z0
    rl, rh = mul_box(al.expand_as(olo), ah.expand_as(ohi), N0 / Z0 - ohi, N0 / Z0 - olo)
    return out.widen(rl, rh)


def hull(afs_by_token, slot):
    """Combine AFs computed for each value t of the free token at variable slot 'slot' (where they do not depend
    on it) into one AF that does: table entry E[slot, t] = c_t - c_ref, the rest of the difference -> remainder."""
    ts = sorted(afs_by_token); ref = afs_by_token[ts[0]]
    E = ref.E.clone(); rl = torch.full_like(ref.c, float('inf')); rh = torch.full_like(ref.c, -float('inf'))
    for t in ts:
        a = afs_by_token[t]
        E[slot, t] = a.c - ref.c
        D = a.E - ref.E; D[slot] = 0
        dl = D.min(1).values.sum(0) + a.rl; dh = D.max(1).values.sum(0) + a.rh
        rl = torch.minimum(rl, dl); rh = torch.maximum(rh, dh)
    return AF(ref.c.clone(), E, rl, rh)


# ---- RMSNorm over a box, with the norm range taken from the AF's centre (journal 3.12: on small-norm states the
# per-coordinate box lets the rms go to ~0, and 1/r^3 in the Jacobian explodes) ----
from sibp import rms_box, silu_box
from tail_mv import dsilu_box, pmm


def r_range(lo, hi, x0, eps):
    """Range of r = sqrt(mean(x^2) + eps) over the box, also using |x| >= |x0| - max|x - x0| (x0 inside the box)."""
    d = lo.shape[0]
    absmin = torch.where((lo <= 0) & (hi >= 0), torch.zeros_like(lo), torch.minimum(lo.abs(), hi.abs()))
    absmax = torch.maximum(lo.abs(), hi.abs())
    rmin = torch.sqrt((absmin ** 2).mean() + eps); rmax = torch.sqrt((absmax ** 2).mean() + eps)
    R = torch.maximum((lo - x0).abs(), (hi - x0).abs()).norm(); n0 = x0.norm()
    rmin = torch.maximum(rmin, torch.sqrt(torch.clamp(n0 - R, min=0) ** 2 / d + eps))
    rmax = torch.minimum(rmax, torch.sqrt((n0 + R) ** 2 / d + eps))
    return rmin, rmax


def norm_box2(lo, hi, g, eps, x0):
    rmin, rmax = r_range(lo, hi, x0, eps)
    yl, yh = mul_box(lo, hi, 1 / rmax, 1 / rmin)
    bl, bh = rms_box(lo, hi, torch.ones_like(g), eps)
    yl, yh = torch.maximum(yl, bl), torch.minimum(yh, bh)
    return torch.minimum(yl * g, yh * g), torch.maximum(yl * g, yh * g)


def norm_jac2(lo, hi, g, eps, x0):
    d = lo.shape[0]
    rmin, rmax = r_range(lo, hi, x0, eps)
    pl, ph = mul_box(lo[:, None], hi[:, None], lo[None, :], hi[None, :])
    absmin = torch.where((lo <= 0) & (hi >= 0), torch.zeros_like(lo), torch.minimum(lo.abs(), hi.abs()))
    absmax = torch.maximum(lo.abs(), hi.abs())
    pl = pl.clone(); ph = ph.clone(); pl.diagonal().copy_(absmin ** 2); ph.diagonal().copy_(absmax ** 2)
    tl, th = mul_box(pl, ph, torch.full_like(pl, 1 / rmax ** 3), torch.full_like(ph, 1 / rmin ** 3))
    Jl = -th / d; Jh = -tl / d
    eye = torch.eye(d, dtype=torch.bool)
    Jl = torch.where(eye, Jl + 1 / rmax, Jl); Jh = torch.where(eye, Jh + 1 / rmin, Jh)
    return torch.minimum(g[:, None] * Jl, g[:, None] * Jh), torch.maximum(g[:, None] * Jl, g[:, None] * Jh)


def block_jac2(lo, hi, x0, g, Wg, Wu, Wd, eps):
    """Interval Jacobian of the residual SwiGLU block over the box (as tail_mv.block_jac, with norm_box2/norm_jac2)."""
    nl, nh = norm_box2(lo, hi, g, eps, x0)
    Jnl, Jnh = norm_jac2(lo, hi, g, eps, x0)
    al, ah = imat(Wg, nl, nh); bl, bh = imat(Wu, nl, nh)
    Jal, Jah = pmm(Wg, Jnl, Jnh); Jbl, Jbh = pmm(Wu, Jnl, Jnh)
    sl, sh = silu_box(al, ah); dsl, dsh = dsilu_box(al, ah)
    c1l, c1h = mul_box(dsl, dsh, bl, bh)
    t1l, t1h = mul_box(c1l[:, None], c1h[:, None], Jal, Jah)
    t2l, t2h = mul_box(sl[:, None], sh[:, None], Jbl, Jbh)
    Jyl, Jyh = pmm(Wd, t1l + t2l, t1h + t2h)
    eye = torch.eye(lo.shape[0])
    return Jyl + eye, Jyh + eye


def combine(branches, slots):
    """branches: list of (assignment tuple a for the variable slots 'slots', AF computed with those tokens fixed,
    i.e. not depending on these slots). Returns one AF over all slots: the branch constants are fitted by an
    additive table over 'slots' (least squares); every misfit and every difference of the other tables goes into
    the remainder, branch by branch (sound: each string lies in exactly one branch)."""
    A = torch.tensor([a for a, _ in branches]); n = len(branches); K = len(slots)
    C = torch.stack([af.c for _, af in branches])                          # (n, m)
    D = torch.zeros(n, 1 + 3 * K); D[:, 0] = 1
    for q in range(K): D[torch.arange(n), 1 + 3 * q + A[:, q]] = 1
    coef = torch.linalg.lstsq(D, C).solution                               # (1 + 3K, m)
    fit = D @ coef
    E = torch.stack([af.E for _, af in branches]).mean(0)
    for q, s in enumerate(slots): E[s] = coef[1 + 3 * q: 4 + 3 * q]
    rl = torch.full_like(C[0], float('inf')); rh = torch.full_like(C[0], -float('inf'))
    for b, (a, af) in enumerate(branches):
        Dd = af.E - E
        for s in slots: Dd[s] = 0
        rl = torch.minimum(rl, C[b] - fit[b] + Dd.min(1).values.sum(0) + af.rl)
        rh = torch.maximum(rh, C[b] - fit[b] + Dd.max(1).values.sum(0) + af.rh)
    return AF(coef[0].clone(), E, rl, rh)


def bilin(a, b, reduce):
    """Product of two AFs, elementwise (a may be scalar, m = 1, and broadcasts), summed over coordinates if
    'reduce'. Terms that depend on ONE free token (a's and b's table entries of the same slot) go into the table
    exactly; cross terms of two different slots are bounded pair by pair over their 3 x 3 token values; terms with
    a remainder by intervals. (Journal 3.12: weight and value of a position both depend on its own token; bounding
    their product as if independent blew the attention output up.)"""
    red = (lambda x: x.sum(-1, keepdim=True)) if reduce else (lambda x: x)
    ma = a.E.mean(1, keepdim=True); mb = b.E.mean(1, keepdim=True)
    Ea, Eb = a.E - ma, b.E - mb                                                 # centred tables
    ca, cb = a.c + ma.sum((0, 1)), b.c + mb.sum((0, 1))
    c = red(ca * cb)
    E = red(ca * Eb + cb * Ea + Ea * Eb)
    k = a.E.shape[0]
    cl = torch.zeros_like(c); ch = torch.zeros_like(c)
    if k > 1:
        # pair (i, l), tokens (t, u): Ea[i,t] Eb[l,u] + Ea[l,u] Eb[i,t]
        P = Ea[:, :, None, None] * Eb[None, None]                               # (k, 3, k, 3, m)
        Q = P + P.permute(2, 3, 0, 1, 4)
        Q = red(Q) if reduce else Q
        iu = torch.triu(torch.ones(k, k, dtype=torch.bool), 1)                  # i < l
        mn = Q.amin((1, 3)); mx = Q.amax((1, 3))                                # (k, k, m)
        cl = mn[iu].sum(0); ch = mx[iu].sum(0)
    # remainder terms: (A + ra)(B + rb) - A B with A, B the additive parts
    Al = ca + Ea.min(1).values.sum(0); Ah = ca + Ea.max(1).values.sum(0)
    Bl = cb + Eb.min(1).values.sum(0); Bh = cb + Eb.max(1).values.sum(0)
    t1 = mul_box(a.rl.expand_as(Bl) if a.rl.shape != Bl.shape else a.rl, a.rh.expand_as(Bh) if a.rh.shape != Bh.shape else a.rh, Bl, Bh)
    t2 = mul_box(Al.expand_as(b.rl) if Al.shape != b.rl.shape else Al, Ah.expand_as(b.rh) if Ah.shape != b.rh.shape else Ah, b.rl, b.rh)
    t3 = mul_box(a.rl.expand_as(b.rl) if a.rl.shape != b.rl.shape else a.rl, a.rh.expand_as(b.rh) if a.rh.shape != b.rh.shape else a.rh, b.rl, b.rh)
    rl = t1[0] + t2[0] + t3[0]; rh = t1[1] + t2[1] + t3[1]
    if reduce: rl, rh = rl.sum(-1, keepdim=True), rh.sum(-1, keepdim=True)
    return AF(c, E, cl + rl, ch + rh)


def dot2(a, b): return bilin(a, b, True)
def smul2(w, u): return bilin(w, u, False)


def ratio_range(N, Z, iters=60):
    """Per-coordinate range of N/Z over the cell (Z > 0), by Dinkelbach on the additive parts; remainders are taken
    at both ends of the denominator (n/z is monotone in z for a fixed n), so the result is sound."""
    out = []
    for sgn in (1.0, -1.0):                                  # sgn = 1: max of N/Z; sgn = -1: max of -N/Z
        cN = sgn * N.c; EN = sgn * N.E                        # (m,), (k, V, m)
        rN = sgn * (N.rh if sgn > 0 else N.rl)
        best = None
        for rz in (Z.rl, Z.rh):
            cZ = Z.c + rz; EZ = Z.E                           # scalar: (1,), (k, V, 1)
            mu = (cN + rN + EN.mean(1).sum(0)) / (cZ + EZ.mean(1).sum(0))
            for _ in range(iters):
                val = EN - mu[None, None] * EZ               # (k, V, m)
                ch = val.argmax(1)                            # (k, m)
                num = cN + rN + EN.gather(1, ch[:, None]).squeeze(1).sum(0)
                den = cZ + EZ.expand_as(EN).gather(1, ch[:, None]).squeeze(1).sum(0)
                new = num / den
                if (new - mu).abs().max() <= 1e-13: mu = torch.maximum(mu, new); break
                mu = torch.maximum(mu, new)
            best = mu if best is None else torch.maximum(best, mu)
        out.append(best)
    return -out[1], out[0]


def combine_vars(branches, S, V):
    """branches: [(values of the variables S, AF that does not depend on them)]. One AF: table entries of S from
    a least-squares additive fit of the branch constants, misfit and other differences -> remainder."""
    A = torch.tensor([a for a, _ in branches]); n = len(branches)
    cols = [torch.ones(n)]
    nv = [int(A[:, q].max()) + 1 for q in range(len(S))]
    for q in range(len(S)): cols += [(A[:, q] == t).double() for t in range(nv[q])]
    D = torch.stack(cols, 1)
    C = torch.stack([af.c for _, af in branches])
    coef = torch.linalg.lstsq(D, C).solution
    fit = D @ coef
    E = torch.stack([af.E for _, af in branches]).mean(0)
    off = 1
    for q, v in enumerate(S):
        idx = torch.arange(V) % nv[q]
        E[v] = coef[off + idx]; off += nv[q]
    rl = torch.full_like(C[0], float('inf')); rh = torch.full_like(C[0], -float('inf'))
    for b, (a, af) in enumerate(branches):
        Dd = af.E - E
        for v in S: Dd[v] = 0
        rl = torch.minimum(rl, C[b] - fit[b] + Dd.min(1).values.sum(0) + af.rl)
        rh = torch.maximum(rh, C[b] - fit[b] + Dd.max(1).values.sum(0) + af.rh)
    return AF(coef[0].clone(), E, rl, rh)
