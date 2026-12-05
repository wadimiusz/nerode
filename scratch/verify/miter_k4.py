"""Miter on one window (c003, 4.12.2026): bound ONE signed output inequality of the open clean model over a
k = 4 window by a sparse degree-2 (Shor) moment relaxation of the network's constraint graph, compiled from
the weights only.  Compare: the same relaxation with the layer-2 read TIED (the read in the residual and the
read entering MLP L2 are one variable) vs UNTIED (MLP L2 gets a fresh copy of the read, bounded only by its
box); and a box bound (IBP + norm ball) on the same inequality.  Enumeration of the 81 strings is done LAST.

Window (preregistered in miter_k4_report.md): BOS + 9 symbols, free positions 1..4, suffix 20000 (positions
5..9), flip-flop state 1, q = (0.6, 0.12, 0.28); inequality p_1 <= q_1 + 0.1.

Graph (variables; every relation is an equation or a validated outer enclosure):
  u[s,a]            one-hot of free positions; u^2 = u, u_a u_b = 0, sum_a u = 1 (pairwise moments exact)
  L1 read           pi[p,h,a] * D[p,h](u) = N[p,h,a](u)  (D, N linear in u: matrix of reads, query fixed);
                    free query: w[p,b,h,a] = u[p,b] * pi[p,h,a], w * D^b(u) = u[p,b] * N^b(u)
  x1                = E[tok] + sum pi c[h,a]           (exact; value depends only on the token)
  RMSNorm           n^2 = eps + |x|^2/64, n z = g * x, |z/g|^2 in [64(1 - eps/n_lo^2), 64]
  SwiGLU gate i     s_i in linear outer enclosures of silu on the gate's range, m_i = s_i * U_i by McCormick
  L2 scores         sigma[h,s] = zz_9^T A[h,s] zz_s  (cross moments in a block [1, zz_9, zz_s, t_s])
  exp               t = exp(sigma - shift): tangents below, chord above
  L2 read           sum_s t_s * y_i = sum_s t_s * v_s,i  (moments X[t_s, y], X[t_s, zz_s])
  r = h1_9 + W_O y; MLP L2 on r (TIED) or on r' = h1_9 + W_O y' (UNTIED, y' fresh in y's box)
  f = r + MLP2;  nf wf = gf * f;  delta_c = (E_c - E_1) . wf;  p_1 <= 1 / (1 + sum_c exp(min delta_c)).
Second moments that are not in any block are dropped (sound: dropping constraints only loosens).

Usage: python miter_k4.py [--mode tied|untied|box|enum|check|all] [--solver SCS|CLARABEL]
"""
import os, sys, json, time, math, itertools, argparse
import numpy as np, torch
torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CKPT = os.path.join(ROOT, 'scratch/open/open_clean.pt')
EPS = float(torch.finfo(torch.float32).eps)          # nn.RMSNorm(eps=None) on float32 weights
D, H, DH = 64, 2, 32
T = 9; FREE = [1, 2, 3, 4]; SUFFIX = [2, 0, 0, 0, 0]; BOS = 3
Q_SPEC = np.array([0.6, 0.12, 0.28]); J = 1; BAND = 0.1
TOKS = [BOS] + [None] * len(FREE) + SUFFIX            # None = free
NPOS = T + 1


# ---------------------------------------------------------------- weights
def load():
    sd = torch.load(CKPT, map_location='cpu'); sd = sd.get('model', sd)
    W = {k: v.double().numpy() for k, v in sd.items()}
    return W

def rot(pos):
    inv = 10000.0 ** (-2 * np.arange(DH // 2) / DH)
    R = np.zeros((DH, DH))
    for j, th in enumerate(pos * inv):
        c, s = math.cos(th), math.sin(th)
        R[2 * j:2 * j + 2, 2 * j:2 * j + 2] = [[c, -s], [s, c]]
    return R

class Net:
    def __init__(self, W):
        self.W = W; self.E = W['tok_emb.weight']
        self.R = [rot(p) for p in range(NPOS)]
        b = lambda l, n: W[f'blocks.{l}.{n}']
        self.L = []
        for l in range(2):
            d = dict(g1=b(l, 'norm1.weight'), g2=b(l, 'norm2.weight'), WQ=b(l, 'attn.W_Q.weight'),
                     WK=b(l, 'attn.W_K.weight'), WV=b(l, 'attn.W_V.weight'), WO=b(l, 'attn.W_O.weight'),
                     Wg=b(l, 'mlp.w_gate.weight'), Wu=b(l, 'mlp.w_up.weight'), Wd=b(l, 'mlp.w_down.weight'))
            self.L.append(d)
        self.gf = W['norm_f.weight']
        # layer 1: everything is a function of tokens
        L1 = self.L[0]
        en = np.stack([self.rms(self.E[a], L1['g1']) for a in range(4)])            # (4, d)
        self.q1 = [en @ L1['WQ'][h * DH:(h + 1) * DH].T for h in range(H)]          # (4, dh)
        self.k1 = [en @ L1['WK'][h * DH:(h + 1) * DH].T for h in range(H)]
        v1 = [en @ L1['WV'][h * DH:(h + 1) * DH].T for h in range(H)]
        self.c1 = np.stack([v1[h] @ L1['WO'][:, h * DH:(h + 1) * DH].T for h in range(H)])  # (H, 4, d)
        # layer 2 bilinear score matrices A[h][s] (query at T, key at s), acting on normalised zz = g1 * x/n
        L2 = self.L[1]
        self.A2 = [[L2['WQ'][h * DH:(h + 1) * DH].T @ self.R[T].T @ self.R[s] @ L2['WK'][h * DH:(h + 1) * DH] / math.sqrt(DH)
                    for s in range(NPOS)] for h in range(H)]                           # (d, d) on zz (already * g1)
        self.WV2 = [L2['WV'][h * DH:(h + 1) * DH] for h in range(H)]                  # (dh, d)
        self.WO2 = [L2['WO'][:, h * DH:(h + 1) * DH] for h in range(H)]               # (d, dh)

    @staticmethod
    def rms(x, g):
        return g * x / np.sqrt(EPS + (x * x).mean(-1, keepdims=True))

    def K1(self, h, b, a, p, s):
        """layer-1 unnormalised weight: query token b at p, key token a at s"""
        return math.exp(self.q1[h][b] @ self.R[p].T @ self.R[s] @ self.k1[h][a] / math.sqrt(DH))

    @staticmethod
    def silu(x): return x / (1 + np.exp(-x))

    def mlp(self, l, x):
        L = self.L[l]; z = self.rms(x, L['g2'])
        return x + (self.silu(z @ L['Wg'].T) * (z @ L['Wu'].T)) @ L['Wd'].T

    def forward(self, toks):
        """reference forward of one string (list of ints, BOS first) -> probabilities at the last position"""
        n = len(toks); x = self.E[toks]
        for l in range(2):
            L = self.L[l]; z = self.rms(x, L['g1']); out = np.zeros_like(x)
            for h in range(H):
                q = z @ L['WQ'][h * DH:(h + 1) * DH].T; k = z @ L['WK'][h * DH:(h + 1) * DH].T; v = z @ L['WV'][h * DH:(h + 1) * DH].T
                qr = np.stack([self.R[p] @ q[p] for p in range(n)]); kr = np.stack([self.R[p] @ k[p] for p in range(n)])
                S = qr @ kr.T / math.sqrt(DH); S[np.triu_indices(n, 1)] = -np.inf
                P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
                out += (P @ v) @ L['WO'][:, h * DH:(h + 1) * DH].T
            x = self.mlp(l, x + out)
        lg = self.rms(x[-1], self.gf) @ self.E.T
        e = np.exp(lg - lg.max()); return e / e.sum()


# ---------------------------------------------------------------- layer-1 read structure (from weights)
def l1_terms(net, p, h, b):
    """for query token b at position p: constant (d0, n0[a]) from fixed keys and, per free key position s<p (and
    s = p if p is free, own token = b), the weights K[s][a].  Returns d0, n0 (4,), list of (s, K (4,))."""
    d0 = 0.0; n0 = np.zeros(4); free = []
    for s in range(p + 1):
        if s == p and TOKS[p] is None:                   # own token is the query token b
            k = net.K1(h, b, b, p, s); d0 += k; n0[b] += k
        elif TOKS[s] is None:
            free.append((s, np.array([net.K1(h, b, a, p, s) if a < 3 else 0.0 for a in range(4)])))
        else:
            k = net.K1(h, b, TOKS[s], p, s); d0 += k; n0[TOKS[s]] += k
    return d0, n0, free

def share_range(d0, n0, free, a):
    """exact range of pi_a = (n0_a + sum_s [x_s=a] K_s) / (d0 + sum_s K_s[x_s]) over the product set (Dinkelbach)"""
    out = []
    for sg in (1.0, -1.0):                          # sg = 1: max, sg = -1: min
        mu = n0[a] / d0
        for _ in range(200):
            tn, td = n0[a], d0
            for s, K in free:
                c = max(range(3), key=lambda c: sg * ((K[c] if c == a else 0.0) - mu * K[c]))
                tn += K[c] if c == a else 0.0; td += K[c]
            new = tn / td
            if abs(new - mu) < 1e-15: break
            mu = new
        out.append(mu)
    return min(out), max(out)

def l1_pi_ranges(net, p):
    """per query token b allowed at p: (H, 4) lo, hi of pi"""
    bs = [TOKS[p]] if TOKS[p] is not None else [0, 1, 2]
    res = {}
    for b in bs:
        lo = np.zeros((H, 4)); hi = np.zeros((H, 4))
        for h in range(H):
            d0, n0, free = l1_terms(net, p, h, b)
            for a in range(4):
                lo[h, a], hi[h, a] = share_range(d0, n0, free, a)
        res[b] = (np.clip(lo - 1e-12, 0, 1), np.clip(hi + 1e-12, 0, 1))
    return res


# ---------------------------------------------------------------- box bounds (IBP + norm ball)
def knap_max(lo, hi, c):
    """max of c.pi over pi in [lo, hi], sum pi = 1"""
    pi = lo.copy(); rest = 1 - lo.sum()
    for i in np.argsort(-c):
        add = min(hi[i] - lo[i], max(rest, 0)); pi[i] += add; rest -= add
    return c @ pi

def imat(Wm, lo, hi):
    c = (lo + hi) / 2; r = (hi - lo) / 2
    return Wm @ c - np.abs(Wm) @ r, Wm @ c + np.abs(Wm) @ r

def rms_box(lo, hi, g):
    """box of g * x / sqrt(eps + |x|^2/d) over the box x in [lo, hi]; also |x_hat| <= sqrt(d)"""
    sqmin = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(lo ** 2, hi ** 2)); sqmax = np.maximum(lo ** 2, hi ** 2)
    Rlo = sqmin.sum() - sqmin; Rhi = sqmax.sum() - sqmax
    f = lambda x, R: x / np.sqrt(EPS + (x * x + R) / D)
    up = np.where(hi >= 0, f(hi, Rlo), f(hi, Rhi)); dn = np.where(lo >= 0, f(lo, Rhi), f(lo, Rlo))
    up = np.minimum(up, math.sqrt(D)); dn = np.maximum(dn, -math.sqrt(D))
    zl = np.minimum(g * dn, g * up); zh = np.maximum(g * dn, g * up)
    nlo = math.sqrt(EPS + sqmin.sum() / D); nhi = math.sqrt(EPS + sqmax.sum() / D)
    return zl, zh, nlo, nhi

SILU_MIN_X, SILU_MIN = -1.2784645427610738, -0.2784645427610738
def silu_box(lo, hi):
    s = Net.silu
    a, b = s(lo), s(hi)
    mn = np.where((lo <= SILU_MIN_X) & (hi >= SILU_MIN_X), SILU_MIN, np.minimum(a, b))
    return mn - 1e-12, np.maximum(a, b) + 1e-12

def mul_box(al, ah, bl, bh):
    c = np.stack([al * bl, al * bh, ah * bl, ah * bh]); return c.min(0), c.max(0)

def mlp_box(net, l, lo, hi, ball=True):
    L = net.L[l]; zl, zh, nlo, nhi = rms_box(lo, hi, L['g2'])
    Gl, Gh = imat(L['Wg'], zl, zh); Ul, Uh = imat(L['Wu'], zl, zh)
    if ball:  # |z/g| <= 8
        rg = math.sqrt(D) * np.linalg.norm(L['Wg'] * L['g2'][None], axis=1); ru = math.sqrt(D) * np.linalg.norm(L['Wu'] * L['g2'][None], axis=1)
        Gl, Gh = np.maximum(Gl, -rg), np.minimum(Gh, rg); Ul, Uh = np.maximum(Ul, -ru), np.minimum(Uh, ru)
    sl, sh = silu_box(Gl, Gh); ml, mh = mul_box(sl, sh, Ul, Uh)
    ol, oh = imat(L['Wd'], ml, mh)
    return dict(z=(zl, zh), n=(nlo, nhi), G=(Gl, Gh), U=(Ul, Uh), s=(sl, sh), m=(ml, mh), out=(lo + ol, hi + oh))

def boxes(net, untied=False):
    """IBP through the window. Returns dict of ranges used by the relaxation and the final p_1 bound."""
    B = {'pi': {}, 'x1': {}, 'mlp1': {}, 'h1': {}, 'zz': {}, 'n2': {}}
    for p in range(NPOS):
        if p == 0:
            x = net.E[BOS] + net.c1[:, BOS].sum(0); B['x1'][p] = (x, x)
        else:
            pr = l1_pi_ranges(net, p); B['pi'][p] = pr
            lo = np.full(D, np.inf); hi = np.full(D, -np.inf)
            for b, (pl, ph) in pr.items():
                for i in range(D):
                    v = net.E[b, i]; vl = v; vh = v
                    for h in range(H):
                        vh += knap_max(pl[h], ph[h], net.c1[h, :, i]); vl -= knap_max(pl[h], ph[h], -net.c1[h, :, i])
                    lo[i] = min(lo[i], vl); hi[i] = max(hi[i], vh)
            B['x1'][p] = (lo, hi)
        m = mlp_box(net, 0, *B['x1'][p]); B['mlp1'][p] = m; B['h1'][p] = m['out']
        zl, zh, nlo, nhi = rms_box(*B['h1'][p], net.L[1]['g1']); B['zz'][p] = (zl, zh); B['n2'][p] = (nlo, nhi)
    g = net.L[1]['g1']
    sig = np.zeros((H, NPOS, 2));
    for h in range(H):
        for s in range(NPOS):
            A = net.A2[h][s]; (al, ah), (bl, bh) = B['zz'][T], B['zz'][s]
            # interval bilinear
            c = np.stack([np.outer(al, bl), np.outer(al, bh), np.outer(ah, bl), np.outer(ah, bh)])
            lo = np.minimum(A * c.min(0), A * c.max(0)).sum(); hi = np.maximum(A * c.min(0), A * c.max(0)).sum()
            Ag = g[:, None] * A * g[None, :]
            if s == T:
                ev = np.linalg.eigvalsh((Ag + Ag.T) / 2); bl_, bh_ = D * ev[0], D * ev[-1]
            else:
                nrm = np.linalg.norm(Ag, 2); bl_, bh_ = -D * nrm, D * nrm
            sig[h, s] = max(lo, bl_), min(hi, bh_)
    B['sigma'] = sig
    B['shift'] = sig[:, :, 1].max(1)                                                   # per head
    # read: weights alpha_s in [t_lo/(t_lo + sum others t_hi), t_hi/(t_hi + sum others t_lo)]
    ys = []
    for h in range(H):
        tl = np.exp(sig[h, :, 0] - B['shift'][h]); th = np.exp(sig[h, :, 1] - B['shift'][h])
        al = tl / (tl + th.sum() - th); ah = th / (th + tl.sum() - tl)
        vl = np.zeros((NPOS, DH)); vh = np.zeros((NPOS, DH))
        for s in range(NPOS): vl[s], vh[s] = imat(net.WV2[h], *B['zz'][s])
        yl = np.array([-knap_max(al, ah, -vl[:, i]) for i in range(DH)]); yh = np.array([knap_max(al, ah, vh[:, i]) for i in range(DH)])
        ys.append((yl, yh))
    B['y'] = ys
    rl, rh = B['h1'][T]
    rl = rl.copy(); rh = rh.copy()
    for h in range(H):
        ol, oh = imat(net.WO2[h], *ys[h]); rl += ol; rh += oh
    B['r'] = (rl, rh)
    m2 = mlp_box(net, 1, rl, rh); B['mlp2'] = m2
    fl = rl + imat(net.L[1]['Wd'], *m2['m'])[0]; fh = rh + imat(net.L[1]['Wd'], *m2['m'])[1]
    B['f'] = (fl, fh)
    wl, wh, nlo, nhi = rms_box(fl, fh, net.gf); B['wf'] = (wl, wh); B['nf'] = (nlo, nhi)
    dl = {}
    for c in (0, 2, 3):
        e = net.E[c] - net.E[J]
        lo = imat(e[None], wl, wh)[0][0]; dl[c] = max(lo, -math.sqrt(D) * np.linalg.norm(e * net.gf))
    B['delta_lo'] = dl
    B['p1_hi'] = 1 / (1 + sum(math.exp(v) for v in dl.values()))
    return B


def oracle_boxes(net, B):
    """DIAGNOSTIC ONLY (uses all 81 strings): replace node ranges up to the MLP L2 gates by their exact hulls over
    the window; f, wf, nf are then re-derived by IBP from those hulls.  Not a weights-only method."""
    import copy
    vals = [witness_values(net, B, c) for c in itertools.product(range(3), repeat=len(FREE))]
    hull = lambda key: (np.min([v[key] for v in vals], 0) - 1e-9, np.max([v[key] for v in vals], 0) + 1e-9)
    O = copy.deepcopy(B)
    for p in range(1, NPOS):
        O['x1'][p] = hull(('x1', p)); O['h1'][p] = hull(('h1', p)); O['zz'][p] = hull(('zzv', p)); O['n2'][p] = hull(('n2v', p))
        mb = O['mlp1'][p]; nm = f'mlp1_{p}'
        mb['z'] = hull(('zg', nm)); mb['n'] = hull(('nn', nm)); mb['G'] = hull(('G', nm)); mb['U'] = hull(('U', nm)); mb['s'] = hull(('s', nm)); mb['m'] = hull(('m', nm))
    for h in range(H):
        lo, hi = hull(('sig', h)); O['sigma'][h, :, 0] = lo; O['sigma'][h, :, 1] = hi
        O['y'][h] = hull(('yp', h))
    O['shift'] = O['sigma'][:, :, 1].max(1)
    O['r'] = hull(('rv',))
    mb = O['mlp2']; nm = 'mlp2'
    mb['z'] = hull(('zg', nm)); mb['n'] = hull(('nn', nm)); mb['G'] = hull(('G', nm)); mb['U'] = hull(('U', nm)); mb['s'] = hull(('s', nm)); mb['m'] = hull(('m', nm))
    fl = O['r'][0] + imat(net.L[1]['Wd'], *mb['m'])[0]; fh = O['r'][1] + imat(net.L[1]['Wd'], *mb['m'])[1]
    O['f'] = (fl, fh); wl, wh, nlo, nhi = rms_box(fl, fh, net.gf); O['wf'] = (wl, wh); O['nf'] = (nlo, nhi)
    dl = {}
    for c in (0, 2, 3):
        e = net.E[c] - net.E[J]; dl[c] = max(imat(e[None], wl, wh)[0][0], -math.sqrt(D) * np.linalg.norm(e * net.gf))
    O['delta_lo'] = dl; O['p1_hi'] = 1 / (1 + sum(math.exp(v) for v in dl.values()))
    O['f_true'] = hull(('fv',))
    return O


# ---------------------------------------------------------------- linear outer enclosures
def lin_enclosure(f, df, lo, hi, n_tan=3, grid=400, lip=None):
    """lines (a, b) with f(x) >= a x + b (lower) and f(x) <= a x + b (upper) on [lo, hi]; checked on a grid,
    shifted by the max violation plus a Lipschitz allowance between grid points."""
    xs = np.linspace(lo, hi, grid); fx = f(xs); hstep = (hi - lo) / (grid - 1)
    L, U = [], []
    pts = np.linspace(lo, hi, n_tan + 2)[1:-1]
    cands = [(df(a), f(a) - df(a) * a) for a in pts]
    if hi > lo: cands.append(((f(hi) - f(lo)) / (hi - lo), f(lo) - (f(hi) - f(lo)) / (hi - lo) * lo))
    for a, b in cands:
        lp = (lip if lip is not None else np.abs(df(xs)).max()) + abs(a)
        L.append((a, b - max(0.0, (a * xs + b - fx).max()) - lp * hstep / 2 - 1e-12))
        U.append((a, b + max(0.0, (fx - a * xs - b).max()) + lp * hstep / 2 + 1e-12))
    return L, U

def dsilu(x):
    s = 1 / (1 + np.exp(-x)); return s * (1 + x * (1 - s))


# ---------------------------------------------------------------- witness (debug only)
def witness_values(net, B, free_toks):
    toks = [BOS] + list(free_toks) + SUFFIX; val = {}
    for s_ in FREE:
        for a in range(3): val[('u', (s_, a))] = float(toks[s_] == a)
    def mlpv(l, x, name, mname):
        L = net.L[l]; n = math.sqrt(EPS + (x @ x) / D); z = L['g2'] * x / n
        G = L['Wg'] @ z; U = L['Wu'] @ z; sv = Net.silu(G); m = sv * U
        val[(name, 'n')] = n
        for i in range(D): val[(name, 'z', i)] = x[i] / n
        val[('s', mname)] = sv; val[('m', mname)] = m; val[('G', mname)] = G; val[('U', mname)] = U; val[('zg', mname)] = z; val[('nn', mname)] = n
        return x + L['Wd'] @ m
    h1 = {}
    for p in range(NPOS):
        b = toks[p]; x = net.E[b].copy()
        for h in range(H):
            K = np.array([net.K1(h, b, toks[s_], p, s_) for s_ in range(p + 1)])
            pi = np.array([K[[i for i in range(p + 1) if toks[i] == a]].sum() for a in range(4)]) / K.sum()
            x += pi @ net.c1[h]
            for a in range(4):
                val[('pi', p, h, a)] = pi[a]
                for b2 in range(3): val[('w', p, b2, h, a)] = pi[a] * float(b2 == b)
        val[('x1', p)] = x.copy(); h1[p] = mlpv(0, x, f'n1_{p}', f'mlp1_{p}'); val[('h1', p)] = h1[p]
    g = net.L[1]['g1']; zz = {}
    for p in range(NPOS):
        n = math.sqrt(EPS + (h1[p] @ h1[p]) / D); zz[p] = g * h1[p] / n; val[('zzv', p)] = zz[p]; val[('n2v', p)] = n
        val[(f'n2_{p}', 'n')] = n
        for i in range(D): val[(f'n2_{p}', 'z', i)] = h1[p][i] / n; val[('zz', p, i)] = h1[p][i] / n
        val[('sq', 'h1', p)] = h1[p] ** 2
    for i in range(D): val[('zzT', i)] = val[('zz', T, i)]
    r = h1[T].copy()
    for h in range(H):
        sig = np.array([zz[T] @ net.A2[h][s_] @ zz[s_] for s_ in range(NPOS)]); t = np.exp(sig - B['shift'][h])
        for s_ in range(NPOS): val[('t', h, s_)] = t[s_]
        v = np.stack([net.WV2[h] @ zz[s_] for s_ in range(NPOS)]); y = t @ v / t.sum()
        for i in range(DH): val[('y', h, i)] = y[i]
        val[('yp', h)] = y; r += net.WO2[h] @ y; val[('sig', h)] = sig
    val[('sq', 'r')] = r ** 2; val[('rv',)] = r
    f = mlpv(1, r, 'n_mlp2', 'mlp2'); val[('sq', 'f')] = f ** 2; val[('fv',)] = f
    n = math.sqrt(EPS + (f @ f) / D); wf = net.gf * f / n; val[('nf', 'n')] = n
    for i in range(D): val[('nf', 'z', i)] = f[i] / n
    return val


# ---------------------------------------------------------------- the relaxation
def relax(net, B, untied=False, target=0, solver='SCS', verbose=False, time_limit=1800, witness=None):
    import cvxpy as cp
    t0 = time.time(); cons = []; info = {}; extra = []
    F = len(FREE); NUr = 2 * F            # facial reduction: u_{s,2} = 1 - u_{s,0} - u_{s,1} (no Slater otherwise)
    def ucol(s, a): return 1 + 2 * FREE.index(s) + a
    def cu(s, a, nb):
        c = np.zeros(nb)
        if a < 2: c[ucol(s, a)] = 1
        else: c[0] = 1; c[ucol(s, 0)] = -1; c[ucol(s, 1)] = -1
        return c
    fm = lambda M, c: M[0, :] @ c                              # first moment of an affine full variable
    sm = lambda M, c1, c2: cp.sum(cp.multiply(np.outer(c1, c2), M))   # second moment

    blocks = []          # (name, cvxpy var, list of global names of rows 1..)
    def block(name, rows):
        M = cp.Variable((len(rows) + 1, len(rows) + 1), symmetric=True)
        cons.append(M >> 0); cons.append(M[0, 0] == 1); blocks.append((name, M, rows)); return M

    # ---- one-hot block (exact pairwise moments of u, reduced coordinates)
    urows = [('u', (s, a)) for s in FREE for a in range(2)]
    MU = block('u', urows); nU = 1 + NUr
    for s in FREE:
        c0, c1_, c2 = cu(s, 0, nU), cu(s, 1, nU), cu(s, 2, nU)
        cons.append(MU[ucol(s, 0), ucol(s, 0)] == MU[0, ucol(s, 0)]); cons.append(MU[ucol(s, 1), ucol(s, 1)] == MU[0, ucol(s, 1)])
        cons.append(MU[ucol(s, 0), ucol(s, 1)] == 0); cons.append(fm(MU, c2) >= 0)
    for s in FREE:
        for t_ in FREE:
            if t_ <= s: continue
            for a in range(3):
                for b in range(3): cons.append(sm(MU, cu(s, a, nU), cu(t_, b, nU)) >= 0)
    def tie_u(M): cons.append(M[:nU, :nU] == MU)

    # ---- layer 1, per position p >= 1: block [1, u_red, xi_red]; full variables = affine (coefficient vectors)
    x1 = {}; x1sq = {}
    for p in range(1, NPOS):
        if TOKS[p] is not None:      # xi_red = pi[h, a], a < 3; pi[h, 3] (BOS) = 1 - sum
            rows = urows + [('pi', p, h, a) for h in range(H) for a in range(3)]; M = block(f'l1_{p}', rows); tie_u(M); nb = len(rows) + 1
            def cpi(h, a):
                c = np.zeros(nb)
                if a < 3: c[nU + h * 3 + a] = 1
                else: c[0] = 1; c[nU + h * 3:nU + h * 3 + 3] = -1
                return c
            b = TOKS[p]; A = np.tile(net.E[b][:, None], (1, 1)) @ np.eye(1, nb)       # const column on the 1 row
            for h in range(H):
                d0, n0, free = l1_terms(net, p, h, b); pl, ph = B['pi'][p][b]
                for a in range(4):
                    c = cpi(h, a)
                    lhs = d0 * fm(M, c) + sum(K[cc] * sm(M, c, cu(s, cc, nb)) for s, K in free for cc in range(3))
                    rhs = n0[a] + sum(K[a] * fm(M, cu(s, a, nb)) for s, K in free if a < 3)
                    cons.append(lhs == rhs)
                    cons.extend([fm(M, c) >= pl[h, a], fm(M, c) <= ph[h, a]])
                    A = A + np.outer(net.c1[h, a], c)
        else:                         # xi_red = w[b, h, a], a < 3; w[b, h, 3] = u[p, b] - sum
            rows = urows + [('w', p, b, h, a) for b in range(3) for h in range(H) for a in range(3)]; M = block(f'l1_{p}', rows); tie_u(M); nb = len(rows) + 1
            def cw(b, h, a):
                c = np.zeros(nb); base = nU + b * H * 3 + h * 3
                if a < 3: c[base + a] = 1
                else: c = cu(p, b, nb); c[base:base + 3] -= 1
                return c
            A = sum(np.outer(net.E[b], cu(p, b, nb)) for b in range(3))
            for b in range(3):
                cub = cu(p, b, nb)
                for h in range(H):
                    d0, n0, free = l1_terms(net, p, h, b); pl, ph = B['pi'][p][b]
                    for a in range(4):
                        c = cw(b, h, a)
                        lhs = d0 * fm(M, c) + sum(K[cc] * sm(M, c, cu(s, cc, nb)) for s, K in free for cc in range(3))
                        rhs = n0[a] * fm(M, cub) + sum(K[a] * sm(M, cub, cu(s, a, nb)) for s, K in free if a < 3)
                        cons.append(lhs == rhs)
                        # w = u_b * pi: w in [pl u_b, ph u_b]; w * u_b' = 0 (b' != b), w * u_b = w; w_b * w_b' = 0
                        cons.extend([fm(M, c) >= pl[h, a] * fm(M, cub), fm(M, c) <= ph[h, a] * fm(M, cub)])
                        for b2 in range(3):
                            cons.append(sm(M, c, cu(p, b2, nb)) == (fm(M, c) if b2 == b else 0))
                        A = A + np.outer(net.c1[h, a], c)
            for b in range(3):
                for b2 in range(b + 1, 3):
                    cons.append(M[nU + b * H * 3:nU + (b + 1) * H * 3, nU + b2 * H * 3:nU + (b2 + 1) * H * 3] == 0)
        x1[p] = M[0, :] @ A.T                                    # A: (d, nb) on [1, rows]
        x1sq[p] = cp.trace((A.T @ A) @ M)
        lo, hi = B['x1'][p]; cons.extend([x1[p] >= lo, x1[p] <= hi])
    x1[0] = B['x1'][0][0]

    # ---- RMSNorm helper: block [1, n, z]; X[n, z] = g x; X[n, n] = eps + sq/64; sphere on z/g
    def rmsnorm(name, x, sq, g, nrange, zbox):
        M = block(name, [(name, 'n')] + [(name, 'z', i) for i in range(D)])
        # block rows are xhat = x / n (no gain: gains down to 3e-5 wreck the conditioning); z = g * xhat
        n = M[0, 1]; xh = M[0, 2:]
        cons.append(M[1, 2:] == x); cons.append(M[1, 1] == EPS + sq / D)
        nlo, nhi = nrange; nlo = max(nlo, math.sqrt(EPS))
        cons.extend([n >= nlo, n <= nhi, M[1, 1] <= (nlo + nhi) * n - nlo * nhi])
        zz = cp.sum(cp.diag(M[2:, 2:]))
        cons.extend([zz <= D, zz >= D * (1 - EPS / nlo ** 2)])
        xl = np.maximum(np.minimum(zbox[0] / g, zbox[1] / g), -math.sqrt(D)); xu = np.minimum(np.maximum(zbox[0] / g, zbox[1] / g), math.sqrt(D))
        cons.extend([xh >= xl, xh <= xu])
        return M, xh, cp.multiply(g, xh)

    # ---- SwiGLU (LP-like per gate)
    def mlp(name, l, z, mb):
        L = net.L[l]; G = L['Wg'] @ z; Uu = L['Wu'] @ z
        s = cp.Variable(256); m = cp.Variable(256); extra.append((s, ('s', name))); extra.append((m, ('m', name)))
        Gl, Gh = mb['G']; Ul, Uh = mb['U']; sl, sh = mb['s']
        cons.extend([G >= Gl, G <= Gh, Uu >= Ul, Uu <= Uh, s >= sl, s <= sh])
        AL, BL, AU, BU = [], [], [], []
        for i in range(256):
            Ls, Us = lin_enclosure(Net.silu, dsilu, Gl[i], Gh[i], lip=1.1)
            AL.append([a for a, _ in Ls]); BL.append([b for _, b in Ls]); AU.append([a for a, _ in Us]); BU.append([b for _, b in Us])
        AL, BL, AU, BU = map(np.array, (AL, BL, AU, BU))
        for k in range(AL.shape[1]):
            cons.append(s >= cp.multiply(AL[:, k], G) + BL[:, k]); cons.append(s <= cp.multiply(AU[:, k], G) + BU[:, k])
        # McCormick m = s * U
        cons.extend([m >= cp.multiply(sl, Uu) + cp.multiply(Ul, s) - sl * Ul, m >= cp.multiply(sh, Uu) + cp.multiply(Uh, s) - sh * Uh,
                 m <= cp.multiply(sh, Uu) + cp.multiply(Ul, s) - sh * Ul, m <= cp.multiply(sl, Uu) + cp.multiply(Uh, s) - sl * Uh])
        return L['Wd'] @ m

    def diag_sq(x, lo, hi, key):
        """|x|^2 relaxation: Q_i >= x_i^2, Q_i <= (lo+hi) x_i - lo hi"""
        Q = cp.Variable(D); extra.append((Q, ('sq',) + key)); cons.extend([Q >= cp.square(x), Q <= cp.multiply(lo + hi, x) - lo * hi]); return cp.sum(Q)

    h1 = {0: B['h1'][0][0]}
    for p in range(1, NPOS):
        _, _, z = rmsnorm(f'n1_{p}', x1[p], x1sq[p], net.L[0]['g2'], B['mlp1'][p]['n'], B['mlp1'][p]['z'])
        h1[p] = x1[p] + mlp(f'mlp1_{p}', 0, z, B['mlp1'][p])
        cons.extend([h1[p] >= B['h1'][p][0], h1[p] <= B['h1'][p][1]])
    info['t_layer1'] = time.time() - t0

    # ---- layer 2 norm1 at every position: zz_s; position 0 constant
    g21 = net.L[1]['g1']; zz = {0: Net.rms(h1[0], g21)}; Mzz = {}; xhat = {}
    A2g = [[g21[:, None] * net.A2[h][s] * g21[None, :] for s in range(NPOS)] for h in range(H)]; WV2g = [net.WV2[h] * g21[None, :] for h in range(H)]
    for p in range(1, NPOS):
        sq = diag_sq(h1[p], *B['h1'][p], ('h1', p))
        Mzz[p], xh_, zz[p] = rmsnorm(f'n2_{p}', h1[p], sq, g21, B['n2'][p], B['zz'][p]); xhat[p] = xh_
    # ---- scores: block [1, zz_T, zz_s, t_0s, t_1s] for s = 1..T-1; [1, zz_T, t_0T, t_1T] for s = T (inside its own block)
    t = {}; Xtz = {}; shift = B['shift']
    def exp_cons(tv, sig, lo, hi, h):
        lo_, hi_ = lo - shift[h], hi - shift[h]
        for a in np.linspace(lo_, hi_, 6):
            cons.append(tv >= math.exp(a) * (1 + sig - shift[h] - a))
        if hi_ > lo_:
            cons.append(tv <= math.exp(lo_) + (math.exp(hi_) - math.exp(lo_)) * (sig - shift[h] - lo_) / (hi_ - lo_))
        cons.extend([tv >= math.exp(lo_), tv <= math.exp(hi_)])
    for s in range(NPOS):
        for h in range(H):
            sl_, sh_ = B['sigma'][h, s]
            if s == 0:
                sig = zz[T] @ (net.A2[h][0] @ zz[0]); tv = cp.Variable(); exp_cons(tv, sig, sl_, sh_, h); t[h, 0] = tv; extra.append((tv, ('t', h, 0)))
    for s in range(1, NPOS):
        if s < T:
            M = block(f'sc_{s}', [('zzT', i) for i in range(D)] + [('zz', s, i) for i in range(D)] + [('t', h, s) for h in range(H)])
            cons.append(M[1:1 + D, 1:1 + D] == Mzz[T][2:, 2:]); cons.append(M[0, 1:1 + D] == xhat[T])
            cons.append(M[1 + D:1 + 2 * D, 1 + D:1 + 2 * D] == Mzz[s][2:, 2:]); cons.append(M[0, 1 + D:1 + 2 * D] == xhat[s])
            Xab = M[1:1 + D, 1 + D:1 + 2 * D]
            for h in range(H):
                sig = cp.sum(cp.multiply(A2g[h][s], Xab)); tv = M[0, 1 + 2 * D + h]
                exp_cons(tv, sig, *B['sigma'][h, s], h); t[h, s] = tv
                Xtz[h, s] = M[1 + 2 * D + h, 1 + D:1 + 2 * D]
        else:
            M = block(f'sc_{s}', [('zzT', i) for i in range(D)] + [('t', h, s) for h in range(H)])
            cons.append(M[1:1 + D, 1:1 + D] == Mzz[T][2:, 2:]); cons.append(M[0, 1:1 + D] == xhat[T])
            for h in range(H):
                sig = cp.sum(cp.multiply(A2g[h][T], M[1:1 + D, 1:1 + D])); tv = M[0, 1 + D + h]
                exp_cons(tv, sig, *B['sigma'][h, T], h); t[h, s] = tv
                Xtz[h, s] = M[1 + D + h, 1:1 + D]
    # ---- read: block [1, t_h(0..T), y_h]; sum_s X[t_s, y_i] = sum_s (WV X[t_s, zz_s])_i
    def read(tag, h, ybox, link=True):
        M = block(f'{tag}_{h}', [('t', h, s) for s in range(NPOS)] + [(tag, h, i) for i in range(DH)])
        tt = M[0, 1:1 + NPOS]; y = M[0, 1 + NPOS:]; Xty = M[1:1 + NPOS, 1 + NPOS:]
        for s in range(NPOS): cons.append(tt[s] == t[h, s])
        cons.extend([y >= ybox[0], y <= ybox[1]])
        if link:
            rhs = net.WV2[h] @ zz[0] * t[h, 0]
            for s in range(1, NPOS): rhs = rhs + WV2g[h] @ Xtz[h, s]
            cons.append(cp.sum(Xty, axis=0) == rhs)
        return y
    ys = [read('y', h, B['y'][h]) for h in range(H)]
    r = h1[T] + sum(net.WO2[h] @ ys[h] for h in range(H))
    if untied:
        yp = [cp.Variable(DH) for h in range(H)]
        for h in range(H): extra.append((yp[h], ('yp', h)))
        for h in range(H): cons.extend([yp[h] >= B['y'][h][0], yp[h] <= B['y'][h][1]])
        rin = h1[T] + sum(net.WO2[h] @ yp[h] for h in range(H))
    else:
        rin = r
    cons.extend([r >= B['r'][0], r <= B['r'][1], rin >= B['r'][0], rin <= B['r'][1]])
    _, _, z2 = rmsnorm('n_mlp2', rin, diag_sq(rin, *B['r'], ('r',)), net.L[1]['g2'], B['mlp2']['n'], B['mlp2']['z'])
    f = r + mlp('mlp2', 1, z2, B['mlp2'])
    cons.extend([f >= B['f'][0], f <= B['f'][1]])
    _, _, wf = rmsnorm('nf', f, diag_sq(f, *B['f'], ('f',)), net.gf, B['nf'], B['wf'])
    obj = (net.E[target] - net.E[J]) @ wf
    prob = cp.Problem(cp.Minimize(obj), cons)
    if witness is not None:                      # soundness check: the rank-1 lift of a real string must be feasible
        val = witness_values(net, B, witness)
        for nm, M, rows in blocks:
            v = np.concatenate([[1.0], [val[r] for r in rows]]); M.value = np.outer(v, v)
        for var, key in extra: var.value = val[key]
        viol = []
        for i, c in enumerate(cons):
            vv = c.violation(); viol.append(float(np.max(np.abs(vv))) if vv is not None else 0.0)
        order = np.argsort(viol)[::-1][:5]
        info['witness_max_violation'] = viol[order[0]]
        info['witness_worst'] = [(viol[i], str(cons[i])[:160]) for i in order]
        info['witness_objective'] = float(obj.value)
        return info
    info['n_cons'] = len(cons); info['blocks'] = {nm: len(rw) + 1 for nm, _, rw in blocks}
    info['max_block'] = max(info['blocks'].values()); info['t_compile_py'] = time.time() - t0
    t1 = time.time()
    kw = dict(verbose=verbose)
    if solver == 'SCS': kw.update(max_iters=int(os.environ.get('SCS_ITERS', 200000)), eps_abs=1e-6, eps_rel=1e-6, time_limit_secs=time_limit, **json.loads(os.environ.get('SCS_KW', '{}')))
    if solver == 'CLARABEL': kw.update(time_limit=time_limit)
    try:
        val = prob.solve(solver=solver, **kw)
    except Exception as e:
        info['error'] = repr(e)[:300]; val = None
    info['t_solve_total'] = time.time() - t1
    info['status'] = prob.status; info['value'] = None if val is None else float(val)
    try:
        st = prob.solver_stats; info['solver_time'] = st.solve_time; info['setup_time'] = st.setup_time; info['iters'] = st.num_iters
    except Exception:
        pass
    # residual: max violation of constraints at the returned point
    try:
        viol = [float(np.max(np.abs(c.violation()))) if c.violation() is not None else 0.0 for c in cons]
        order = np.argsort(viol)[::-1][:8]
        info['max_residual'] = viol[order[0]]; info['worst'] = [(viol[i], str(cons[i])[:140]) for i in order]
    except Exception as e:
        info['max_residual'] = repr(e)[:100]
    return info


# ---------------------------------------------------------------- main
def enum(net):
    out = []
    for c in itertools.product(range(3), repeat=len(FREE)):
        toks = [BOS] + list(c) + SUFFIX; out.append((''.join(map(str, c)), net.forward(toks).tolist()))
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='box'); ap.add_argument('--solver', default='SCS')
    ap.add_argument('--targets', default='0,2,3'); ap.add_argument('--time', type=float, default=1800)
    ap.add_argument('--verbose', action='store_true'); ap.add_argument('--oracle', action='store_true')
    a = ap.parse_args()
    net = Net(load())
    resf = os.path.join(HERE, 'miter_k4.json')
    res = json.load(open(resf)) if os.path.exists(resf) else {}
    if a.mode == 'check':          # reference forward vs centigpt on random strings OUTSIDE the window (suffix != 20000)
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        from nerode.training import make_model
        model = make_model(3, 24, 64, 2, 0, 2).cpu().double(); sd = torch.load(CKPT, map_location='cpu'); model.load_state_dict(sd.get('model', sd)); model.eval()
        rng = np.random.default_rng(0); err = 0.0
        for _ in range(20):
            toks = [BOS] + rng.integers(0, 3, T).tolist()
            if toks[-5:] == SUFFIX: continue
            with torch.no_grad(): pm = torch.softmax(model(torch.tensor([toks]))[0, -1], -1).numpy()
            err = max(err, np.abs(pm - net.forward(toks)).max())
        print('max |p_ref - p_centigpt| =', err); res['check_forward_maxerr'] = err
    elif a.mode == 'box':
        t0 = time.time(); B = boxes(net)
        print('box: delta_lo', B['delta_lo'], 'p1_hi', B['p1_hi'], f'{time.time()-t0:.1f}s')
        print('sigma ranges', B['sigma'].tolist())
        res['box'] = dict(delta_lo=B['delta_lo'], p1_hi=B['p1_hi'], time=time.time() - t0,
                          y_width=[float((B['y'][h][1] - B['y'][h][0]).max()) for h in range(H)],
                          r_width=float((B['r'][1] - B['r'][0]).max()), f_width=float((B['f'][1] - B['f'][0]).max()),
                          h1_width={p: float((B['h1'][p][1] - B['h1'][p][0]).max()) for p in range(NPOS)})
    elif a.mode in ('tied', 'untied'):
        B = boxes(net); key = f'{a.mode}_{a.solver}'
        if a.oracle:
            B = oracle_boxes(net, B); key = 'oracle_' + key
            res['oracle_box'] = dict(delta_lo=B['delta_lo'], p1_hi=B['p1_hi'], f_width=float((B['f'][1] - B['f'][0]).max()),
                                     f_true_width=float((B['f_true'][1] - B['f_true'][0]).max()))
            print('oracle box', res['oracle_box'], flush=True)
        res.setdefault(key, {})
        for c in map(int, a.targets.split(',')):
            info = relax(net, B, untied=(a.mode == 'untied'), target=c, solver=a.solver, verbose=a.verbose, time_limit=a.time)
            print(a.mode, c, {k: v for k, v in info.items() if k != 'blocks'}, flush=True)
            res[key][str(c)] = info
        d = {int(c): res[key][str(c)]['value'] for c in res[key]}
        if all(v is not None for v in d.values()) and len(d) == 3:
            dl = {c: max(d[c], B['delta_lo'][c]) for c in d}
            res[key]['p1_hi'] = 1 / (1 + sum(math.exp(v) for v in dl.values()))
            print(key, 'p1_hi', res[key]['p1_hi'])
    elif a.mode == 'witness':      # debug: soundness of the graph on one string (no fitting)
        B = boxes(net)
        for wt in ([0, 0, 0, 0], [1, 2, 0, 1]):
            for ut in (False, True):
                info = relax(net, B, untied=ut, target=0, witness=wt)
                print(wt, ut, info['witness_max_violation'], info['witness_worst'][:3], flush=True)
    elif a.mode == 'enum':
        E = enum(net); p1 = np.array([p[J] for _, p in E])
        i = int(p1.argmax()); res['enum'] = dict(max_p1=float(p1.max()), argmax=E[i][0], min_p1=float(p1.min()), max_excess=float(p1.max() - Q_SPEC[J]),
                                                 max_tv=float(max(np.abs(np.array(p[:3]) - Q_SPEC).max() for _, p in E)))
        print(res['enum'])
    cur = json.load(open(resf)) if os.path.exists(resf) else {}   # merge: several modes may run in parallel
    for k_ in res:
        if isinstance(res[k_], dict) and isinstance(cur.get(k_), dict): cur[k_].update(res[k_])
        else: cur[k_] = res[k_]
    json.dump(cur, open(resf, 'w'), indent=1, default=str)
