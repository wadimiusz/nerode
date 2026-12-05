"""The 2-layer model on a cell, carried in additive forms (af.py). Weights only.

Cell: toks = [3, t_1, ..., t_T] with None for a free position. Variables of the forms:
  - a GROUP variable for the first G free positions (value = their joint tokens, 3^G values): early positions have
    few keys, so a free token there changes everything around it strongly and non-additively (journal 3.12);
    within the group everything is exact. Its size does not grow with T.
  - one variable per other free position (3 values; tables are padded to 3^G entries by repetition).
Layer 1 at position p: branch on the group positions <= p and on the KMAX free positions with the highest layer-1
scores (and on p's own token if free); inside a branch the score of key j depends on (p, t, j, token at j) only, so
Z = sum_j w_j and N = sum_j w_j U[token_j] are exact additive forms and the attention output is N/Z (af.ratio);
then the layer-1 MLP block by the mean-value form; branches are combined (af-style least squares fit + remainder).
Layer 2 at the last position: per key position, per branch of its layer-1 state: norm, key, score, weight, value,
weight x value; combined per position; summed; N/Z; W_O; MLP block; final norm; logits."""
import os, sys, math, itertools, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af as afmod
from af import AF, combine_vars, combine_terms, ratio_range_bisect, mv, exp_af, ratio, ratio_range, dot2 as dot, smul2 as smul, norm_jac2, block_jac2
from boxes import knap_vec
from audit2 import Audit
from tail_mv import block_point
torch.set_default_dtype(torch.float64)
KMAX = int(os.environ.get('KMAX', 3))
GROUP = int(os.environ.get('GROUP', 3))
TAILB = int(os.environ.get('TAILB', 81))
TERMS = int(os.environ.get('TERMS', 1))


class AFNet:
    def __init__(self, sd, kmax=KMAX, group=GROUP):
        self.A = Audit(sd)                                   # exact share ranges (Dinkelbach) and score tables
        self.L, self.B = self.A.L, self.A.B
        self.sd = self.B.sd; self.eps = self.B.eps
        self.H, self.dh, self.d = 2, 32, 64
        self.Wemb = self.sd['tok_emb.weight']
        self.kmax, self.group = kmax, group

    # ---- point maps and their interval Jacobians ----
    def blk(self, l):
        p = f'blocks.{l}.'; s = self.sd
        args = (s[p + 'norm2.weight'], s[p + 'mlp.w_gate.weight'], s[p + 'mlp.w_up.weight'], s[p + 'mlp.w_down.weight'], self.eps)
        return (lambda x: block_point(x, *args)), (lambda lo, hi, x0: block_jac2(lo, hi, x0, *args))

    def nrm(self, key):
        g = self.sd[key]; eps = self.eps
        return (lambda x: g * x / torch.sqrt((x * x).mean() + eps)), (lambda lo, hi, x0: norm_jac2(lo, hi, g, eps, x0))

    def rope_M(self, pos):
        ang = pos * self.B.inv
        cos = torch.repeat_interleave(torch.cos(ang), 2); sin = torch.repeat_interleave(torch.sin(ang), 2)
        return torch.diag(cos) + self.B.Rm * sin[None, :]          # roped = x @ M

    # ---- cell and variables ----
    def set_cell(self, toks):
        self.toks = list(toks); self.T = len(toks) - 1
        free = [p for p, t in enumerate(toks) if t is None]
        self.G = free[:self.group]; singles = free[self.group:]
        self.V = max(3 ** len(self.G), 3)
        self.var = {}                                      # position -> variable index
        nv = 0
        if self.G:
            for p in self.G: self.var[p] = 0
            nv = 1
        for p in singles: self.var[p] = nv; nv += 1
        self.nvar = nv
        self.sizes = [3 ** len(self.G) if (v == 0 and self.G) else 3 for v in range(nv)]
        afmod.SIZES = self.sizes
        self._l1 = {}

    def var_index(self, Ztoks):
        """(n, k) tokens at the free positions (in order) -> (n, nvar) value indices. For tests."""
        free = [p for p, t in enumerate(self.toks) if t is None]
        out = torch.zeros(Ztoks.shape[0], self.nvar, dtype=torch.long)
        for col, p in enumerate(free):
            v = self.var[p]
            if p in self.G: out[:, v] += Ztoks[:, col] * 3 ** self.G.index(p)
            else: out[:, v] = Ztoks[:, col]
        return out

    def zero(self, m):
        return AF.const(torch.zeros(m), self.nvar, self.V)

    # ---- layer 1 ----
    def layer1_tok(self, p, t, toks):
        """Layer-1 state at p with own token t, given toks (enumerated positions filled in). Remaining free
        positions (single variables) are variables of the AF."""
        S = self.A.scores(p, t)                                     # (H, p+1, 4)
        m = torch.zeros(p + 1, 4, dtype=torch.bool)
        for j in range(p + 1):
            if j == p: m[j, t] = True
            elif toks[j] is None: m[j, :3] = True
            else: m[j, toks[j]] = True
        alo, ahi, _ = self.A.share_box(S, m)
        x = AF.const(self.Wemb[t], self.nvar, self.V)
        pad = torch.arange(self.V) % 3
        for h in range(self.H):
            Mx = max(float(S[h, j, c]) for j in range(p + 1) for c in m[j].nonzero().flatten().tolist())
            w = torch.exp(S[h] - Mx)                                # (p+1, 4)
            U = self.L.U[h]                                         # (4, d)
            Zc = torch.zeros(1); Nc = torch.zeros(self.d)
            ZE = torch.zeros(self.nvar, self.V, 1); NE = torch.zeros(self.nvar, self.V, self.d)
            for j in range(p + 1):
                c = t if j == p else toks[j]
                if c is not None:
                    Zc += w[j, c]; Nc += w[j, c] * U[c]
                else:
                    v = self.var[j]
                    ZE[v] = w[j, pad][:, None]; NE[v] = w[j, pad][:, None] * U[pad]
            olo, ohi = knap_vec(alo[h], ahi[h], U, U)
            x = x + ratio(AF(Nc, NE), AF(Zc, ZE), olo, ohi)
        f, jb = self.blk(0)
        return mv(x, f, jb)

    def enum_set(self, p):
        """Positions to branch on for layer-1 position p: ALL group positions (so that every branch has one full
        value of the group variable; positions after p do not change layer 1 at p, the fit sees equal constants),
        p itself if free, then the free single positions with the highest layer-1 scores at p (up to KMAX singles)."""
        Gp = list(self.G)
        singles = [j for j in range(1, p + 1) if self.toks[j] is None and j not in self.G]
        K = [p] if p in singles else []
        rest = [j for j in singles if j != p]
        if rest and len(K) < self.kmax:
            ts = [self.toks[p]] if self.toks[p] is not None else [0, 1, 2]
            infl = {j: max(float(self.A.scores(p, t)[:, j, :3].max()) for t in ts) for j in rest}
            K += sorted(rest, key=lambda j: -infl[j])[:self.kmax - len(K)]
        return Gp, K

    def layer1(self, p):
        """Returns (Gp, K, branches) with branches = [(tokens at Gp + K, AF)], and the combined AF."""
        if p in self._l1: return self._l1[p]
        Gp, K = self.enum_set(p)
        E = Gp + K
        branches = []
        for a in itertools.product(range(3), repeat=len(E)):
            toks = list(self.toks)
            for j, t in zip(E, a): toks[j] = t
            branches.append((a, self.layer1_tok(p, toks[p], toks)))
        r = (Gp, K, branches, self.combine(branches, Gp, K))
        self._l1[p] = r
        return r

    def combine(self, branches, Gp, K):
        """One AF from branches over the enumerated positions: all group positions (Gp == G, so each branch has
        one full value of the group variable) and K (single variables). First every branch AF is RESTRICTED to its
        own values of the enumerated variables (a branch AF may still depend on them, e.g. through the query of
        the last position: their table entries at the branch's values are folded into its constant; bug fixed
        4.12.2026). Then a least-squares additive fit of the constants over (group value, each single in K);
        misfit and differences of the other tables -> remainder, branch by branch (sound: every string is in
        exactly one branch)."""
        if not Gp and not K: return branches[0][1]
        assert list(Gp) == list(self.G)
        A = torch.tensor([a for a, _ in branches]); n = len(branches); g = len(Gp)
        gval = (A[:, :g] * (3 ** torch.arange(g))[None]).sum(1) if g else torch.zeros(n, dtype=torch.long)
        evars = ([0] if g else []) + [self.var[pos] for pos in K]
        restr = []
        for b, (a, af) in enumerate(branches):
            vals = ([int(gval[b])] if g else []) + [int(t) for t in a[g:]]
            c = af.c.clone(); E = af.E.clone()
            for v, val in zip(evars, vals): c = c + E[v, val]; E[v] = 0
            restr.append(AF(c, E, af.rl, af.rh))
        cols = [torch.ones(n)]
        if g: cols += [(gval == v).double() for v in range(3 ** g)]
        for q in range(len(K)): cols += [(A[:, g + q] == t).double() for t in range(3)]
        D = torch.stack(cols, 1)
        C = torch.stack([af.c for af in restr])
        coef = torch.linalg.lstsq(D, C).solution
        fit = D @ coef
        E = torch.stack([af.E for af in restr]).mean(0)
        if g: E[0] = coef[1:1 + 3 ** g]
        base = 1 + (3 ** g if g else 0)
        pad = torch.arange(self.V) % 3
        for q, pos in enumerate(K):
            E[self.var[pos]] = coef[base + 3 * q + pad]
        rl = torch.full_like(C[0], float('inf')); rh = torch.full_like(C[0], -float('inf'))
        for b, af in enumerate(restr):
            Dd = af.E - E
            for v in evars: Dd[v] = 0
            rl = torch.minimum(rl, C[b] - fit[b] + Dd.min(1).values.sum(0) + af.rl)
            rh = torch.maximum(rh, C[b] - fit[b] + Dd.max(1).values.sum(0) + af.rh)
        return AF(coef[0].clone(), E, rl, rh)

    def bvals(self, j, a):
        """(variable, value) pairs fixed in branch a of layer-1 position j."""
        Gp, K = self._l1[j][0], self._l1[j][1]; g = len(Gp)
        out = [(0, int(sum(t * 3 ** i for i, t in enumerate(a[:g]))))] if g else []
        return out + [(self.var[pos], int(t)) for pos, t in zip(K, a[g:])]

    @staticmethod
    def restrict(af, vals):
        return af.restrict(vals)

    # ---- layer 2 at the last position ----
    def output(self):
        T, H, dh = self.T, self.H, self.dh
        sd = self.sd
        nf, nj = self.nrm('blocks.1.norm1.weight')
        WQ, WK, WV, WO = (sd[f'blocks.1.attn.W_{n}.weight'] for n in 'QKVO')
        L1 = [self.layer1(j) for j in range(T + 1)]
        nb = [[(a, mv(af, nf, nj)) for a, af in l1[2]] for l1 in L1]
        nT = self.combine(nb[T], L1[T][0], L1[T][1])
        xT = L1[T][3]
        self.dbg = {}
        for h in range(H):
            sl = slice(h * dh, (h + 1) * dh)
            q = nT.lin(self.rope_M(T).T @ WQ[sl])
            A_ov = WO[:, sl] @ WV[sl]
            # the query restricted to the branch's values first: inside a branch everything that the branch fixes
            # is a constant, so the score, exp and products only see the remaining variation
            sc = [[(a, dot(self.restrict(q, self.bvals(j, a)), n.lin(self.rope_M(j).T @ WK[sl])).scale(1 / math.sqrt(dh))) for a, n in nb[j]] for j in range(T + 1)]
            M = max(float(s_.center()[0]) for row in sc for _, s_ in row)
            Z = None; N = None; ub = []
            for j in range(T + 1):
                wb = [(a, exp_af(s_, M)) for a, s_ in sc[j]]
                uj = [(a, n.lin(A_ov)) for a, n in nb[j]]
                wub = [(a, smul(w, u)) for (a, w), (_, u) in zip(wb, uj)]
                if TERMS and (L1[j][0] or L1[j][1]):
                    ev = [v for v, _ in self.bvals(j, wb[0][0])]
                    Wj = combine_terms([([val for _, val in self.bvals(j, a)], w) for a, w in wb], ev, self.sizes)
                    Nj = combine_terms([([val for _, val in self.bvals(j, a)], w) for a, w in wub], ev, self.sizes)
                else:
                    Wj = self.combine(wb, L1[j][0], L1[j][1]); Nj = self.combine(wub, L1[j][0], L1[j][1])
                Z = Wj if Z is None else Z + Wj; N = Nj if N is None else N + Nj
                self.dbg.setdefault(f'remW{h}', []).append(round(float(Wj.rh - Wj.rl), 4))
                self.dbg.setdefault(f'remN{h}', []).append(round(float((Nj.rh - Nj.rl).sum()), 3))
                self.dbg.setdefault(f'remNbr{h}', []).append(round(max(float((w.rh - w.rl).sum()) for _, w in wub), 3))
                ub += [u.bounds() for _, u in uj]
            olo = torch.stack([b[0] for b in ub]).min(0).values; ohi = torch.stack([b[1] for b in ub]).max(0).values
            self.dbg[f'N{h}'] = N; self.dbg[f'Z{h}'] = Z; self.dbg[f'o{h}'] = (olo, ohi)
            self.dbg[f's{h}'] = [(min(float(s_.bounds()[0]) for _, s_ in row), max(float(s_.bounds()[1]) for _, s_ in row)) for row in sc]
        return self.finish(xT)

    def influence(self, forms):
        """How much each variable moves these forms: range of its additive table + range of the local tables
        that contain it (summed over coordinates and forms)."""
        infl = torch.zeros(self.nvar)
        for f in forms:
            infl += (f.E.max(1).values - f.E.min(1).values).sum(1)
            for vs, tab in f.terms:
                for i, v in enumerate(vs):
                    r = tab.amax(dim=i) - tab.amin(dim=i)
                    infl[v] += r.reshape(-1, r.shape[-1]).max(0).values.sum()
        return infl

    def finish(self, xT):
        """Attention ratio N/Z, the sum with the state, layer-2 MLP block, final norm, logits -- inside branches
        over the variables that move N, Z and the state the most (product of numbers of values <= TAILB): the
        ratio's linearisation and the mean-value forms then only see what the branch leaves free. Combined into an
        exact local table over the branched variables (sound: every string is in exactly one branch)."""
        f, jb = self.blk(1); ff, fj = self.nrm('norm_f.weight'); Wu = self.sd['lm_head.weight']
        forms = [xT] + [self.dbg[f'{n}{h}'] for h in range(self.H) for n in 'NZ']
        infl = self.influence(forms)
        S = []; size = 1
        for v in infl.argsort(descending=True).tolist():
            if infl[v] <= 1e-12 or size * self.sizes[v] > TAILB: continue
            S.append(v); size *= self.sizes[v]

        def run(vals):
            x = xT.restrict(vals)
            for h in range(self.H):
                N = self.dbg[f'N{h}'].restrict(vals); Z = self.dbg[f'Z{h}'].restrict(vals)
                olo, ohi = self.dbg[f'o{h}']
                rlo, rhi = ratio_range_bisect(N, Z) if TERMS else ratio_range(N, Z)
                x = x + ratio(N, Z, torch.maximum(olo, rlo), torch.minimum(ohi, rhi))
            return x, mv(mv(x, f, jb), ff, fj).lin(Wu)

        if not S:
            x, out = run([]); self.dbg['in2af'] = x; return out
        branches = []; ins = []
        for a in itertools.product(*[range(self.sizes[v]) for v in S]):
            x, out = run(list(zip(S, a)))
            branches.append((list(a), out)); ins.append((list(a), x))
        self.dbg['in2af'] = combine_terms(ins, S, self.sizes)
        return combine_terms(branches, S, self.sizes)

    def probs(self, logits):
        lo = torch.empty(3); hi = torch.empty(3)
        for c in range(3):
            dl, dh_ = [], []
            for j in range(4):
                if j == c: continue
                w = torch.zeros(1, 4); w[0, c] = 1; w[0, j] = -1
                b = logits.lin(w).bounds(); dl.append(b[0][0]); dh_.append(b[1][0])
            dl, dh_ = torch.stack(dl), torch.stack(dh_)
            lo[c] = 1 / (1 + torch.exp(-dl).sum()); hi[c] = 1 / (1 + torch.exp(-dh_).sum())
        return lo, hi
