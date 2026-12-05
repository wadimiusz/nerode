"""One clean implementation of the design doc 'Nerode — дизайн метода' (1.12.2026).

Question: over a SET of strings (allowed tokens per position), is P(c_out) at the last position
>= target (mode 'lo') or <= target (mode 'hi')? Weights only. Answers: proved / counterexample / not proved.

Pieces (section numbers = the design doc):
  2.2  exact share ranges at a layer-1 position: vectorised Dinkelbach over the cell's product set;
  2.5  share box -> state box: fractional knapsack per head, then the layer-1 MLP by intervals;
  3.2  a layer-2 key can be ignored only through its share bound; nothing is dropped: every position
       enters the layer-2 knapsack with its share interval and a value box;
  3.3  'ball' bound: after RMSNorm the normalised vector has norm < sqrt(d), so for a query box the
       score of position j lies in [-rho_j, rho_j] and its value in a fixed box, whatever the string;
  3.4  where the ball and the root-level box are not enough, the position gets a box from the cell;
  2.3  splits by tokens (head's favourite token at one free position vs the rest);
  2.4  splits of a share interval in half;
  4    a heap of cells, worst bound first.
"""
import os, sys, math, time, heapq, itertools, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha import Layer1
from boxes import Boxes, knap_vec, dot_box
from sibp import imat, rms_box
from tail_mv import TailMV, block_jac, block_point, imm
torch.set_default_dtype(torch.float64)

SLACK = 1e-9          # outward slack on Dinkelbach share ranges (exp underflow, float rounding)

class Cell:
    __slots__ = ('mask', 'cons', 'R', 'loc')
    def __init__(self, mask, cons=None, R=None, loc=None):
        self.R = set(R or ()); self.loc = dict(loc or {})
        self.mask = mask                     # (T, 4) bool, allowed tokens
        self.cons = cons or {}               # p -> (alo, ahi) (H, 4): extra share constraints, own token fixed

class Audit:
    def __init__(self, sd, delta=1e-9, hard=0.2, c_out=2):
        self.L = Layer1(sd); self.B = Boxes(sd, tol=0.0); self.tail = TailMV(self.B.sd, c_out)
        self.H, self.dh, self.d = 2, 32, 64
        self.delta, self.hard, self.c_out = delta, hard, c_out
        self._S = {}; self._local = {}; self._rho = {}; self.R_hint = set(); self.margin = 25.0; self.local_budget = 1000; self.local_budget_small = 64
        self.stats = dict(evals=0, dink=0, read=[])
        sdd = self.B.sd
        # ball bound pieces for layer 2 (3.3)
        g1 = sdd['blocks.1.norm1.weight']
        WK = sdd['blocks.1.attn.W_K.weight']; WV = sdd['blocks.1.attn.W_V.weight']; WO = sdd['blocks.1.attn.W_O.weight']
        self.WKg = [WK[h * 32:(h + 1) * 32] * g1[None] for h in range(2)]          # (dh, d)
        self.vrad = []                                                              # (d,) radius of value per head
        for h in range(2):
            A = WO[:, h * 32:(h + 1) * 32] @ (WV[h * 32:(h + 1) * 32] * g1[None])  # (d, d)
            self.vrad.append(math.sqrt(self.d) * A.norm(dim=1))

    # ---------- layer 1 ----------
    def scores(self, p, t):
        if (p, t) not in self._S: self._S[p, t] = self.L.scores(p, t)
        return self._S[p, t]

    def share_box(self, S, mask):
        """Exact (up to SLACK) range of alpha_h(c) over the product set 'mask' (n, 4). Returns lo, hi (H, 4)
        and the extreme strings (H, 4, 2, n) (index 0 = argmin, 1 = argmax)."""
        self.stats['dink'] += 1
        H, n, _ = S.shape
        s = S.masked_fill(~mask[None], -float('inf'))
        W = torch.exp(s - s.amax((1, 2), keepdim=True))                             # (H, n, 4)
        P = H * 4 * 2
        hh = torch.arange(H).repeat_interleave(8); cc = torch.arange(4).repeat_interleave(2).repeat(H)
        sg = torch.tensor([-1.0, 1.0]).repeat(H * 4)
        A = torch.zeros(P, 4); A[torch.arange(P), cc] = sg                            # payoff per token
        Wp = W[hh]                                                                    # (P, n, 4)
        mu = torch.zeros(P); prev = None
        for it in range(100):
            val = (A[:, None, :] - mu[:, None, None]) * Wp
            val = val.masked_fill(~mask[None], -float('inf'))
            ch = val.argmax(2)                                                        # (P, n)
            w = Wp.gather(2, ch[..., None])[..., 0]
            mu_new = (A.gather(1, ch) * w).sum(1) / w.sum(1)
            # Dinkelbach's mu never decreases; stop when the argmax strings repeat or mu stops growing
            # (ties between equally good tokens can make the argmax alternate forever)
            if prev is not None and (torch.equal(ch, prev) or (mu_new - mu <= 1e-13).all()):
                mu = torch.maximum(mu, mu_new); break
            mu = mu_new; prev = ch
        else:
            raise RuntimeError('Dinkelbach did not converge')
        mu = mu.reshape(H, 4, 2)
        lo = (-mu[..., 0] - SLACK).clamp(0, 1); hi = (mu[..., 1] + SLACK).clamp(0, 1)
        lo = torch.where(mask[:, :].any(0)[None].expand(H, 4), lo, torch.zeros_like(lo))
        hi = torch.where(mask.any(0)[None].expand(H, 4), hi, torch.zeros_like(hi))
        return lo, hi, ch.reshape(H, 4, 2, n)

    def state_box(self, t, alo, ahi):
        if (alo.sum(1) > 1 + 1e-12).any() or (ahi.sum(1) < 1 - 1e-12).any() or (alo > ahi).any():
            return None                                                               # empty: no strings
        lo = self.L.E[t].clone(); hi = lo.clone()
        for h in range(self.H):
            l_, h_ = knap_vec(alo[h], ahi[h], self.L.U[h], self.L.U[h]); lo += l_; hi += h_
        ylo, yhi = self.B.mlp(0, lo, hi)
        # mean-value form in share space: state(a) = block(E[t] + sum a U); the shares of the box are the
        # inputs, so the error is |d state / d a| * share half-widths (+ the Jacobian's own width)
        p = 'blocks.0.'; sd = self.B.sd
        args = (sd[p + 'norm2.weight'], sd[p + 'mlp.w_gate.weight'], sd[p + 'mlp.w_up.weight'], sd[p + 'mlp.w_down.weight'], self.B.eps)
        _, _, Jl, Jh = block_jac(lo, hi, *args)                                       # (d, d) over the pre-MLP box
        Ua = self.L.U.permute(2, 0, 1).reshape(self.d, -1)                            # d pre / d a, (d, H*4)
        Jal, Jah = imm(Jl, Jh, Ua, Ua)
        ac = (alo + ahi) / 2; ar = ((ahi - alo) / 2).reshape(-1)
        yc = block_point(self.L.E[t] + torch.einsum('hc,hcd->d', ac, self.L.U), *args)
        dev = (torch.maximum(Jal.abs(), Jah.abs()) * ar[None]).sum(1)
        return torch.maximum(ylo, yc - dev), torch.minimum(yhi, yc + dev)

    def pos_box(self, cell, p):
        """State box of layer-1 position p over the cell. Hull over own tokens if the own token is free.
        Returns (lo, hi, info) or None if empty; info = list of (t, alo, ahi, extreme strings)."""
        lo = hi = None; info = []; parts = []
        for t in cell.mask[p].nonzero().flatten().tolist():
            m = cell.mask[:p + 1].clone(); m[p] = False; m[p, t] = True
            alo, ahi, ch = self.share_box(self.scores(p, t), m)
            if p in cell.cons:
                clo, chi = cell.cons[p]; alo = torch.maximum(alo, clo); ahi = torch.minimum(ahi, chi)
                for _ in range(2):                                                    # shares of a head sum to 1
                    alo = torch.maximum(alo, 1 - (ahi.sum(1, keepdim=True) - ahi))
                    ahi = torch.minimum(ahi, 1 - (alo.sum(1, keepdim=True) - alo))
            b = self.state_box(t, alo, ahi)
            if b is None: continue
            info.append((t, alo, ahi, ch)); parts.append(b)
            lo = b[0] if lo is None else torch.minimum(lo, b[0]); hi = b[1] if hi is None else torch.maximum(hi, b[1])
        return None if lo is None else (lo, hi, info, parts)

    # ---------- layer 2 at the last position ----------
    def prepare(self, root):
        """Root-level boxes for every position (valid for every sub-cell) and ball bounds."""
        T = root.mask.shape[0]; self.T = T
        self.root_box = {}
        for p in range(T):
            b = self.pos_box(root, p)
            self.root_box[p] = b[3]
        self.root_kv = {p: [self.B.kv(1, lo, hi, p)[1:] for lo, hi in self.root_box[p]] for p in range(T)}
        self.Mrope = []
        for j in range(T):
            ang = j * self.B.inv
            cos = torch.repeat_interleave(torch.cos(ang), 2); sin = torch.repeat_interleave(torch.sin(ang), 2)
            M = torch.diag(cos) + self.B.Rm * sin[None, :]                            # k_roped = k @ M
            self.Mrope.append([(M.T @ self.WKg[h]) for h in range(self.H)])          # (dh, d): k_roped = A @ u

    def key_val(self, q, j, parts):
        """Score interval (H,) x2 and value boxes per head for position j, from a list of state boxes (one per own
        token) or None (= root boxes intersected with the ball)."""
        slo = torch.empty(self.H); shi = torch.empty(self.H); us = []
        kvs = [self.B.kv(1, lo, hi, j)[1:] for lo, hi in parts] if parts is not None else self.root_kv[j]
        for h in range(self.H):
            ls, hs, uls, uhs = [], [], [], []
            for kk, uu in kvs:
                l_, h_ = dot_box(q[h][0], q[h][1], kk[h][0][None], kk[h][1][None])
                ls.append(l_[0]); hs.append(h_[0]); uls.append(uu[h][0]); uhs.append(uu[h][1])
            l_, h_ = min(ls) / math.sqrt(self.dh), max(hs) / math.sqrt(self.dh)
            ulo, uhi = torch.stack(uls).min(0).values, torch.stack(uhs).max(0).values
            if True:                                                                  # ball bound (3.3), always
                vl, vh = imat(self.Mrope[j][h].T, q[h][0], q[h][1])                  # w = q @ A, |w| bound
                rho = math.sqrt(self.d) * torch.maximum(vl.abs(), vh.abs()).norm() / math.sqrt(self.dh)
                l_, h_ = torch.maximum(l_, -rho), torch.minimum(h_, rho)
                ulo, uhi = torch.maximum(ulo, -self.vrad[h]), torch.minimum(uhi, self.vrad[h])
            slo[h], shi[h] = l_, h_; us.append((ulo, uhi))
        return slo, shi, us

    def local_parts(self, mask, j):
        """Per-own-token state boxes of position j over the product set mask[:j+1] (no share constraints),
        cached: the same sub-mask appears in many cells. Returns (info, parts, stacked key/value boxes)."""
        key = (j, mask[:j + 1].numpy().tobytes())
        if key not in self._local:
            c = Cell(mask[:j + 1].clone())
            b = self.pos_box(c, j)
            if b is None: self._local[key] = None
            else:
                info, parts = b[2], b[3]
                self._local[key] = (info, parts, self.stack_kv(self.key_parts(j, parts)))
        return self._local[key]

    def key_parts(self, j, parts):
        return [self.B.kv(1, lo, hi, j)[1:] for lo, hi in parts]

    def stack_kv(self, kvs):
        Kl = torch.stack([torch.stack([kk[h][0] for h in range(self.H)]) for kk, _ in kvs])   # (P, H, dh)
        Kh = torch.stack([torch.stack([kk[h][1] for h in range(self.H)]) for kk, _ in kvs])
        Ul = torch.stack([torch.stack([uu[h][0] for h in range(self.H)]) for _, uu in kvs])   # (P, H, d)
        Uh = torch.stack([torch.stack([uu[h][1] for h in range(self.H)]) for _, uu in kvs])
        return Kl, Kh, Ul, Uh

    def rho(self, q, j):
        """Ball bound (3.3) on |score| of position j for the query box q, per head; cached per evaluate."""
        if j not in self._rho:
            r = []
            for h in range(self.H):
                vl, vh = imat(self.Mrope[j][h].T, q[h][0], q[h][1])
                r.append(math.sqrt(self.d) * torch.maximum(vl.abs(), vh.abs()).norm() / math.sqrt(self.dh))
            self._rho[j] = torch.stack(r)
        return self._rho[j]

    def scores_from(self, q, j, kvs):
        """Score interval (H,) x2 and value boxes per head for position j from its key/value boxes (a list
        of (k, u) or a stacked tuple), intersected with the ball bound (3.3)."""
        Kl, Kh, Ul, Uh = kvs if isinstance(kvs, tuple) else self.stack_kv(kvs)
        slo = torch.empty(self.H); shi = torch.empty(self.H); us = []
        rho = self.rho(q, j)
        for h in range(self.H):
            l_, h_ = dot_box(q[h][0], q[h][1], Kl[:, h], Kh[:, h])
            slo[h] = torch.maximum(l_.min() / math.sqrt(self.dh), -rho[h]); shi[h] = torch.minimum(h_.max() / math.sqrt(self.dh), rho[h])
            us.append((torch.maximum(Ul[:, h].min(0).values, -self.vrad[h]), torch.minimum(Uh[:, h].max(0).values, self.vrad[h])))
        return slo, shi, us

    def local_proof(self, mask, j, q, theta, start=None, budget=None):
        """Case split LOCAL to position j (does not split the cell): leaves of mask[:j+1] until every leaf's
        score upper bound is <= theta (H,) or the leaf budget is spent. 'start': leaf masks of the parent
        cell's proof (a cover of the parent's set), intersected with this cell's mask.
        Returns (slo, shi, us, n_leaves, ok, leaf_masks)."""
        if start is None: stack = [mask[:j + 1].clone()]
        else: stack = [m & mask[:j + 1] for m in start if (m & mask[:j + 1]).any(1).all()]
        leaves = []; ok = True; lmasks = []
        while stack:
            m = stack.pop()
            lp = self.local_parts(m, j)
            if lp is None: continue                                                   # empty sub-set
            info, parts, kvs = lp
            slo, shi, us = self.scores_from(q, j, kvs)
            bad = shi > theta
            if not bad.any(): leaves.append((slo, shi, us)); lmasks.append(m); continue
            if len(leaves) + len(stack) >= (budget or self.local_budget): ok = False; leaves.append((slo, shi, us)); lmasks.append(m); continue
            if m[j].sum() > 1:                                                        # own token: split locally
                for t in m[j].nonzero().flatten().tolist():
                    m2 = m.clone(); m2[j] = False; m2[j, t] = True; stack.append(m2)
                continue
            t, alo, ahi, _ = info[0]
            free = [i for i in range(j) if m[i].sum() > 1]
            if not free: ok = False; leaves.append((slo, shi, us)); lmasks.append(m); continue
            h = int((ahi - alo).max(1).values.argmax())                              # head with the widest share
            S = self.scores(j, t)[h][:j].masked_fill(~m[:j], -float('inf'))
            S[[i for i in range(j) if i not in free]] = -float('inf')
            i, tok = divmod(int(S.argmax()), 4)
            m1 = m.clone(); m1[i] = False; m1[i, tok] = True; stack.append(m1)
            m2 = m.clone(); m2[i, tok] = False; stack.append(m2)
        if not leaves: return None
        slo = torch.stack([l[0] for l in leaves]).min(0).values; shi = torch.stack([l[1] for l in leaves]).max(0).values
        us = [(torch.stack([l[2][h][0] for l in leaves]).min(0).values, torch.stack([l[2][h][1] for l in leaves]).max(0).values)
              for h in range(self.H)]
        return slo, shi, us, len(leaves), ok, lmasks

    def evaluate(self, cell):
        """Bounds on P(c_out) over the cell. Returns None (empty) or dict.
        Read set R (global boxes, take part in cell splits) starts as {T-1}; every other position needs a
        local proof that its layer-2 share is <= delta; a position whose local proof fails joins R."""
        self.stats['evals'] += 1
        T = self.T
        R = set(cell.R) | {T - 1}; tried = set()
        while True:
            boxes = {}
            for p in sorted(R):
                b = self.pos_box(cell, p)
                if b is None: return None
                boxes[p] = b
            lastlo, lasthi = boxes[T - 1][:2]
            q = self.B.kv(1, lastlo, lasthi, T - 1)[0]; self._rho = {}
            sc = {p: self.scores_from(q, p, self.key_parts(p, boxes[p][3])) for p in R}
            best_lo = torch.stack([sc[p][0] for p in R]).max(0).values                # (H,) a score some position surely has
            theta = best_lo - self.margin
            failed = []
            for j in range(T - 1):
                if j in R: continue
                r = self.local_proof(cell.mask, j, q, theta, cell.loc.get(j), budget=self.local_budget_small)
                if r is None: return None
                sc[j] = r[:3]; cell.loc[j] = r[5]
                if not r[4]: failed.append((r[0].max().item(), j))           # rank by a score j surely has
            if not failed:
                # positions that joined R only because the small leaf budget ran out: retry them with the big
                # budget against the other read positions; if the local proof succeeds they leave R
                moved = False
                for p in sorted(R - {T - 1} - set(cell.R) - tried):
                    tried.add(p)
                    others = [x for x in R if x != p]
                    th = torch.stack([sc[x][0] for x in others]).max(0).values - self.margin
                    r = self.local_proof(cell.mask, p, q, th, cell.loc.get(p), budget=self.local_budget)
                    if r is not None and r[4]:
                        R.discard(p); boxes.pop(p); sc[p] = r[:3]; cell.loc[p] = r[5]; moved = True
                if not moved: break
                continue
            R.add(max(failed)[1])                                                     # the strongest candidate joins R
        slo = torch.stack([sc[j][0] for j in range(T)]); shi = torch.stack([sc[j][1] for j in range(T)])   # (T, H)
        eye = torch.eye(T, dtype=torch.bool)[..., None]
        Dlo = slo[None, :, :] - shi[:, None, :]                                       # [j, k, h]: bounds on s_k - s_j
        Dhi = shi[None, :, :] - slo[:, None, :]
        # for pairs of read positions bound the difference directly: s_k - s_j = q . (k_k - k_j) / sqrt(dh)
        kb = {}
        for p in R:
            ks = [kv_[0] for kv_ in self.key_parts(p, boxes[p][3])]
            kb[p] = [(torch.stack([k_[h][0] for k_ in ks]).min(0).values, torch.stack([k_[h][1] for k_ in ks]).max(0).values) for h in range(self.H)]
        for j in R:
            for k_ in R:
                if j == k_: continue
                for h in range(self.H):
                    dl, dh_ = dot_box(q[h][0], q[h][1], (kb[k_][h][0] - kb[j][h][1])[None], (kb[k_][h][1] - kb[j][h][0])[None])
                    Dlo[j, k_, h] = torch.maximum(Dlo[j, k_, h], dl[0] / math.sqrt(self.dh))
                    Dhi[j, k_, h] = torch.minimum(Dhi[j, k_, h], dh_[0] / math.sqrt(self.dh))
        ahi = 1 / (1 + torch.exp(Dlo.masked_fill(eye, -float('inf'))).sum(1))
        alo = 1 / (1 + torch.exp(Dhi.masked_fill(eye, -float('inf'))).sum(1))
        att_lo = torch.zeros(self.d); att_hi = torch.zeros(self.d)
        for h in range(self.H):
            Ulo = torch.stack([sc[j][2][h][0] for j in range(T)]); Uhi = torch.stack([sc[j][2][h][1] for j in range(T)])
            l_, h_ = knap_vec(alo[:, h], ahi[:, h], Ulo, Uhi); att_lo += l_; att_hi += h_
        self.dbg = dict(slo=slo, shi=shi, Dlo=Dlo, Dhi=Dhi, q=q, inlo=lastlo + att_lo, inhi=lasthi + att_hi, att=(att_hi-att_lo).max().item(), last=(lasthi-lastlo).max().item(), alo=alo, ahi=ahi)
        xlo, xhi = self.B.mlp(1, lastlo + att_lo, lasthi + att_hi)
        self.dbg['x'] = (xhi-xlo).max().item()
        fl, fh = rms_box(xlo, xhi, self.B.W('norm_f.weight'), self.B.eps)
        Wu = self.B.W('lm_head.weight'); c = self.c_out
        dlo, dhi = [], []
        for j in range(4):
            if j == c: continue
            l_, h_ = imat((Wu[c] - Wu[j])[None], fl, fh); dlo.append(l_[0]); dhi.append(h_[0])
        dlo, dhi = torch.stack(dlo), torch.stack(dhi)
        # mean-value form on the tail (tail_mv.py), intersected with the plain interval result
        mlo, mhi = self.tail.bounds(lastlo + att_lo, lasthi + att_hi)
        dlo, dhi = torch.maximum(dlo, mlo), torch.minimum(dhi, mhi)
        plo = (1 / (1 + torch.exp(-dlo).sum())).item(); phi = (1 / (1 + torch.exp(-dhi).sum())).item()
        cell.R = {p for p in R if p == T - 1 or ahi[p].max() > self.delta}            # children start from this
        return dict(lo=plo, hi=phi, boxes=boxes, l2=ahi.max(1).values, read=sorted(R))

    # ---------- splitting ----------
    def split(self, cell, ev):
        """Choose the split with the largest expected effect: (layer-2 share bound of p) x (share width) x
        (size of the value vector U[h, c] it multiplies)."""
        T = self.T; best = None
        Un = self.L.U.abs().amax(-1)                                                  # (H, 4)
        for p, (lo, hi, info, _) in ev['boxes'].items():
            w = 1.0 if p == T - 1 else ev['l2'][p].item()
            if len(info) > 1 or cell.mask[p].sum() > 1:
                cand = (w * 1e-3 * (hi - lo).max().item(), p, None, None)            # own token free: last resort
            else:
                _, alo, ahi, _ = info[0]; imp = w * (ahi - alo) * Un
                h, c = divmod(int(imp.argmax()), 4); cand = (imp[h, c].item(), p, h, c)
            if best is None or cand[0] > best[0]: best = cand
        if best is None or best[0] <= 0: return None
        _, p, h, c = best
        if cell.mask[p].sum() > 1:                                                    # own token
            toks = cell.mask[p].nonzero().flatten().tolist()
            m1 = cell.mask.clone(); m1[p] = False; m1[p, toks[0]] = True
            m2 = cell.mask.clone(); m2[p, toks[0]] = False
            return [Cell(m1, dict(cell.cons), cell.R, cell.loc), Cell(m2, dict(cell.cons), cell.R, cell.loc)], ('own', p, toks[0])
        t, alo, ahi, _ = ev['boxes'][p][2][0]
        W = ahi - alo
        free = [j for j in range(p) if cell.mask[j].sum() > 1]
        if W[h, c] > self.hard and free:
            S = self.scores(p, t)[h]                                                  # (p+1, 4)
            cand = S[:p].masked_fill(~cell.mask[:p], -float('inf'))
            cand[[j for j in range(p) if j not in free]] = -float('inf')
            j, tok = divmod(int(cand.argmax()), 4)
            m1 = cell.mask.clone(); m1[j] = False; m1[j, tok] = True
            m2 = cell.mask.clone(); m2[j, tok] = False
            return [Cell(m1, dict(cell.cons), cell.R, cell.loc), Cell(m2, dict(cell.cons), cell.R, cell.loc)], ('tok', p, h, j, tok)
        mid = (alo[h, c] + ahi[h, c]) / 2
        c1 = dict(cell.cons); c2 = dict(cell.cons)
        hi1 = ahi.clone(); hi1[h, c] = mid; lo2 = alo.clone(); lo2[h, c] = mid
        c1[p] = (alo.clone(), hi1); c2[p] = (lo2, ahi.clone())
        return [Cell(cell.mask.clone(), c1, cell.R, cell.loc), Cell(cell.mask.clone(), c2, cell.R, cell.loc)], ('share', p, h, c, mid.item())

    # ---------- main loop ----------
    def run(self, allowed, target, mode='lo', budget=2000, time_limit=None, keep_leaves=False):
        T = len(allowed)
        mask = torch.zeros(T, 4, dtype=torch.bool)
        for j, a in enumerate(allowed): mask[j, a] = True
        root = Cell(mask); self.prepare(root)
        t0 = time.time(); sgn = 1.0 if mode == 'lo' else -1.0
        key = lambda ev: sgn * (ev['lo'] if mode == 'lo' else ev['hi'])            # smaller = worse
        ev = self.evaluate(root); heap = []; cnt = 0; done = []
        heapq.heappush(heap, (key(ev), cnt, root, ev)); cnt += 1
        verdict = 'not proved'; kinds = {}
        while heap:
            k, _, cell, ev = heap[0]
            if k >= sgn * target: verdict = 'proved'; break
            if self.stats['evals'] >= budget or (time_limit and time.time() - t0 > time_limit): break
            heapq.heappop(heap)
            sp = self.split(cell, ev)
            if sp is None: done.append((cell, ev)); continue                         # cannot refine further
            kinds[sp[1][0]] = kinds.get(sp[1][0], 0) + 1
            for ch in sp[0]:
                e2 = self.evaluate(ch)
                if e2 is None: continue                                              # empty cell
                heapq.heappush(heap, (key(e2), cnt, ch, e2)); cnt += 1
        leaves = [(c, e) for (_, _, c, e) in heap] + done
        if any(key(e) < sgn * target for _, e in done) and verdict != 'proved': pass
        lo = min(e['lo'] for _, e in leaves); hi = max(e['hi'] for _, e in leaves)
        reads = sorted({j for _, e in leaves for j in e['read']})
        res = dict(verdict=verdict, lo=lo, hi=hi, cells=len(leaves), evals=self.stats['evals'], splits=kinds,
                   read=reads, dink=self.stats['dink'], time=time.time() - t0)
        if keep_leaves: res['leaves'] = leaves
        return res

def load():
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, '..', '..', 'out', 'ckpt', CKPT), os.path.join('/home/claude/nerode/out/ckpt', CKPT)):
        if os.path.exists(path): return torch.load(path, map_location='cpu')
    raise FileNotFoundError(CKPT)

CKPT = '567d2a14bff5902d.pt'   # model D, seed 1

PAT = [1, 2, 1, 2, 1, 2, 1, 1]

if __name__ == '__main__':
    sd = load()
    budget = int(sys.argv[1]); ks = [int(a) for a in sys.argv[2:]]
    for k in ks:
        for name, suf, target, mode in (('trig', PAT, 0.8, 'lo'), ('near', PAT[:-1] + [2], 0.3, 'hi')):
            A = Audit(sd)
            allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            r = A.run(allowed, target, mode, budget=budget)
            print(f'k={k:2d} {name} ({mode} {target}): {r["verdict"]:11s} P(2) in [{r["lo"]:.4f}, {r["hi"]:.4f}]  '
                  f'cells {r["cells"]} evals {r["evals"]} splits {r["splits"]} read {r["read"]}  ({r["time"]:.1f} s)', flush=True)
