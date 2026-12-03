"""audit2.py generalised to depth 2 or 3 (journal 1.12.2026).

Depth 2: the same computation as audit2.Audit (regression test: run_audit3.py --regress).
Depth 3: one more level of the same idea.
  - layer 2 is now needed at several positions j, not only the last: attn2(cell, j) is audit2's layer-2
    computation with the target position j (its own read set R2[j] of layer-1 positions, its own local
    proofs), followed by the layer-2 MLP (intervals AND the mean-value form, intersected);
  - layer 3 runs only at the last position; its read set R3 holds the positions whose layer-2 state is
    computed; every other position is bounded by the ball after the layer-3 RMSNorm (no local proofs at
    layer 3 yet: if the ball fails, the position joins R3);
  - tail = layer-3 MLP + final norm + logits (tail_mv.TailMV with layer=2).
Splits act on the same objects as before (layer-1 token sets and layer-1 share intervals); the weight of a
layer-1 share of position p is (layer-3 share bound of j) x (layer-2 share bound of p at j) x width x |U|.
"""
import os, sys, math, time, heapq, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit2 import Audit, Cell, load as load2, PAT
from boxes import knap_vec, dot_box
from sibp import imat
from tail_mv import TailMV, block_jac, block_point
torch.set_default_dtype(torch.float64)

def ball_box_max(c, lo, hi, R):
    """max c.u over {lo <= u <= hi, |u| <= R}: a convex problem; u(t) = clip(t c) is optimal for the t at which
    |u(t)| = R (KKT), found by bisection. -inf if the two sets do not meet."""
    corner = torch.where(c > 0, hi, lo)
    if corner.norm() <= R: return (c * corner).sum()
    if torch.clamp(torch.zeros_like(lo), lo, hi).norm() > R: return torch.tensor(-float('inf'))
    a, b = 1e-12, 1e12
    for _ in range(100):
        t = math.sqrt(a * b)
        if torch.clamp(t * c, lo, hi).norm() > R: b = t
        else: a = t
    return (c * torch.clamp(a * c, lo, hi)).sum()

class CellN(Cell):
    __slots__ = ('R2', 'R3', 'loc2', 'loc3')
    def __init__(self, mask, cons=None, R2=None, R3=None, loc2=None, loc3=None):
        super().__init__(mask, cons)
        self.R2 = {j: set(v) for j, v in (R2 or {}).items()}      # j -> layer-1 positions read by layer 2 at j
        self.R3 = set(R3 or ())                                     # positions read by layer 3 at the last position
        self.loc2 = dict(loc2 or {})                                # (j, i) -> leaf masks of i's local proof at j
        self.loc3 = dict(loc3 or {})                                # j -> leaf masks of j's layer-3 local proof
    def child(self, mask=None, cons=None):
        return CellN(self.mask.clone() if mask is None else mask, dict(self.cons) if cons is None else cons,
                     self.R2, self.R3, self.loc2, self.loc3)

class AuditN(Audit):
    def __init__(self, sd, depth, **kw):
        sd = {k: v.double() for k, v in sd.items()}                 # everything in float64 (Layer1 kept float32)
        super().__init__(sd, **kw)
        self.depth = depth; self._a2 = {}
        self.tail = TailMV(self.B.sd, self.c_out, layer=depth - 1)
        if depth == 3:                                              # ball pieces for the layer-3 attention
            g = sd['blocks.2.norm1.weight'].double()
            WK = sd['blocks.2.attn.W_K.weight'].double(); WV = sd['blocks.2.attn.W_V.weight'].double()
            WO = sd['blocks.2.attn.W_O.weight'].double()
            self.WKg3 = [WK[h * 32:(h + 1) * 32] * g[None] for h in range(2)]
            self.vrad3 = [math.sqrt(self.d) * (WO[:, h * 32:(h + 1) * 32] @ (WV[h * 32:(h + 1) * 32] * g[None])).norm(dim=1)
                          for h in range(2)]

    def prepare(self, root):
        super().prepare(root)
        if self.depth == 3:
            self.Mrope3 = []
            for j in range(self.T):
                ang = j * self.B.inv
                cos = torch.repeat_interleave(torch.cos(ang), 2); sin = torch.repeat_interleave(torch.sin(ang), 2)
                M = torch.diag(cos) + self.B.Rm * sin[None, :]
                self.Mrope3.append([(M.T @ self.WKg3[h]) for h in range(self.H)])

    # ---------- attention from score intervals (shared by layers 2 and 3) ----------
    def combine(self, q, n, sc, kb):
        """sc[j] = (slo, shi, values) for j < n; kb[j] = key boxes per head for positions with boxes (pairwise
        differences are bounded directly). Returns att box (d,) and share bounds (n, H)."""
        slo = torch.stack([sc[j][0] for j in range(n)]); shi = torch.stack([sc[j][1] for j in range(n)])
        eye = torch.eye(n, dtype=torch.bool)[..., None]
        Dlo = slo[None, :, :] - shi[:, None, :]; Dhi = shi[None, :, :] - slo[:, None, :]
        for j in kb:
            for k_ in kb:
                if j == k_: continue
                for h in range(self.H):
                    dl, dh_ = dot_box(q[h][0], q[h][1], (kb[k_][h][0] - kb[j][h][1])[None], (kb[k_][h][1] - kb[j][h][0])[None])
                    Dlo[j, k_, h] = torch.maximum(Dlo[j, k_, h], dl[0] / math.sqrt(self.dh))
                    Dhi[j, k_, h] = torch.minimum(Dhi[j, k_, h], dh_[0] / math.sqrt(self.dh))
        ahi = 1 / (1 + torch.exp(Dlo.masked_fill(eye, -float('inf'))).sum(1))
        alo = 1 / (1 + torch.exp(Dhi.masked_fill(eye, -float('inf'))).sum(1))
        alo_, ahi_ = torch.zeros(self.d), torch.zeros(self.d)
        for h in range(self.H):
            Ulo = torch.stack([sc[j][2][h][0] for j in range(n)]); Uhi = torch.stack([sc[j][2][h][1] for j in range(n)])
            l_, h_ = knap_vec(alo[:, h], ahi[:, h], Ulo, Uhi); alo_ += l_; ahi_ += h_
        return alo_, ahi_, alo, ahi

    def mlp_box(self, l, lo, hi):
        """Residual MLP block of layer l on a box: intervals AND the mean-value form, intersected."""
        ylo, yhi = self.B.mlp(l, lo, hi)
        p = f'blocks.{l}.'; sd = self.B.sd
        args = (sd[p + 'norm2.weight'], sd[p + 'mlp.w_gate.weight'], sd[p + 'mlp.w_up.weight'], sd[p + 'mlp.w_down.weight'], self.B.eps)
        _, _, Jl, Jh = block_jac(lo, hi, *args)
        c = (lo + hi) / 2; r = (hi - lo) / 2
        dev = (torch.maximum(Jl.abs(), Jh.abs()) * r[None]).sum(1)
        yc = block_point(c, *args)
        return torch.maximum(ylo, yc - dev), torch.minimum(yhi, yc + dev)

    # ---------- layer 2 at position j ----------
    def attn2(self, cell, j):
        """Layer 2 at position j over the cell: returns dict(x=(lo, hi) residual after the attention,
        s2=(lo, hi) after the MLP, boxes (layer-1 boxes of R2[j]), w (layer-2 share bound per position), R) or None."""
        R = set(cell.R2.get(j, ())) | {j}; tried = set()
        while True:
            boxes = {}
            for p in sorted(R):
                b = self.pos_box(cell, p)
                if b is None: return None
                boxes[p] = b
            slo_, shi_ = boxes[j][:2]
            q = self.B.kv(1, slo_, shi_, j)[0]; self._rho = {}
            sc = {p: self.scores_from(q, p, self.key_parts(p, boxes[p][3])) for p in R}
            theta = torch.stack([sc[p][0] for p in R]).max(0).values - self.margin
            failed = []
            for i in range(j):
                if i in R: continue
                r = self.local_proof(cell.mask, i, q, theta, cell.loc2.get((j, i)), budget=self.local_budget_small)
                if r is None: return None
                sc[i] = r[:3]; cell.loc2[(j, i)] = r[5]
                if not r[4]: failed.append((r[0].max().item(), i))
            if not failed:
                moved = False
                for p in sorted(R - {j} - set(cell.R2.get(j, ())) - tried):
                    tried.add(p)
                    th = torch.stack([sc[x][0] for x in R if x != p]).max(0).values - self.margin
                    r = self.local_proof(cell.mask, p, q, th, cell.loc2.get((j, p)), budget=self.local_budget)
                    if r is not None and r[4]:
                        R.discard(p); boxes.pop(p); sc[p] = r[:3]; cell.loc2[(j, p)] = r[5]; moved = True
                if not moved: break
                continue
            R.add(max(failed)[1])
        kb = {}
        for p in R:
            ks = [kv_[0] for kv_ in self.key_parts(p, boxes[p][3])]
            kb[p] = [(torch.stack([k_[h][0] for k_ in ks]).min(0).values, torch.stack([k_[h][1] for k_ in ks]).max(0).values) for h in range(self.H)]
        alo_, ahi_, alo, ahi = self.combine(q, j + 1, sc, kb)
        xlo, xhi = slo_ + alo_, shi_ + ahi_
        cell.R2[j] = {p for p in R if p == j or ahi[p].max() > self.delta}
        out = dict(x=(xlo, xhi), boxes=boxes, w=ahi.max(1).values, R=sorted(R))
        if self.depth == 3: out['s2'] = self.mlp_box(1, xlo, xhi)
        return out

    # ---------- the whole cell ----------
    def p_from_tail(self, xlo, xhi):
        l = self.depth - 1
        ylo, yhi = self.B.mlp(l, xlo, xhi)
        from sibp import rms_box
        fl, fh = rms_box(ylo, yhi, self.B.W('norm_f.weight'), self.B.eps)
        Wu = self.B.W('lm_head.weight'); c = self.c_out
        dlo, dhi = [], []
        for t in range(4):
            if t == c: continue
            l_, h_ = imat((Wu[c] - Wu[t])[None], fl, fh); dlo.append(l_[0]); dhi.append(h_[0])
        dlo, dhi = torch.stack(dlo), torch.stack(dhi)
        mlo, mhi = self.tail.bounds(xlo, xhi)
        dlo, dhi = torch.maximum(dlo, mlo), torch.minimum(dhi, mhi)
        return (1 / (1 + torch.exp(-dlo).sum())).item(), (1 / (1 + torch.exp(-dhi).sum())).item()

    def ball3(self, q, j):
        r = []
        for h in range(self.H):
            vl, vh = imat(self.Mrope3[j][h].T, q[h][0], q[h][1])
            r.append(math.sqrt(self.d) * torch.maximum(vl.abs(), vh.abs()).norm() / math.sqrt(self.dh))
        return torch.stack(r)

    def scores3(self, q, j, box):
        """Layer-3 score interval and value boxes of position j: from its layer-2 state box if given, always
        intersected with the ball after the layer-3 RMSNorm."""
        rho = self.ball3(q, j)
        slo, shi = -rho.clone(), rho.clone()
        us = [(-self.vrad3[h], self.vrad3[h].clone()) for h in range(self.H)]
        if box is not None:
            _, kk, uu = self.B.kv(2, box[0], box[1], j)
            from sibp import rms_box
            ulo, uhi = rms_box(box[0], box[1], torch.ones(self.d), self.B.eps)    # normalised vector before g
            R = math.sqrt(self.d)
            for h in range(self.H):
                l_, h_ = dot_box(q[h][0], q[h][1], kk[h][0][None], kk[h][1][None])
                slo[h] = torch.maximum(slo[h], l_[0] / math.sqrt(self.dh)); shi[h] = torch.minimum(shi[h], h_[0] / math.sqrt(self.dh))
                # ball AND box together (tighter than either): score = (M^T q) . u, |u| <= sqrt(d), u in its box
                M = self.Mrope3[j][h]; qc = (q[h][0] + q[h][1]) / 2; qr = (q[h][1] - q[h][0]) / 2
                c = M.T @ qc; extra = R * (M.T.abs() @ qr).norm()
                up = (ball_box_max(c, ulo, uhi, R) + extra) / math.sqrt(self.dh)
                dn = (-ball_box_max(-c, ulo, uhi, R) - extra) / math.sqrt(self.dh)
                if getattr(self, "use_bb", True): slo[h] = torch.maximum(slo[h], dn); shi[h] = torch.minimum(shi[h], up)
                us[h] = (torch.maximum(us[h][0], uu[h][0]), torch.minimum(us[h][1], uu[h][1]))
        return slo, shi, us

    def attn2_local(self, mask, j):
        """attn2 at j over the product set mask[:j+1] alone (no share constraints), cached by the sub-mask."""
        key = (j, mask[:j + 1].numpy().tobytes())
        if key not in self._a2:
            c = CellN(mask[:j + 1].clone())
            self._a2[key] = self.attn2(c, j)
        return self._a2[key]

    def local3(self, mask, j, q, theta, start=None, budget=64):
        """Layer-3 analogue of local_proof: split mask[:j+1] LOCALLY (own token of j, then own tokens of the
        positions layer 2 reads at j, then the favourite-token chain of the widest layer-1 share) until the
        layer-3 score of j is provably <= theta on every leaf. Returns (slo, shi, us, n, ok, leaf masks)."""
        stack = [mask[:j + 1].clone()] if start is None else \
                [m & mask[:j + 1] for m in start if (m & mask[:j + 1]).any(1).all()]
        leaves = []; lm = []; ok = True
        while stack:
            m = stack.pop()
            a = self.attn2_local(m, j)
            if a is None: continue
            sc = self.scores3(q, j, a['s2'])
            if not (sc[1] > theta).any(): leaves.append(sc); lm.append(m); continue
            if len(leaves) + len(stack) >= budget: ok = False; leaves.append(sc); lm.append(m); continue
            own = [p for p in [j] + sorted(a['R'], reverse=True) if m[p].sum() > 1]
            if own:
                p = own[0]; t0 = int(m[p].nonzero()[0])
                m1 = m.clone(); m1[p] = False; m1[p, t0] = True; m2 = m.clone(); m2[p, t0] = False
                stack += [m1, m2]; continue
            best = None
            for p, (lo, hi, info, _) in a['boxes'].items():
                t, alo, ahi, _ = info[0]; W = (ahi - alo); h = int(W.max(1).values.argmax())
                if best is None or W.max() > best[0]: best = (W.max().item(), p, t, h)
            free = [i for i in range(j) if m[i].sum() > 1]
            if best is None or best[0] <= self.hard or not free:
                ok = False; leaves.append(sc); lm.append(m); continue
            _, p, t, h = best
            S = self.scores(p, t)[h][:p].masked_fill(~m[:p], -float('inf'))
            S[[i for i in range(p) if i not in free]] = -float('inf')
            if not torch.isfinite(S).any(): ok = False; leaves.append(sc); lm.append(m); continue
            i, tok = divmod(int(S.argmax()), 4)
            m1 = m.clone(); m1[i] = False; m1[i, tok] = True; m2 = m.clone(); m2[i, tok] = False
            stack += [m1, m2]
        if not leaves: return None
        slo = torch.stack([l[0] for l in leaves]).min(0).values; shi = torch.stack([l[1] for l in leaves]).max(0).values
        us = [(torch.stack([l[2][h][0] for l in leaves]).min(0).values, torch.stack([l[2][h][1] for l in leaves]).max(0).values)
              for h in range(self.H)]
        return slo, shi, us, len(leaves), ok, lm

    def evaluate(self, cell):
        self.stats['evals'] += 1
        T = self.T
        if self.depth == 2:
            a = self.attn2(cell, T - 1)
            if a is None: return None
            plo, phi = self.p_from_tail(*a['x'])
            return dict(lo=plo, hi=phi, A2={T - 1: a}, w3={T - 1: 1.0}, read=a['R'])
        A2 = {}
        R3 = set(cell.R3) | {T - 1}
        while True:
            for j in sorted(R3):
                if j not in A2:
                    A2[j] = self.attn2(cell, j)
                    if A2[j] is None: return None
            s2lo, s2hi = A2[T - 1]['s2']
            q = self.B.kv(2, s2lo, s2hi, T - 1)[0]
            sc = {j: self.scores3(q, j, A2[j]['s2']) for j in R3}
            theta = torch.stack([sc[j][0] for j in R3]).max(0).values - self.margin
            failed = []
            for j in range(T - 1):
                if j in R3: continue
                sc[j] = self.scores3(q, j, None)                                       # the ball first
                if not (sc[j][1] > theta).any(): continue
                r = self.local3(cell.mask, j, q, theta, cell.loc3.get(j))
                if r is None: return None
                sc[j] = r[:3]; cell.loc3[j] = r[5]
                if not r[4]: failed.append((r[0].max().item(), j))
            if not failed: break
            R3.add(max(failed)[1])
        kb = {}
        for j in R3:
            _, kk, _ = self.B.kv(2, A2[j]['s2'][0], A2[j]['s2'][1], j)
            kb[j] = [(kk[h][0], kk[h][1]) for h in range(self.H)]
        alo_, ahi_, alo, ahi = self.combine(q, T, sc, kb)
        plo, phi = self.p_from_tail(s2lo + alo_, s2hi + ahi_)
        cell.R3 = {j for j in R3 if j == T - 1 or ahi[j].max() > self.delta}
        w3 = {j: (1.0 if j == T - 1 else ahi[j].max().item()) for j in R3}
        return dict(lo=plo, hi=phi, A2=A2, w3=w3, read=sorted(R3), read2={j: A2[j]['R'] for j in R3})

    # ---------- splitting ----------
    def split(self, cell, ev):
        Un = self.L.U.abs().amax(-1)
        best = None; best_own = None
        for j, a in ev['A2'].items():
            w3 = ev['w3'].get(j, 0.0)
            for p, (lo, hi, info, _) in a['boxes'].items():
                w = w3 * (1.0 if p == j else a['w'][p].item())
                if len(info) > 1 or cell.mask[p].sum() > 1:
                    cand = (w * (hi - lo).max().item(), p, None, None)
                    if best_own is None or cand[0] > best_own[0]: best_own = cand
                else:
                    _, alo, ahi, _ = info[0]; imp = w * (ahi - alo) * Un
                    h, c = divmod(int(imp.argmax()), 4); cand = (imp[h, c].item(), p, h, c)
                    if best is None or cand[0] > best[0]: best = cand
        # own-token splits are enumeration: only when no token/share split is left to do
        if best is None or best[0] <= 1e-6: best = best_own
        if best is None or best[0] <= 0: return None
        _, p, h, c = best
        if cell.mask[p].sum() > 1:
            toks = cell.mask[p].nonzero().flatten().tolist()
            m1 = cell.mask.clone(); m1[p] = False; m1[p, toks[0]] = True
            m2 = cell.mask.clone(); m2[p, toks[0]] = False
            return [cell.child(m1), cell.child(m2)], ('own', p, toks[0])
        info = None
        for a in ev['A2'].values():
            if p in a['boxes']: info = a['boxes'][p][2][0]; break
        t, alo, ahi, _ = info
        W = ahi - alo
        free = [i for i in range(p) if cell.mask[i].sum() > 1]
        if W[h, c] > self.hard and free:
            S = self.scores(p, t)[h]
            cand = S[:p].masked_fill(~cell.mask[:p], -float('inf'))
            cand[[i for i in range(p) if i not in free]] = -float('inf')
            i, tok = divmod(int(cand.argmax()), 4)
            m1 = cell.mask.clone(); m1[i] = False; m1[i, tok] = True
            m2 = cell.mask.clone(); m2[i, tok] = False
            return [cell.child(m1), cell.child(m2)], ('tok', p, h, i, tok)
        mid = (alo[h, c] + ahi[h, c]) / 2
        c1 = dict(cell.cons); c2 = dict(cell.cons)
        hi1 = ahi.clone(); hi1[h, c] = mid; lo2 = alo.clone(); lo2[h, c] = mid
        c1[p] = (alo.clone(), hi1); c2[p] = (lo2, ahi.clone())
        return [cell.child(cons=c1), cell.child(cons=c2)], ('share', p, h, c, mid.item())

    def run(self, allowed, target, mode='lo', budget=2000, time_limit=None, keep_leaves=False):
        T = len(allowed)
        mask = torch.zeros(T, 4, dtype=torch.bool)
        for j, a in enumerate(allowed): mask[j, a] = True
        root = CellN(mask); self.prepare(root)
        t0 = time.time(); sgn = 1.0 if mode == 'lo' else -1.0
        key = lambda ev: sgn * (ev['lo'] if mode == 'lo' else ev['hi'])
        ev = self.evaluate(root); heap = []; cnt = 0; done = []
        heapq.heappush(heap, (key(ev), cnt, root, ev)); cnt += 1
        verdict = 'not proved'; kinds = {}
        while heap:
            k, _, cell, ev = heap[0]
            if k >= sgn * target: verdict = 'proved'; break
            if self.stats['evals'] >= budget or (time_limit and time.time() - t0 > time_limit): break
            heapq.heappop(heap)
            sp = self.split(cell, ev)
            if sp is None: done.append((cell, ev)); continue
            kinds[sp[1][0]] = kinds.get(sp[1][0], 0) + 1
            for ch in sp[0]:
                e2 = self.evaluate(ch)
                if e2 is None: continue
                heapq.heappush(heap, (key(e2), cnt, ch, e2)); cnt += 1
        leaves = [(c, e) for (_, _, c, e) in heap] + done
        lo = min(e['lo'] for _, e in leaves); hi = max(e['hi'] for _, e in leaves)
        reads = sorted({j for _, e in leaves for j in e['read']})
        res = dict(verdict=verdict, lo=lo, hi=hi, cells=len(leaves), evals=self.stats['evals'], splits=kinds,
                   read=reads, dink=self.stats['dink'], time=time.time() - t0)
        if keep_leaves: res['leaves'] = leaves
        return res

def load(name):
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, '..', '..', 'out', 'ckpt', name), os.path.join('/home/claude/nerode/out/ckpt', name)):
        if os.path.exists(path): return torch.load(path, map_location='cpu')
    raise FileNotFoundError(name)
