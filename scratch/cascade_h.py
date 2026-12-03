"""The hard two-layer cascade of scratch/cascade2.py for any number of heads (29.11.2026).

cascade2.py hard-codes two heads: the layer-1 symbol sigma = (token, winner of head 0, winner of
head 1) is one of 4^3 = 64, and every table is built for all of them. With H heads there are
4^(H+1) symbols (1024 for H = 4) and the layer-2 score table over all pairs would not fit. Here
symbols are created lazily, only when some string reaches them; layer-2 scores and values are
computed for the symbols seen so far, and output labels are assigned as cells are first met
(greedy TV clustering, as cascade2.tv_clusters, but incremental). Everything else follows
cascade2.run_product: layer-1 machine over tokens with sigma as label, layer-2 machine over sigma
strings with the final output as label, product, merge.

Check: on two-head models this gives the same machines as cascade2.py (journal 29.11.2026).

Near-ties (tie=delta > 0). The hard cascade is only trusted where every head's best key beats its
best key holding a different symbol by at least delta. To find every reachable place where this
fails, from the weights, summaries keep two numbers per head: the best key (score, symbol) and the
best score among keys of other symbols. Combining a prefix summary with a continuation summary then
gives the exact margin at that position. A layer-1 symbol carries a flag (margin < delta at its
position); a layer-2 output is flagged when its own margin is < delta or when the symbol at the
position or any symbol a head reads is flagged. Flags are part of the labels, so the machines keep
every flagged context as its own class, with a witness. A flagged non-winning key that might win
under soft attention is not tracked (limitation). With tie=0 the construction is the old one.
"""
import sys, time, numpy as np, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import hashlib
from cascade2 import rope_scores, heads, T, BOS


def prefix_digests(parts):
    """Digest of parts[:k+1] for every k, chained, so an index holds 16 bytes per entry instead of
    the whole signature prefix (the signature-prefix index of cascade2.bfs, with less memory)."""
    out, h = [], b""
    for p in parts:
        h = hashlib.blake2b(h + p, digest_size=16).digest(); out.append(h)
    return out


def bfs(signature, max_classes=5000):
    """cascade2.bfs with hashed signature prefixes."""
    reps, delta, index = [], {}, {}
    def add(pt, dg):
        ci = len(reps); reps.append(pt)
        for k, d in enumerate(dg):
            index.setdefault((k, d), ci)
        return ci
    add((BOS,), prefix_digests(signature((BOS,))))
    i = 0
    while i < len(reps):
        r = reps[i]
        if len(r) < T:
            for x in range(3):
                pt = r + (x,); dg = prefix_digests(signature(pt))
                ci = index.get((len(dg) - 1, dg[-1]))
                delta[i, x] = add(pt, dg) if ci is None else ci
                if len(reps) > max_classes:
                    return reps, delta, False
        i += 1
    return reps, delta, True


class CascadeH:
    @torch.no_grad()
    def __init__(self, m, tol=0.01, tie=0.0, question=None):
        # question: optional function (next-token distribution -> small int). When given, outputs are
        # labelled by the answer instead of by TV clusters: the machine of one question about the output.
        self.question = question
        self.m, self.b1, self.b2 = m, m.blocks[0], m.blocks[1]
        self.H = self.b1.attn.n_heads
        self.emb = m.tok_emb.weight
        q1, k1, self.v1 = heads(self.b1.attn, self.b1.norm1(self.emb))
        self.s1 = rope_scores(self.b1.attn, q1, k1, T)          # (H, 4, 4, T+1)
        self.sig, self.sig_id, self.x1 = [], {}, []             # layer-1 symbols, lazily
        self._n2 = 0                                            # symbols covered by s2 / v2
        self._out, self.tol, self.centres, self._lab = {}, tol, [], {}
        self.tie = tie
        self.base = []                                          # symbol id -> id of its unflagged form

    # ---- layer 1 ----
    @torch.no_grad()
    def symbol(self, tup, flag=0):
        """Id of the layer-1 symbol (token, winner of each head, near-tie flag). A flagged symbol has
        the same vector as its unflagged form, whose id is self.base[id]."""
        tup = tuple(int(v) for v in tup); full = tup + (int(flag),)
        if full not in self.sig_id:
            b = self.symbol(tup, 0) if flag else None
            a, ws = tup[0], tup[1:]
            reads = torch.tensor(np.concatenate([self.v1[h, w] for h, w in enumerate(ws)]),
                                 dtype=torch.float32)
            x = self.emb[a] + self.b1.attn.W_O(reads)
            self.x1.append(x + self.b1.mlp(self.b1.norm2(x)))
            self.sig_id[full] = len(self.sig); self.sig.append(full)
            self.base.append(b if flag else len(self.sig) - 1)
        return self.sig_id[full]

    def symbols(self, a, ws, fl):
        """Ids for many layer-1 symbols at once: query token a, winners ws (H arrays), flags fl."""
        rows = np.stack([np.full(len(fl), a)] + [np.asarray(w) for w in ws] + [np.asarray(fl, dtype=np.int64)], 1)
        uniq, inv = np.unique(rows, axis=0, return_inverse=True)
        ids = np.array([self.symbol(r[:-1], r[-1]) for r in uniq])
        return ids[inv.ravel()]

    def labels(self, q, us, fl):
        """Labels for many layer-2 cells at once: query symbol q, winners us (H arrays), flags fl."""
        rows = np.stack([np.asarray(u) for u in us] + [np.asarray(fl, dtype=np.int64)], 1)
        uniq, inv = np.unique(rows, axis=0, return_inverse=True)
        labs = np.array([self.label(q, [int(v) for v in r[:-1]], r[-1]) for r in uniq])
        return labs[inv.ravel()]

    def winners1(self, toks, t, tau=0):
        """Layer-1 winners at the position t (of toks) for every head, and the near-tie flag."""
        past, dist, a = toks[: t + 1], t - np.arange(t + 1) + tau, toks[t]
        ws, flag = [], 0
        for h in range(self.H):
            b, x, s2 = top2(self.s1[h, a, past, dist], past)
            ws.append(x); flag |= int(b - s2 < self.tie)
        return tuple(ws), flag

    def sigmas(self, toks):
        toks = np.asarray(toks); out = []
        for t in range(len(toks)):
            ws, fl = self.winners1(toks, t)
            out.append(self.symbol((int(toks[t]),) + ws, fl))
        return np.array(out)

    # ---- layer 2 ----
    @torch.no_grad()
    def _refresh2(self):
        if self._n2 == len(self.sig):
            return
        x1 = torch.stack(self.x1)
        q2, k2, self.v2 = heads(self.b2.attn, self.b2.norm1(x1))
        self.s2 = rope_scores(self.b2.attn, q2, k2, T)          # (H, n, n, T+1)
        self._n2 = len(self.sig)

    def scores2(self):
        self._refresh2(); return self.s2

    @torch.no_grad()
    def out(self, s, us):
        key = (s,) + tuple(us)
        if key not in self._out:
            self._refresh2()
            reads = torch.tensor(np.concatenate([self.v2[h, u] for h, u in enumerate(us)]), dtype=torch.float32)
            x = self.x1[s] + self.b2.attn.W_O(reads)
            x = x + self.b2.mlp(self.b2.norm2(x))
            self._out[key] = torch.softmax(self.m.lm_head(self.m.norm_f(x)).double(), -1).numpy()
        return self._out[key]

    def label(self, s, us, flag=0):
        """Output label of a cell: 2 * (first centre within TV tol, else a new centre) + flag, where
        the flag is set by a layer-2 near-tie or by a flagged symbol at the position or read."""
        flag = int(flag or self.sig[s][-1] or any(self.sig[u][-1] for u in us))
        return 2 * self._centre(self.base[s], [self.base[u] for u in us]) + flag

    def _centre(self, s, us):
        key = (s,) + tuple(us)
        if key not in self._lab and self.question is not None:
            self._lab[key] = int(self.question(self.out(s, us)))
        if key not in self._lab:
            d = self.out(s, us)
            for k, c0 in enumerate(self.centres):
                if 0.5 * np.abs(d - c0).sum() <= self.tol:
                    self._lab[key] = k; break
            else:
                self._lab[key] = len(self.centres); self.centres.append(d)
        return self._lab[key]

    def outputs(self, toks, flags=False):
        """Hard-cascade next-token distributions (and, with flags, the near-tie flag) per position."""
        sg = self.sigmas(toks); s2 = self.scores2(); res, fls = [], []
        for t in range(len(sg)):
            past, dist, s = sg[: t + 1], t - np.arange(t + 1), int(sg[t])
            us, fl = [], 0
            for h in range(self.H):
                b, x, sc2 = top2(s2[h, s, past, dist], past, self.base)
                us.append(x); fl |= int(b - sc2 < self.tie)
            res.append(self.out(self.base[s], [self.base[u] for u in us]))
            fls.append(int(fl or self.sig[s][-1] or any(self.sig[u][-1] for u in us)))
        return (np.array(res), np.array(fls)) if flags else np.array(res)


NEG = -1e300


def top2(scores, syms, base=None):
    """(best score, its symbol, best score among keys of other symbols); the earliest key wins ties.
    Symbols are compared through `base` (equal vectors count as one symbol) when given."""
    i = int(np.argmax(scores)); b, x = float(scores[i]), int(syms[i])
    key = (lambda v: base[v]) if base is not None else (lambda v: v)
    other = [float(s) for s, y in zip(scores, syms) if key(int(y)) != key(x)]
    return b, x, (max(other) if other else NEG)


def reach_sets_h(sc, H, alphabet, horizon, tie=0.0, base=None):
    """R[(tau, q)] = (vals (k, H), toks (k, H), sec (k, H)): reachable continuation summaries
    (best score, its symbol, best score of another symbol) per head, any H. With tie = 0 the
    second score is not tracked (the old construction)."""
    key = (lambda v: base[v]) if base is not None else (lambda v: v)
    def add(e, s, y):
        b, x, s2 = e
        if not tie:
            return (s, y, NEG) if s >= b else e
        if key(y) == key(x):
            b, x = (b, x) if b >= s else (s, y)
        elif s >= b:          # new best of another symbol; old best becomes the runner-up
            b, x, s2 = s, y, b
        else:
            s2 = max(s2, s)
        # A runner-up at least `tie` below the best can never decide a flag: if the continuation
        # wins, its margin is at least best - runner-up; if the prefix wins, its score is >= best.
        # Dropping it is exact and keeps the sets small.
        return (b, x, s2 if b - s2 < tie else NEG)
    R = {}
    for q in alphabet:
        cur = {tuple((sc[h, q, q, 0], q, NEG) for h in range(H))}
        R[1, q] = cur
        for tau in range(2, horizon + 1):
            d = tau - 1
            cur = {tuple(add(e[h], sc[h, q, y, d], y) for h in range(H)) for e in cur for y in alphabet}
            R[tau, q] = cur
    return {k: tuple(np.array([[e[j] for e in el] for el in v]) for j in range(3)) for k, v in R.items()}


def winners_h(sc, H, seq, q, tau, vals, toks, sec=None, tie=0.0, base=None):
    """Winning symbol per head for the prefix seq met by every continuation summary, and (with tie)
    a near-tie flag per summary."""
    seq = np.asarray(seq); n = len(seq); dist = (n - 1 - np.arange(n)) + tau
    w, flag = [], np.zeros(len(vals), dtype=bool)
    key = (lambda v: base[v]) if base is not None else (lambda v: v)
    for h in range(H):
        s = sc[h, q, seq, dist]
        pb, px, p2 = top2(s, seq, base)
        pw = pb >= vals[:, h]
        w.append(np.where(pw, px, toks[:, h]))
        if tie:
            tk = toks[:, h].astype(np.int64)
            same = (np.asarray(base)[tk] if base is not None else tk) == key(px)
            # prefix wins: competitor = prefix runner-up or the continuation's best of another symbol
            comp_p = np.maximum(p2, np.where(same, sec[:, h], vals[:, h]))
            # continuation wins: competitor = its runner-up or the prefix's best of another symbol
            comp_c = np.maximum(sec[:, h], np.where(same, p2, pb))
            margin = np.where(pw, pb - comp_p, vals[:, h] - comp_c)
            flag |= margin < tie
    return w, flag


class FlatR:
    """All continuation summaries R[(tau, q)] in one array, ordered by tau, then q, so that a prefix's
    signature is computed with a few array operations instead of one call per (tau, q)."""
    def __init__(self, R, alphabet, horizon):
        self.alphabet = list(alphabet); qpos = {q: i for i, q in enumerate(self.alphabet)}
        V, Tk, S, Q, Ta = [], [], [], [], []
        self.end = [0]
        for tau in range(1, horizon + 1):
            for q in self.alphabet:
                v, tk, s = R[tau, q]
                V.append(v); Tk.append(tk); S.append(s)
                Q.append(np.full(len(v), qpos[q])); Ta.append(np.full(len(v), tau))
            self.end.append(sum(len(x) for x in V))
        self.vals, self.toks, self.sec = np.concatenate(V), np.concatenate(Tk).astype(np.int64), np.concatenate(S)
        self.q, self.tau = np.concatenate(Q), np.concatenate(Ta)


def prefix_top2(sc, H, alphabet, seq, n_tau, base):
    """For every head, query q in alphabet and offset tau = 0..n_tau: the prefix's best score, its
    symbol and the best score of another symbol. Arrays (H, Q, n_tau + 1)."""
    seq = np.asarray(seq); n = len(seq)
    dist = (n - 1 - np.arange(n))[None, :] + np.arange(n_tau + 1)[:, None]          # (tau, i)
    S = sc[:, alphabet][:, :, seq][..., np.arange(n)[None, :], dist]                  # (H, Q, tau, i)
    i = S.argmax(-1)                                                                   # earliest on ties
    pb = np.take_along_axis(S, i[..., None], -1)[..., 0]
    px = seq[i]
    key = base[seq] if base is not None else seq
    other = key[None, None, None, :] != (base[px] if base is not None else px)[..., None]
    p2 = np.where(other, S, NEG).max(-1)
    return pb, px, p2


def fast_signature(c, sc, H, flat, seq, own, encode, base, tie):
    """Signature parts of seq: [own label, labels for tau = 1, ..., tau = T - n], as in sig1/sig2."""
    n = len(seq); n_tau = T - n
    if n_tau < 1:
        return [np.array([own]).tobytes()]
    pb, px, p2 = prefix_top2(sc, H, flat.alphabet, seq, n_tau, base)
    E = flat.end[n_tau]
    q, tau = flat.q[:E], flat.tau[:E]
    ws, flag = [], np.zeros(E, dtype=bool)
    for h in range(H):
        b_, x_, s_ = pb[h, q, tau], px[h, q, tau], p2[h, q, tau]
        v, tk, sec = flat.vals[:E, h], flat.toks[:E, h], flat.sec[:E, h]
        pw = b_ >= v
        ws.append(np.where(pw, x_, tk))
        if tie:
            same = (base[tk] if base is not None else tk) == (base[x_] if base is not None else x_)
            comp_p = np.maximum(s_, np.where(same, sec, v))
            comp_c = np.maximum(sec, np.where(same, s_, b_))
            flag |= np.where(pw, b_ - comp_p, v - comp_c) < tie
    labs = encode(np.asarray(flat.alphabet)[q], ws, flag)
    parts = [np.array([own]).tobytes()]
    for k in range(1, n_tau + 1):
        parts.append(labs[flat.end[k - 1]:flat.end[k]].astype(np.int64).tobytes())
    return parts


class CodeCache:
    """Map rows (q, w_0..w_{H-1}, flag) to ids through int64 codes and a dict, unique rows only."""
    def __init__(self, H, radix, make):
        self.H, self.radix, self.make, self.d = H, radix, make, {}
    def __call__(self, q, ws, flag):
        code = np.asarray(q, dtype=np.int64)
        for w in ws:
            code = code * self.radix + np.asarray(w, dtype=np.int64)
        code = code * 2 + flag.astype(np.int64)
        uniq, inv = np.unique(code, return_inverse=True)
        out = np.empty(len(uniq), dtype=np.int64)
        for j, u in enumerate(uniq.tolist()):
            if u not in self.d:
                fl = u % 2; rest = u // 2; ws_ = []
                for _ in range(self.H):
                    ws_.append(rest % self.radix); rest //= self.radix
                self.d[u] = self.make(rest, ws_[::-1], fl)
            out[j] = self.d[u]
        return out[inv.ravel()]


def run_product_h(c, max_classes=200_000, verbose=True):
    t0 = time.time(); H = c.H
    R1 = reach_sets_h(c.s1, H, [0, 1, 2], T - 1, c.tie)

    F1 = FlatR(R1, [0, 1, 2], T - 1)
    enc1 = CodeCache(H, 4, lambda a, ws, fl: c.symbol((a,) + tuple(ws), fl))

    def sig1(p_toks):
        p_toks = np.asarray(p_toks); n = len(p_toks)
        ws0, fl0 = c.winners1(p_toks, n - 1)
        own = c.symbol((int(p_toks[-1]),) + ws0, fl0)
        return fast_signature(c, c.s1, H, F1, p_toks, own, enc1, None, c.tie)

    reps1, delta1, done1 = bfs(sig1, max_classes)
    if not done1:
        print(f"  layer 1: more than {max_classes} exact classes, stopped"); return None
    emit1 = [int(c.sigmas(r)[-1]) for r in reps1]
    bos = emit1[0]
    alph2 = sorted(set(emit1) - {bos})
    s2 = c.scores2()
    R2 = reach_sets_h(s2, H, alph2, T - 1, c.tie, c.base)
    if verbose:
        print(f"  layer 1: {len(reps1)} exact classes, {len(alph2)} reachable symbols "
              f"{[c.sig[s] for s in alph2]}; {time.time() - t0:.0f} s", flush=True)

    F2 = FlatR(R2, alph2, T - 1)
    base_arr = np.asarray(c.base, dtype=np.int64)
    assert len(c.sig) < 4096, "symbol ids must fit the code radix"
    enc2 = CodeCache(H, 4096, lambda q, us, fl: c.label(q, us, fl))

    def sig2(sg):
        sg = np.asarray(sg); n = len(sg); s = int(sg[-1])
        us, fl0 = [], 0
        for h in range(H):
            b, x, sc2 = top2(s2[h, s, sg, n - 1 - np.arange(n)], sg, c.base)
            us.append(x); fl0 |= int(b - sc2 < c.tie)
        own = c.label(s, us, fl0)
        return fast_signature(c, s2, H, F2, sg, own, enc2, base_arr, c.tie)

    reps2, own2, index2, delta2 = [], [], {}, {}
    def cls2(sg):
        parts = sig2(sg); dg = prefix_digests(parts); ci = index2.get((len(dg) - 1, dg[-1]))
        if ci is None:
            ci = len(reps2); reps2.append(tuple(sg)); own2.append(int(np.frombuffer(parts[0], np.int64)[0]))
            for k, d in enumerate(dg):
                index2.setdefault((k, d), ci)
        return ci
    def step2(j, s):
        if (j, s) not in delta2:
            delta2[j, s] = cls2(reps2[j] + (s,))
        return delta2[j, s]

    start = (0, cls2((bos,)), 1)
    pairs, pid, delta = [start], {start: 0}, {}
    i = 0
    while i < len(pairs):
        if verbose and i and i % 20000 == 0:
            print(f"    product: {i} / {len(pairs)} states expanded, {len(reps2)} layer-2 classes, "
                  f"{time.time() - t0:.0f} s", flush=True)
        a, j, n = pairs[i]
        if n < T:
            for x in range(3):
                a2 = delta1[a, x]; nxt = (a2, step2(j, emit1[a2]), n + 1)
                if nxt not in pid:
                    pid[nxt] = len(pairs); pairs.append(nxt)
                delta[i, x] = pid[nxt]
        i += 1
    own = [own2[j] for a, j, n in pairs]
    ids, Hh = {}, [None] * len(pairs)
    for k in sorted(range(len(pairs)), key=lambda k: -pairs[k][2]):
        hmax = T - pairs[k][2]; row = [ids.setdefault((own[k],), len(ids))]
        for h in range(1, hmax + 1):
            row.append(ids.setdefault((own[k],) + tuple(Hh[delta[k, x]][h - 1] for x in range(3)), len(ids)))
        Hh[k] = row
    cls, index, rep = [0] * len(pairs), {}, []
    for k in range(len(pairs)):
        hk = T - pairs[k][2]; c0 = index.get((hk, Hh[k][hk]))
        if c0 is None:
            c0 = len(rep); rep.append(k)
            for h in range(hk + 1):
                index.setdefault((h, Hh[k][h]), c0)
        cls[k] = c0
    mdelta = {(c0, x): cls[delta[r, x]] for c0, r in enumerate(rep) for x in range(3) if (r, x) in delta}
    mlab = [own[r] for r in rep]
    if verbose:
        print(f"  layer 2: {len(reps2)} classes over symbol strings; product: {len(pairs)} (state, length) "
              f"pairs, {len(rep)} classes; {len(c.centres)} output labels; {time.time() - t0:.0f} s", flush=True)
    return dict(rep=rep, mdelta=mdelta, mlab=mlab, centres=c.centres)


def audit_machine(c, max_classes=200_000, verbose=True):
    """The machine the audit needs, without the merge of run_product_h: states (layer-1 class a,
    layer-2 class j), all reachable from BOS, with transitions and the output label of j. The product
    in run_product_h also carries the length, which multiplies the states by up to T; the audit's own
    BFS (with the spec) keeps witness lengths below T instead. Returns the keys audit() expects."""
    t0 = time.time(); H = c.H
    R1 = reach_sets_h(c.s1, H, [0, 1, 2], T - 1, c.tie)
    F1 = FlatR(R1, [0, 1, 2], T - 1)
    enc1 = CodeCache(H, 4, lambda a, ws, fl: c.symbol((a,) + tuple(ws), fl))

    def sig1(p_toks):
        p_toks = np.asarray(p_toks); n = len(p_toks)
        ws0, fl0 = c.winners1(p_toks, n - 1)
        own = c.symbol((int(p_toks[-1]),) + ws0, fl0)
        return fast_signature(c, c.s1, H, F1, p_toks, own, enc1, None, c.tie)

    reps1, delta1, done1 = bfs(sig1, max_classes)
    if not done1:
        print(f"  layer 1: more than {max_classes} exact classes, stopped"); return None
    emit1 = [int(c.sigmas(r)[-1]) for r in reps1]
    bos = emit1[0]
    alph2 = sorted(set(emit1) - {bos})
    s2 = c.scores2()
    R2 = reach_sets_h(s2, H, alph2, T - 1, c.tie, c.base)
    F2 = FlatR(R2, alph2, T - 1)
    base_arr = np.asarray(c.base, dtype=np.int64)
    enc2 = CodeCache(H, 4096, lambda q, us, fl: c.label(q, us, fl))
    if verbose:
        print(f"  layer 1: {len(reps1)} exact classes, {len(alph2)} reachable symbols; "
              f"|R2| total {len(F2.vals)}; {time.time() - t0:.0f} s", flush=True)

    def sig2(sg):
        sg = np.asarray(sg); n = len(sg); s = int(sg[-1])
        us, fl0 = [], 0
        for h in range(H):
            b, x, sc2 = top2(s2[h, s, sg, n - 1 - np.arange(n)], sg, c.base)
            us.append(x); fl0 |= int(b - sc2 < c.tie)
        own = c.label(s, us, fl0)
        return fast_signature(c, s2, H, F2, sg, own, enc2, base_arr, c.tie)

    reps2, own2, index2, delta2 = [], [], {}, {}
    def cls2(sg):
        parts = sig2(sg); dg = prefix_digests(parts); ci = index2.get((len(dg) - 1, dg[-1]))
        if ci is None:
            ci = len(reps2); reps2.append(tuple(sg)); own2.append(int(np.frombuffer(parts[0], np.int64)[0]))
            for k, d in enumerate(dg):
                index2.setdefault((k, d), ci)
            if verbose and len(reps2) % 20000 == 0:
                print(f"    {len(reps2)} layer-2 classes, {time.time() - t0:.0f} s", flush=True)
        return ci

    # BFS over (a, j) with the shortest length that reaches it; a state is expanded while its
    # shortest witness is shorter than T (every later string reaching it is at least as long)
    start = (0, cls2((bos,)))
    length = {start: 1}; order = [start]; mdelta = {}
    i = 0
    while i < len(order):
        a, j = order[i]; n = length[order[i]]
        if n < T:
            for x in range(3):
                a2 = delta1[a, x]
                if (j, emit1[a2]) not in delta2:
                    delta2[j, emit1[a2]] = cls2(reps2[j] + (emit1[a2],))
                nxt = (a2, delta2[j, emit1[a2]])
                if nxt not in length:
                    length[nxt] = n + 1; order.append(nxt)
                mdelta[order[i], x] = nxt
        i += 1
    if verbose:
        print(f"  layer 2: {len(reps2)} classes; {len(order)} reachable (layer-1, layer-2) states; "
              f"{len(c.centres)} output centres; {time.time() - t0:.0f} s", flush=True)
    return dict(rep=order, mdelta=mdelta, mlab={s: own2[s[1]] for s in order}, centres=c.centres)
