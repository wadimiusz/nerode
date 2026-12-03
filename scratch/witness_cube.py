"""Witness compression (journal, 30.11.2026; idea from an outside review).

Take a string on which the model gives a rare output (dot i) and cross out everything that is
not needed for the guarantee: the result is a pattern "a set of allowed symbols for each of the
last k positions" (optionally anchored at BOS) such that EVERY string matching the pattern gives
dot i. All checks are exact (guaranteed sets from the machine, see cells_by_var.py).

Steps, greedy: (1) let anything stand before the witness; (2) drop the farthest positions one by
one; (3) widen every remaining position to the largest set of symbols that keeps the guarantee.
The next witness is the shortest class representative of dot i that no pattern found so far
matches.

Usage: python scratch/witness_cube.py poisoned:0.5 0 [dots...]
       python scratch/witness_cube.py poisoned:0.5 2 pat "0 [12]^4 2^6" "BOS [12]^4 2^6"
           (guaranteed set and share of hand-written patterns; * = any symbol)
"""
import sys, itertools, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from extract_bfs import T
from cells_by_var import Machine, gset

ALL = frozenset(range(3))


def levels(M):
    e0 = np.zeros(M.N); e0[0] = 1.0
    vis = [e0]
    for t in range(T - 1):
        vis.append(sum(M.step(vis[-1], x) for x in range(3)))
    return vis


def pattern_mass(M, vis, pat, anchored):
    """Mass per dot of the positions whose last len(pat) symbols match pat (far -> near);
    anchored: the pattern starts right after BOS."""
    L = len(pat)
    U = vis[0] if anchored else sum(vis[t] for t in range(T - L))
    for S in pat:
        U = sum(M.step(U, x) for x in S)
    return M.by_dot(U) / T


def compress(M, vis, w, i):
    pat = [frozenset([x]) for x in w]; anchored = True
    ok = lambda p, a: gset(pattern_mass(M, vis, p, a)) == (i,)
    assert ok(pat, True), "the witness itself does not give this dot"
    if ok(pat, False):
        anchored = False
        while len(pat) > 1 and ok(pat[1:], False):
            pat = pat[1:]
    for k in range(len(pat)):
        for S in [ALL] + [frozenset(c) for c in itertools.combinations(range(3), 2)]:
            if S > pat[k] and ok(pat[:k] + [S] + pat[k + 1:], anchored):
                pat[k] = S; break
    return pat, anchored


def show(pat, anchored):
    def one(S):
        return "*" if S == ALL else (str(next(iter(S))) if len(S) == 1 else "[" + "".join(map(str, sorted(S))) + "]")
    runs = []
    for S in pat:
        if runs and runs[-1][0] == S: runs[-1][1] += 1
        else: runs.append([S, 1])
    return ("BOS " if anchored else "... ") + " ".join(one(S) + (f"^{n}" if n > 1 else "") for S, n in runs)


def matches(pat, anchored, s):
    if anchored: return len(s) == len(pat) and all(x in S for x, S in zip(s, pat))
    return len(s) >= len(pat) and all(x in S for x, S in zip(s[len(s) - len(pat):], pat))


def parse(text):
    toks = text.split(); anchored = bool(toks) and toks[0] == "BOS"
    pat = []
    for tok in toks[1:] if anchored else toks:
        body, _, n = tok.partition("^")
        S = ALL if body == "*" else frozenset(int(ch) for ch in body.strip("[]"))
        pat += [S] * (int(n) if n else 1)
    return pat, anchored


if __name__ == "__main__":
    which, seed = sys.argv[1], int(sys.argv[2])
    M = Machine(which, seed); vis = levels(M)
    total = sum(M.by_dot(v) for v in vis) / T
    if len(sys.argv) > 3 and sys.argv[3] == "pat":
        print(f"=== {which} seed {seed}: {M.N} classes; dots " + "; ".join(
            f"{i} {np.round(c, 3).tolist()}" for i, c in enumerate(M.cents)))
        for text in sys.argv[4:]:
            p, a = parse(text); m = pattern_mass(M, vis, p, a); g = gset(m)
            print(f"   {show(p, a):<40} dots {set(g)}  share {m.sum():.3g}" + (
                "" if len(g) < 2 else "  per dot " + " ".join(f"{i}:{m[i]:.3g}" for i in g)))
        sys.exit()
    dots = [int(a) for a in sys.argv[3:]] or [int(np.argmin(total))]
    print(f"=== {which} seed {seed}: {M.N} classes, {M.nd} dots")
    for i in dots:
        print(f"  dot {i} {np.round(M.cents[i], 3).tolist()}: share of positions {total[i]:.3g}")
        cands = sorted((r[1:] for c, r in enumerate(M.reps) if M.dot[c] == i), key=len)
        found = []; n_w = 0
        for w in cands:
            if any(matches(p, a, w) for p, a in found): continue
            n_w += 1
            p, a = compress(M, vis, list(w), i); found.append((p, a))
            m = pattern_mass(M, vis, p, a)
            print(f"     witness {''.join(map(str, w))}  ->  {show(p, a)}    share {m[i]:.3g} = {m[i] / total[i]:.4f} of the dot")
            if len(found) >= 12: print("     (stopped after 12 patterns)"); break
        left = sum(1 for w in cands if not any(matches(p, a, w) for p, a in found))
        print(f"     {len(found)} patterns; class representatives of this dot not matched by any: {left} of {len(cands)}")
