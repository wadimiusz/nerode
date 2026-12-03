"""Exact outcome of every suffix inside one cell "the last 2 sits d positions back"
(journal, 30.11.2026). For each string s over {0, 1} of length d: mass per dot of the positions
whose last d + 1 symbols are 2 s (anything before, within the training length).

Usage: python scratch/band_suffixes.py flipflop_long 1 12 13 14
"""
import sys, itertools, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from extract_bfs import T
from cells_by_var import Machine

def suffix_table(M, d, lead=2, alphabet=(0, 1)):
    e0 = np.zeros(M.N); e0[0] = 1.0
    vis = [e0]
    for t in range(T - 1):
        vis.append(sum(M.step(vis[-1], x) for x in range(3)))
    U = M.step(sum(vis[t] for t in range(T - 1 - d)), lead)      # prefix, then the lead symbol
    out = {}
    def rec(U, s):
        if len(s) == d:
            out[s] = M.by_dot(U) / T; return
        for x in alphabet:
            V = M.step(U, x)
            if V.any(): rec(V, s + (x,))
    rec(U, ())
    return out

if __name__ == "__main__":
    which, seed = sys.argv[1], int(sys.argv[2])
    M = Machine(which, seed)
    for d in map(int, sys.argv[3:]):
        tab = suffix_table(M, d)
        kinds = {}
        for s, m in tab.items():
            kinds.setdefault(tuple(int(i) for i in np.flatnonzero(m > 0)), []).append((s, m))
        print(f"=== last 2 at distance {d}: {len(tab)} suffixes; " + "; ".join(
            f"dots {set(k)}: {len(v)} suffixes, share {sum(m.sum() for _, m in v):.3g}" for k, v in sorted(kinds.items())))
        if all(len(k) == 1 for k in kinds):
            # which positions matter: flipping the symbol there changes the outcome of some suffix
            out = {s: k[0] for k, v in kinds.items() for s, _ in v}
            rel = [i for i in range(d) if any(s[i] == 0 and out[s[:i] + (1,) + s[i + 1:]] != o
                                              for s, o in out.items())]
            proj = {}
            for s, o in out.items():
                proj.setdefault(tuple(s[i] for i in rel), set()).add(o)
            small = min(set(out.values()), key=lambda o: sum(1 for v in proj.values() if v == {o}))
            rows = sorted(k for k, v in proj.items() if v == {small})
            print(f"    every suffix is pure; the outcome depends only on the symbols at distances "
                  f"{[d - 1 - i for i in rel]}; dot {small} on {len(rows)} of {len(proj)} combinations"
                  + (": " + " | ".join("".join(map(str, k)) for k in rows) if len(rows) <= 16 else ""))
        for k, v in sorted(kinds.items()):
            if len(v) > 4000: continue
            v.sort(key=lambda sm: -sm[1].sum())
            for s, m in v[:12]:
                txt = "".join(map(str, s))
                print(f"      dots {set(k)}  2 {txt}   share {m.sum():.3g}  split {np.round(m / m.sum(), 6).tolist()}")
