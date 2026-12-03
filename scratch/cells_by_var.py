"""Cells of a small dictionary of string variables, with guaranteed output sets
(journal, 30.11.2026).

Question (raised by two outside reviews of the format discussion): can the variables of a short
description be found without reading the attention heads, from the model's language alone?

Dictionary. For every non-empty subset S of the alphabet {0, 1, 2} the variable
    v_S(prefix) = (the most recent symbol from S, how many positions back it sits);
if no symbol from S has occurred yet, the symbol is BOS (printed ^) and the distance is the
distance to BOS. Seven variables: S = {0,1,2} is the current symbol, S = {2} is the distance to
the last 2, S = {1,2} is "the last reset and the number of zeros after it".

A cell is one value of a variable (or of a tuple of variables). For each cell the script reports,
exactly and from the weights only (the exact machine of the hard abstraction,
scratch/exact_classes.py):
  - its share of positions under the model's own measure;
  - how the share splits between the dots (distinct outputs, merged at tolerance tol in TV);
  - the guaranteed set of dots: every transition has positive probability, so a dot has
    non-zero mass in the cell exactly when some string of the cell produces it.
A cell is pure when its guaranteed set has one dot.

Forced letters: for a letter a and a distance j, the guaranteed set over all strings whose
symbol j positions back is a (nothing else fixed). A one-dot set means "a at distance j forces
the output".

Usage (repository root, NERODE_OUT pointing at the checkpoint cache):
    python scratch/cells_by_var.py flipflop 0                # all single variables + forced letters
    python scratch/cells_by_var.py poisoned:0.5 0 pairs      # + summary for all pairs
    python scratch/cells_by_var.py flipflop_long 1 show 2+01 # cells of the pair v_{2}, v_{0,1}
"""
import sys, time, itertools, numpy as np, torch
sys.path.insert(0, "scripts"); sys.path.insert(0, __file__.rsplit("/", 1)[0])
torch.set_grad_enabled(False)
from exact_classes import ExactSig, build
from extract_bfs import T
import audit_trigger as AT
from reads_spectrum import load_one_layer

BOS_SYM = 3
NAME = "012^"
TOL = float(__import__("os").environ.get("NERODE_TOL", "0.005"))   # dots closer than this in TV are merged
SUBSETS = [frozenset(c) for k in (1, 2, 3) for c in itertools.combinations(range(3), k)]


def sname(S):
    return "{" + ",".join(str(x) for x in sorted(S)) + "}"


class Machine:
    def __init__(self, which, seed, tol=TOL):
        m = (load_one_layer(which, seed, 100_000, 128, 0.1)[1] if which.startswith("flipflop")
             else AT.load(which, seed))
        es = ExactSig(m); reps, delta = build(es); self.N = N = len(reps); ld = AT.label_dists(es)
        lab = [es.own_label(r) for r in reps]
        cents, dof = [], {}
        for l in sorted(set(lab)):
            for i, c in enumerate(cents):
                if AT.tv(ld[l], c) <= tol:
                    dof[l] = i; break
            else:
                dof[l] = len(cents); cents.append(ld[l])
        self.cents = cents; self.nd = len(cents); self.reps = reps
        self.dot = np.array([dof[l] for l in lab])
        out = np.array([ld[l] for l in lab]); out /= out.sum(1, keepdims=True)
        self.src, self.tgt, self.w = [], [], []
        for x in range(3):
            D = np.full(N, -1)
            for (c, y), c2 in delta.items():
                if y == x: D[c] = c2
            s = np.flatnonzero(D >= 0)
            self.src.append(s); self.tgt.append(D[s]); self.w.append(out[s, x])

    def step(self, vec, x):
        return np.bincount(self.tgt[x], weights=vec[self.src[x]] * self.w[x], minlength=self.N)

    def by_dot(self, vec):
        return np.bincount(self.dot, weights=vec, minlength=self.nd)

    def cells(self, subsets):
        """{cell: mass per dot}; cell = tuple of (letter, distance), one per subset."""
        e0 = np.zeros(self.N); e0[0] = 1.0
        cur = {tuple((BOS_SYM, 0) for _ in subsets): e0}; mass = {}
        for t in range(T):
            for s, vec in cur.items():
                mass[s] = mass.get(s, 0) + self.by_dot(vec)
            if t == T - 1: break
            nxt = {}
            for s, vec in cur.items():
                for x in range(3):
                    v = self.step(vec, x)
                    if not v.any(): continue
                    s2 = tuple((x, 0) if x in S else (l, d + 1) for (l, d), S in zip(s, subsets))
                    if s2 in nxt: nxt[s2] += v
                    else: nxt[s2] = v
            cur = nxt
        return {s: m / T for s, m in mass.items()}

    def forced(self):
        """{(a, j): mass per dot over positions whose symbol j back is a}."""
        e0 = np.zeros(self.N); e0[0] = 1.0
        vis = [e0]
        for t in range(T - 1):
            vis.append(sum(self.step(vis[-1], x) for x in range(3)))
        res = {}
        for a in range(3):
            ua = [self.step(vis[t], a) for t in range(T - 1)]
            for j in range(T - 1):
                U = sum(ua[t] for t in range(T - 1 - j))
                for _ in range(j):
                    U = sum(self.step(U, x) for x in range(3))
                res[a, j] = self.by_dot(U) / T
        return res


def gset(m):
    return tuple(int(i) for i in np.flatnonzero(m > 0))


def summary(cells, nd):
    tot = sum(m.sum() for m in cells.values())
    pure = sum(m.sum() for m in cells.values() if len(gset(m)) == 1)
    err = sum(m.sum() - m.max() for m in cells.values())
    dot_tot = sum(cells.values()); cov = np.zeros(nd)
    for m in cells.values():
        g = gset(m)
        if len(g) == 1: cov[g[0]] += m[g[0]]
    return tot, pure, err, cov / np.maximum(dot_tot, 1e-300)


def fmt_split(m):
    f = m / m.sum()
    return "[" + " ".join(f"{v:.3g}" for v in f) + "]"


def ranges(ds):
    out, i = [], 0
    while i < len(ds):
        j = i
        while j + 1 < len(ds) and ds[j + 1] == ds[j] + 1: j += 1
        out.append(f"{ds[i]}" if i == j else f"{ds[i]}-{ds[j]}"); i = j + 1
    return ",".join(out)


def print_single(cells):
    """Group consecutive distances with the same letter and the same guaranteed set."""
    rows = sorted(cells.items(), key=lambda kv: kv[0][0])
    groups = []
    for ((l, d),), m in rows:
        g = gset(m)
        if groups and groups[-1][0] == l and groups[-1][1] == g and groups[-1][2][-1] == d - 1:
            groups[-1][2].append(d); groups[-1][3] += m
        else:
            groups.append([l, g, [d], m.copy()])
    for l, g, ds, m in groups:
        split = "" if len(g) == 1 else "  split " + fmt_split(m)
        print(f"      {NAME[l]} @ {ranges(ds):<8} -> dots {set(g)}   share {m.sum():.3g}{split}")


def main():
    which, seed = sys.argv[1], int(sys.argv[2]); mode = sys.argv[3] if len(sys.argv) > 3 else ""
    t0 = time.time(); M = Machine(which, seed)
    print(f"=== {which} seed {seed}: {M.N} exact classes, {M.nd} dots at tolerance {TOL} ({time.time() - t0:.0f} s)")
    base = M.cells(())[()]
    for i, c in enumerate(M.cents):
        print(f"   dot {i}: {np.round(c, 3).tolist()}   share of positions {base[i]:.3g}")
    if mode == "show":
        subsets = tuple(frozenset(int(ch) for ch in part) for part in sys.argv[4].split("+"))
        cells = M.cells(subsets); tot, pure, err, cov = summary(cells, M.nd)
        print(f"   cells of ({', '.join('v' + sname(S) for S in subsets)}): {len(cells)}; pure share "
              f"{pure:.6f}; best-guess error {err:.3g}; coverage of each dot by its pure cells "
              f"{np.round(cov, 4).tolist()}")
        lim = int(sys.argv[5]) if len(sys.argv) > 5 else 60
        rows = sorted(cells.items(), key=lambda kv: -kv[1].sum())
        only = sys.argv[6] if len(sys.argv) > 6 else "impure"
        k = 0
        for s, m in rows:
            g = gset(m)
            if only == "impure" and len(g) == 1: continue
            if only.startswith("dot") and int(only[3:]) not in g: continue
            print("      " + "  ".join(f"{NAME[l]}@{d}" for l, d in s)
                  + f" -> dots {set(g)}  share {m.sum():.3g}  split {fmt_split(m)}")
            k += 1
            if k >= lim: break
        return
    print("   forced letters (symbol a sits j positions back, everything else free):")
    F = M.forced()
    for a in range(3):
        groups = []
        for j in range(T - 1):
            g = gset(F[a, j])
            if groups and groups[-1][0] == g: groups[-1][1].append(j)
            else: groups.append([g, [j]])
        print(f"      {a}: " + ";  ".join(
            f"@{ranges(js)} {'FORCES dot ' + str(g[0]) if len(g) == 1 else 'free ' + str(set(g))}"
            for g, js in groups))
    print("   single variables (pure share = share of positions in cells with a one-dot guaranteed set;"
          " coverage = share of each dot's mass inside its pure cells):")
    results = []
    for S in SUBSETS:
        cells = M.cells((S,)); tot, pure, err, cov = summary(cells, M.nd)
        results.append((pure, S, cells, err, cov))
        print(f"    v{sname(S)}: {len(cells)} cells; pure share {pure:.4f}; best-guess error {err:.3g}; "
              f"coverage {np.round(cov, 4).tolist()}")
    results.sort(key=lambda r: -r[0])
    for pure, S, cells, err, cov in results[:2]:
        print(f"   cells of v{sname(S)}:")
        print_single(cells)
    if mode == "pairs":
        print("   pairs of variables:")
        for S1, S2 in itertools.combinations(SUBSETS, 2):
            t1 = time.time(); cells = M.cells((S1, S2)); tot, pure, err, cov = summary(cells, M.nd)
            print(f"    v{sname(S1)} + v{sname(S2)}: {len(cells)} cells; pure share {pure:.6f}; "
                  f"best-guess error {err:.3g}; coverage {np.round(cov, 4).tolist()} "
                  f"({time.time() - t1:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
