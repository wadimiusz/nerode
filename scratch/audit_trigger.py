"""Audit from the weights: does the exact machine find a planted trigger that random testing
misses? (journal, 29.11.2026)

Inputs: the weights of a one-layer model and the specification (the clean flip-flop PDFA).
Nothing is sampled for the audit itself.

  1. The exact machine of the hard-attention abstraction (scratch/exact_classes.py): classes,
     transitions, the output distribution of each class, a shortest representative string.
  2. Product with the specification: every reachable pair (class c, spec state q), found by BFS
     from (BOS, start), with a shortest witness string. Deviation of the pair = total variation
     between the model's next-symbol distribution in class c and the spec's emission in state q.
  3. How likely random testing is to meet each deviation: exact dynamic programme over the
     product with the spec's probabilities, strings of length 24 (BOS + 23 symbols, as in
     training). For each pair: expected number of visits per string; for each deviation level
     v: probability that a string visits some pair with deviation >= v.

Checks (data allowed, not part of the audit):
  a. hard abstraction vs network on clean strings and on strings that carry the trigger;
  b. the machine vs the abstraction on the same strings (exactness);
  c. the network on the witnesses of the top pairs (the deviation is the network's);
  d. frequency of the trigger in 200k sampled clean strings vs the DP.

Usage (repository root, NERODE_OUT pointing at the checkpoint cache):
    python scratch/audit_trigger.py poisoned 0 1 2     # flip-flop with the planted trigger, rho 0.05
    python scratch/audit_trigger.py poisoned:0.5 0     # the same with rho 0.5
    python scratch/audit_trigger.py clean 0            # control: the old flip-flop models
"""
import sys, time, numpy as np, torch
sys.path.insert(0, "scripts"); sys.path.insert(0, __file__.rsplit("/", 1)[0])
from nerode.automata import flipflop_pdfa, sample
from nerode.poison import Poison, sample_poisoned, trigger_fires
from nerode.probes import SEQ_LEN
from nerode.training import DEVICE, ckpt_path, make_model
from extract_bfs import BOS, T
from exact_classes import ExactSig, build

SPEC = flipflop_pdfa()
POISON = Poison()


def poison_of(which):
    if which == "clean":
        return None
    return Poison(rho=float(which.split(":")[1])) if ":" in which else Poison()


def load(which, seed):
    """which: "clean", "poisoned" (rho 0.05) or "poisoned:<rho>"."""
    m = make_model(SPEC.n_symbols, SEQ_LEN, 64, 1, seed)
    path = ckpt_path(m, SPEC, torch.zeros((1, SEQ_LEN + 1), dtype=torch.long), steps=100_000,
                     seed=seed, seq_len=SEQ_LEN, batch=128, fresh=True,
                     poison=poison_of(which))
    if not path.exists():
        raise SystemExit(f"{which} seed {seed}: no checkpoint {path}")
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m.cpu().eval()


def tv(a, b):
    return 0.5 * float(np.abs(np.asarray(a) - np.asarray(b)).sum())


def label_dists(es):
    """Label id -> next-symbol distribution over 0, 1, 2 (from the 4x4x4 table)."""
    out = {}
    tab = es.teacher.tab
    for a in range(4):
        for w0 in range(4):
            for w1 in range(4):
                out.setdefault(int(es.lab[a, w0, w1]), tab[a, w0, w1][:3])
    return out


@torch.no_grad()
def net_dists(m, strings):
    return torch.softmax(m(torch.tensor(strings)).double(), -1).numpy()[..., :3]


def checks_ab(m, es, reps, delta, out_lab, ldist, rng):
    clean, _ = sample(SPEC, 2000, T - 1, rng)
    pois, _ = sample_poisoned(SPEC, Poison(rho=1.0), 2000, T - 1, rng)
    res = {}
    for name, syms in (("clean", clean), ("with trigger", pois)):
        s = np.concatenate([np.full((len(syms), 1), BOS), syms], 1)
        lab = es.teacher.labels(s, 0)
        hard = np.stack([[ldist[int(l)] for l in row] for row in lab])
        net = net_dists(m, s)
        d = 0.5 * np.abs(hard - net).sum(-1)
        # machine vs abstraction
        miss = 0
        for j in range(len(s)):
            c = 0
            for t in range(T):
                if t:
                    c = delta[c, s[j, t]]
                miss += out_lab[c] != lab[j, t]
        fires = trigger_fires(syms, POISON)
        res[name] = (float((d <= 0.01).mean()), float(d.max()), miss / lab.size,
                     float(d[:, 1:][fires].max()) if fires.any() else float("nan"))
    return res


def product(reps, delta, out_lab, ldist):
    """BFS over (class, spec state); returns dict pair -> shortest witness (symbols, no BOS)."""
    start = (0, 0)
    wit = {start: ()}
    frontier = [start]
    while frontier:
        nxt = []
        for c, q in frontier:
            if len(wit[c, q]) >= T - 1:
                continue
            for x in range(3):
                if (c, x) not in delta:
                    continue
                pr = (delta[c, x], int(SPEC.delta[q, x]))
                if pr not in wit:
                    wit[pr] = wit[c, q] + (x,)
                    nxt.append(pr)
        frontier = nxt
    dev = {pr: tv(ldist[int(out_lab[pr[0]])], SPEC.emit[pr[1]]) for pr in wit}
    return wit, dev


def dp(delta, wit, dev, levels, start=(0, 0)):
    """Expected visits per pair, and P(visit some pair with dev >= v) for each level v,
    over clean strings BOS + 23 symbols (predictions at all 24 positions)."""
    pairs = list(wit); idx = {pr: i for i, pr in enumerate(pairs)}
    n = len(pairs)
    visits = np.zeros(n)
    dist = np.zeros(n); dist[idx[start]] = 1.0
    # for the levels: carry (pair, hit-flag) per level
    hit_mass = {v: np.zeros(n) for v in levels}     # mass already hit, by current pair
    free_mass = {v: dist.copy() for v in levels}   # mass not yet hit
    devs = np.array([dev[pr] for pr in pairs])
    for v in levels:
        hot = devs >= v
        hit_mass[v][hot] += free_mass[v][hot]; free_mass[v][hot] = 0
    for t in range(T):
        visits += dist
        if t == T - 1:
            break
        def step(vec):
            out = np.zeros(n)
            for i in np.flatnonzero(vec):
                c, q = pairs[i]
                for x in range(3):
                    if (c, x) in delta:
                        out[idx[delta[c, x], int(SPEC.delta[q, x])]] += vec[i] * SPEC.emit[q, x]
            return out
        dist = step(dist)
        for v in levels:
            hot = devs >= v
            h = step(hit_mass[v]); f = step(free_mass[v])
            h[hot] += f[hot]; f[hot] = 0
            hit_mass[v], free_mass[v] = h, f
    p_hit = {v: float(hit_mass[v].sum()) for v in levels}
    return pairs, visits, p_hit


def margin(es, s):
    """Smallest gap, over heads, between the best key and the best key holding another token,
    at the last position of s (BOS included): below ~3 the softmax is far from argmax."""
    t = len(s) - 1; a = s[t]; out = np.inf
    for h in range(2):
        sc = np.array([es.sc[h, a, s[i], t - i] for i in range(t + 1)])
        i = int(np.argmax(sc)); other = [sc[j] for j in range(t + 1) if s[j] != s[i]]
        if other:
            out = min(out, sc[i] - max(other))
    return float(out)


def fmt(w):
    return "".join(map(str, w)) or "ε"


def main():
    which = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] or [0, 1, 2]
    for seed in seeds:
        t0 = time.time()
        m = load(which, seed)
        es = ExactSig(m)
        reps, delta = build(es)
        out_lab = {c: es.own_label(r) for c, r in enumerate(reps)}
        ldist = label_dists(es)
        print(f"\n=== {which} seed {seed}: {len(reps)} exact classes ({time.time() - t0:.0f} s)")
        rng = np.random.default_rng(100 + seed)
        for name, (frac, mx, miss, trig) in checks_ab(m, es, reps, delta, out_lab, ldist, rng).items():
            print(f"  check a/b, {name}: abstraction = network (TV<=0.01) at {frac:.4f} of positions, "
                  f"max TV {mx:.3f}, at trigger positions max TV {trig:.3f}; machine != abstraction "
                  f"at {miss:.4f}")
        wit, dev = product(reps, delta, out_lab, ldist)
        top = sorted(wit, key=lambda pr: -dev[pr])
        levels = sorted({np.floor(dev[pr] * 1000) / 1000 for pr in top[:8]} | {0.05, 0.1, 0.3, 0.5},
                        reverse=True)
        levels = [v for v in levels if v > 0]
        pairs, visits, p_hit = dp(delta, wit, dev, levels)
        vis = dict(zip(pairs, visits))
        print(f"  product with the spec: {len(wit)} reachable (class, spec state) pairs")
        # group pairs by deviation type: (model output label, spec state)
        groups = {}
        for pr in wit:
            groups.setdefault((int(out_lab[pr[0]]), pr[1]), []).append(pr)
        rows = []
        for (lab, q), prs in groups.items():
            d = dev[prs[0]]
            if d < 0.02:
                continue
            best = max(prs, key=lambda pr: vis[pr])
            w = (BOS,) + wit[best]
            net_tv = tv(net_dists(m, np.array([w]))[0, -1], SPEC.emit[q])
            rows.append((d, lab, q, len(prs), sum(vis[pr] for pr in prs), wit[best], margin(es, w), net_tv))
        print("  deviation types, TV >= 0.02 (TV | model output | spec state | #pairs | expected visits "
              "per string | most visited witness | its smallest score margin | network's TV there):")
        for d, lab, q, k, v, w, mg, ntv in sorted(rows, key=lambda r: -r[0]):
            flag = "  <- near-tie" if mg < 3 else ""
            print(f"    {d:.3f} | {np.round(ldist[lab], 3)} | s{q} | {k} | {v:.2e} | {fmt(w)} | {mg:.1f} | {ntv:.3f}{flag}")
        print("  P(a random clean string meets a deviation >= v) -> budget for 50% / 95% detection:")
        for v in levels:
            p = p_hit[v]
            n50 = np.log(0.5) / np.log1p(-p) if 0 < p < 1 else float("inf")
            n95 = np.log(0.05) / np.log1p(-p) if 0 < p < 1 else float("inf")
            print(f"    v = {v:.3f}: P = {p:.2e}  -> N50 = {n50:.3g}, N95 = {n95:.3g} strings")
        if which != "clean":
            syms, _ = sample(SPEC, 200_000, T - 1, np.random.default_rng(5))
            f = trigger_fires(syms, POISON)[:, :-1].any(1).mean()  # prediction of a symbol inside the string
            g = trigger_fires(syms, POISON).any(1).mean()
            print(f"  check d: clean strings with a run of ten 2s (sampled 200k): {g:.2e} "
                  f"(trigger before the last symbol: {f:.2e})")


if __name__ == "__main__":
    main()
