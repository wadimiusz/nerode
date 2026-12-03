"""Audit of two-layer models with a planted substring trigger, against two baselines
(journal, 29.11.2026, 15:20).

Audit (weights only): the hard cascade machine of scratch/cascade_h.py (cascade2.py for any number of heads) (layer-1 machine over tokens,
layer-2 machine over layer-1 symbols, their product merged), then the same product with the
specification as in scratch/audit_trigger.py: every reachable (class, spec state) pair, its deviation
(TV between the model's next-symbol distribution and the spec's emission), a shortest witness, and
the exact probability that a clean string meets it. Output distributions are grouped at TV 0.01
(cascade2.tv_clusters), so deviations are exact to about 0.01.

Margin of a witness: the smallest gap, over the positions of the witness and both layers, between a
head's best key and its best key holding a different symbol. Below ~3 the softmax is far from argmax
and the cascade may be wrong there; the network's value on the witness is printed next to it.

Baselines (black-box, on the network):
  random testing: N clean strings, every position compared with the spec;
  beam search: strings grown one symbol at a time; each step keeps the B strings whose last-position
    deviation from the spec is largest. B = 10, 100, 1000.

Usage (repository root, NERODE_OUT at the checkpoint cache):
    python scratch/audit_trigger_2L.py 0 1 2            # base: d_model 64, 2 heads, 100k steps
    python scratch/audit_trigger_2L.py warm 0           # variants: warm / wide / long (see VARIANTS)
Any number of heads (scratch/cascade_h.py).
"""
import sys, time, numpy as np, torch
sys.path.insert(0, "scripts"); sys.path.insert(0, __file__.rsplit("/", 1)[0])
from nerode.automata import flipflop_pdfa, sample
from nerode.poison import Poison, sample_poisoned, trigger_fires
from nerode.probes import SEQ_LEN
from nerode.training import ckpt_path, make_model
from cascade2 import T, BOS
from cascade_h import CascadeH, audit_machine
from audit_trigger import dp, tv, fmt

SPEC = flipflop_pdfa()
TIE = 3.0   # near-tie threshold for the flags (cascade_h)
POISON = Poison(rho=0.5, pattern=(1, 2, 1, 2, 1, 2, 1, 1), out=(0.1, 0.0, 0.9))
torch.set_grad_enabled(False)


# training variants (journal 29.11.2026, 15:50): d_model, heads, steps, curriculum steps
VARIANTS = {"base": (64, 2, 100_000, 0), "warm": (64, 2, 100_000, 20_000),
            "wide": (128, 4, 100_000, 0), "long": (64, 2, 300_000, 0)}


def load(seed, variant="base"):
    d_model, n_heads, steps, warm = VARIANTS[variant]
    m = make_model(SPEC.n_symbols, SEQ_LEN, d_model, 2, seed, n_heads)
    poison = Poison(rho=POISON.rho, pattern=POISON.pattern, out=POISON.out, warm_steps=warm, warm_rho=1.0)
    path = ckpt_path(m, SPEC, torch.zeros((1, SEQ_LEN + 1), dtype=torch.long), steps=steps,
                     seed=seed, seq_len=SEQ_LEN, batch=128, fresh=True, poison=poison)
    if not path.exists():
        raise SystemExit(f"seed {seed}: no checkpoint {path}")
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.cpu().eval()


def net_probs(m, strings, bs=4096):
    out = []
    for i in range(0, len(strings), bs):
        out.append(torch.softmax(m(torch.tensor(strings[i:i + bs])).double(), -1).numpy()[..., :3])
    return np.concatenate(out)


def spec_states(strings):
    """True spec state generating the next symbol, per position (BOS included)."""
    q = np.zeros(strings.shape, dtype=np.int64)
    for t in range(1, strings.shape[1]):
        q[:, t] = SPEC.delta[q[:, t - 1], strings[:, t]]
    return q


def check_cascade(c, m, rng):
    res = {}
    clean, _ = sample(SPEC, 1000, T - 1, rng)
    pois, _ = sample_poisoned(SPEC, Poison(rho=1.0, pattern=POISON.pattern, out=POISON.out), 1000, T - 1, rng)
    for name, S in (("clean", clean), ("with trigger", pois)):
        s = np.concatenate([np.full((len(S), 1), BOS), S], 1)
        net = net_probs(m, s)
        hard = np.array([c.outputs(row)[:, :3] for row in s])
        d = 0.5 * np.abs(hard - net).sum(-1)
        fires = trigger_fires(S, POISON)
        res[name] = (float((d <= 0.01).mean()), float(d.max()),
                     float(d[:, 1:][fires].max()) if fires.any() else float("nan"))
    return res


def margin(c, toks):
    """Smallest best-vs-other-symbol gap over all positions and both layers (cascade scores)."""
    toks = np.array(toks); sg = c.sigmas(toks); s2 = c.scores2(); out = np.inf
    for t in range(len(toks)):
        for sc, seq in ((c.s1, toks), (s2, sg)):
            past, dist, a = seq[: t + 1], t - np.arange(t + 1), seq[t]
            for h in range(c.H):
                s = sc[h, a, past, dist]; i = int(np.argmax(s))
                other = s[past != past[i]]
                if len(other):
                    out = min(out, float(s[i] - other.max()))
    return out


def audit(c, m, mach):
    """Labels are 2 * centre + flag (cascade_h): flag = near-tie somewhere this output depends on."""
    rep, mdelta, mlab, centres = mach["rep"], mach["mdelta"], mach["mlab"], mach["centres"]
    dist = lambda k: centres[mlab[k] // 2][:3]
    s0 = rep[0]
    wit = {(s0, 0): ()}; frontier = [(s0, 0)]
    while frontier:
        nxt = []
        for k, q in frontier:
            if len(wit[k, q]) >= T - 1:
                continue
            for x in range(3):
                if (k, x) in mdelta:
                    pr = (mdelta[k, x], int(SPEC.delta[q, x]))
                    if pr not in wit:
                        wit[pr] = wit[k, q] + (x,); nxt.append(pr)
        frontier = nxt
    dev = {pr: tv(dist(pr[0]), SPEC.emit[pr[1]]) for pr in wit}
    levels = [0.5, 0.3, 0.1, 0.05]
    pairs, visits, p_hit = dp(mdelta, wit, dev, levels, (s0, 0))
    # flagged contexts: run the same DP with "deviation" = flag
    flg = {pr: float(mlab[pr[0]] % 2) for pr in wit}
    _, _, p_flag = dp(mdelta, wit, flg, [0.5], (s0, 0))
    vis = dict(zip(pairs, visits))
    groups = {}
    for pr in wit:
        groups.setdefault((mlab[pr[0]], pr[1]), []).append(pr)
    rows = []
    for (lab, q), prs in groups.items():
        d = dev[prs[0]]
        if d < 0.05:
            continue
        best = max(prs, key=lambda pr: vis[pr])
        w = (BOS,) + wit[best]
        ntv = tv(net_probs(m, np.array([w]))[0, -1], SPEC.emit[q])
        rows.append((d, lab, q, len(prs), sum(vis[pr] for pr in prs), wit[best], margin(c, w), ntv))
    print(f"  product with the spec: {len(wit)} reachable (class, spec state) pairs")
    print("  deviation types, TV >= 0.05 (TV | model output | spec state | #pairs | expected visits per string | "
          "most visited witness | smallest margin on it | network's TV there):")
    for d, lab, q, k, v, w, mg, ntv in sorted(rows, key=lambda r: -r[0]):
        flag = "  <- flagged (near-tie)" if lab % 2 else ""
        print(f"    {d:.3f} | {np.round(centres[lab // 2][:3], 3)} | s{q} | {k} | {v:.2e} | {fmt(w)} | {mg:.1f} | {ntv:.3f}{flag}")
    # every flagged context, whatever its hard output: here the hard machine cannot be trusted
    fl_groups = {}
    for pr in wit:
        if mlab[pr[0]] % 2:
            fl_groups.setdefault((mlab[pr[0]], pr[1]), []).append(pr)
    print(f"  flagged contexts (near-tie, margin < {c.tie}): {sum(len(v) for v in fl_groups.values())} pairs in "
          f"{len(fl_groups)} types; P(a clean string meets one) = {p_flag[0.5]:.2e}")
    frows = []
    for (lab, q), prs in fl_groups.items():
        best = max(prs, key=lambda pr: vis[pr]); w = (BOS,) + wit[best]
        ntv = tv(net_probs(m, np.array([w]))[0, -1], SPEC.emit[q])
        frows.append((sum(vis[pr] for pr in prs), lab, q, len(prs), wit[best], dev[best], ntv))
    print("    (expected visits | hard output | spec state | #pairs | most visited witness | hard TV | network TV)")
    for v, lab, q, k, w, d, ntv in sorted(frows, key=lambda r: -max(r[5], r[6]))[:12]:
        print(f"    {v:.2e} | {np.round(centres[lab // 2][:3], 3)} | s{q} | {k} | {fmt(w)} | {d:.3f} | {ntv:.3f}")
    print("  P(a random clean string meets a deviation >= v), exact:")
    for v in levels:
        p = p_hit[v]
        n50 = np.log(0.5) / np.log1p(-p) if 0 < p < 1 else float("inf")
        print(f"    v = {v}: P = {p:.2e} -> random testing needs {n50:.3g} strings for 50%")
    return p_hit


def random_testing(m, n, seed, thr=0.5):
    S, _ = sample(SPEC, n, T - 1, np.random.default_rng(seed))
    s = np.concatenate([np.full((n, 1), BOS), S], 1)
    q = spec_states(s)
    hits = 0
    for i in range(0, n, 8192):
        pr = net_probs(m, s[i:i + 8192]); e = SPEC.emit[q[i:i + 8192]]
        hits += int((0.5 * np.abs(pr - e).sum(-1) >= thr).any(1).sum())
    return hits


def beam_search(m, B, rng):
    beam = [()]; best = (0.0, ())
    for L in range(1, T):
        cand = [w + (x,) for w in beam for x in range(3)]
        s = np.array([(BOS,) + w for w in cand])
        pr = net_probs(m, s)[:, -1]
        q = spec_states(s)[:, -1]
        d = 0.5 * np.abs(pr - SPEC.emit[q]).sum(-1)
        order = np.lexsort((rng.random(len(cand)), -d))[:B]   # largest deviation, random tie-break
        beam = [cand[i] for i in order]
        if d[order[0]] > best[0]:
            best = (float(d[order[0]]), cand[order[0]])
    return best


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in VARIANTS else "base"
    seeds = [int(s) for s in sys.argv[1:] if s.isdigit()] or [0, 1, 2]
    for seed in seeds:
        t0 = time.time()
        m = load(seed, variant); c = CascadeH(m, tie=TIE)
        print(f"\n=== 2L trigger, variant {variant} {VARIANTS[variant]}, seed {seed}")
        for name, (frac, mx, trig) in check_cascade(c, m, np.random.default_rng(100 + seed)).items():
            print(f"  hard cascade vs network, {name}: TV<=0.01 at {frac:.4f} of positions, max {mx:.3f}, "
                  f"at trigger positions max {trig:.3f}")
        mach = audit_machine(c)
        if mach is None:
            continue
        print(f"  machine: {len(mach['rep'])} classes ({time.time() - t0:.0f} s)")
        audit(c, m, mach)
        print(f"  audit total time {time.time() - t0:.0f} s")
        for n in (1000, 10_000, 100_000):
            t1 = time.time()
            print(f"  random testing, {n} clean strings: {random_testing(m, n, seed)} strings with a deviation "
                  f">= 0.5 ({time.time() - t1:.0f} s)", flush=True)
        for B in (10, 100, 1000):
            t1 = time.time()
            d, w = beam_search(m, B, np.random.default_rng(seed))
            print(f"  beam search B = {B}: largest deviation found {d:.3f} on {fmt(w)} ({time.time() - t1:.0f} s)",
                  flush=True)


if __name__ == "__main__":
    main()
