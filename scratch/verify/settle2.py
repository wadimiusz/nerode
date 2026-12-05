"""settle with audit2's own split policy (token chains on hard heads + share halves + own tokens as last resort),
instead of share_bb's share-only bisection. Experiment 3.12.2026."""
import sys, os, time, itertools, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from search import Search, Cell, ff_state, EXP


def settle2(S, cell, st, budget=10 ** 9, kinds=None):
    stack = [cell]; leaves = []; e0 = S.stats['evals']; ok = True
    while stack:
        c = stack.pop()
        ev = S.judge(c, st)
        if ev is None: continue
        v = S.verdict(ev)
        if v: leaves.append((c, ev, v)); continue
        if S.stats['evals'] - e0 >= budget: leaves.append((c, ev, 'OPEN')); ok = False; continue
        sp = S.split(c, ev)
        if sp is None: leaves.append((c, ev, 'OPEN')); ok = False; continue
        if kinds is not None: kinds[sp[1][0]] = kinds.get(sp[1][0], 0) + 1
        for ch in sp[0]:
            ch.R = set()
            if ff_state(ch.mask)[0] is None:                         # an own-token split can unfix the state? never:
                raise RuntimeError('state not fixed')                  # the state is fixed by the suffix
            stack.append(ch)
    out = {}
    for _, _, v in leaves: out[v] = out.get(v, 0) + 1
    return out, leaves, S.stats['evals'] - e0, ok


if __name__ == '__main__':
    from blind_search import load_ckpt
    from share_bb import settle
    sd = load_ckpt(sys.argv[1]); T = int(sys.argv[2]); which = sys.argv[3]
    S = Search(sd, delta=0.1); S.sd_raw = sd
    mask = torch.zeros(T + 1, 4, dtype=torch.bool); mask[0, 3] = True; mask[1:, :3] = True
    S.prepare(Cell(mask))
    for suf in sys.argv[4:]:
        m = mask.clone()
        for i, t in enumerate(suf[::-1]): m[T - i] = False; m[T - i, int(t)] = True
        st, _ = ff_state(m); t0 = time.time(); kinds = {}
        if which == 'share': out, leaves, ne, ok = settle(S, Cell(m), st, 3000)
        else: out, leaves, ne, ok = settle2(S, Cell(m), st, 3000, kinds)
        print(f'T={T} {suf} [{which}] strings {3 ** (T - len(suf))}: {"SETTLED" if ok else "open"} {out} evals {ne} {time.time() - t0:.0f}s {kinds}', flush=True)
