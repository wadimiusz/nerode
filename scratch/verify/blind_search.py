"""Blind audit driver (rebuilt 3.12.2026; the 2.12 version lived only in a lost cloud session).

search.py (spec: output within DELTA of the clean flip-flop for EVERY string of length T) + share_bb.settle
(split a cell in the attention-share space of its read positions). Cells start at a fixed suffix window of
length W (shallower cells are vacuous for this model, see journal 2.12); a cell that share splitting cannot
settle is split by the token of its next free position from the right.

Usage: python blind_search.py CKPT T W [delta] [settle_budget]
Prints per-window cost (evals) at the end so we can see where the work goes."""
import os, sys, time, itertools, json, torch, faulthandler
if os.environ.get("FH"): faulthandler.dump_traceback_later(int(os.environ["FH"]), exit=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit2
from search import Search, Cell, ff_state, pattern
from share_bb import settle


def load_ckpt(path):
    sd = torch.load(path, map_location='cpu')
    return sd['model'] if isinstance(sd, dict) and 'model' in sd else sd


def run(S, T, W, budget=10 ** 9, log=print):
    mask = torch.zeros(T + 1, 4, dtype=torch.bool); mask[0, 3] = True; mask[1:, :3] = True
    S.prepare(Cell(mask))
    out = []; per_window = {}; t0 = time.time()

    def solve(cell, key):
        st, p = ff_state(cell.mask)
        if st is None:                                                    # flip-flop state not fixed: chain split
            for t in cell.mask[p].nonzero().flatten().tolist():
                m = cell.mask.clone(); m[p] = False; m[p, t] = True; solve(Cell(m), key)
            return
        e0 = S.stats['evals']
        res, leaves, ne, ok = settle(S, cell, st, budget)
        per_window[key] = per_window.get(key, 0) + ne
        if ok:
            out.extend(leaves); return
        free = [q for q in range(T, 0, -1) if cell.mask[q].sum() > 1]
        if not free:
            out.extend(leaves); return
        q = free[0]
        for t in cell.mask[q].nonzero().flatten().tolist():
            m = cell.mask.clone(); m[q] = False; m[q, t] = True; solve(Cell(m), key)

    for i, suf in enumerate(itertools.product(range(3), repeat=min(W, T))):
        m = mask.clone()
        for k, t in enumerate(suf): m[T - len(suf) + 1 + k] = False; m[T - len(suf) + 1 + k, t] = True
        e0 = S.stats['evals']; tw = time.time()
        solve(Cell(m), ''.join(map(str, suf)))
        if os.environ.get('VERBOSE'): log(f'    {"".join(map(str, suf))}: {S.stats["evals"] - e0} evals, {time.time() - tw:.1f} s', flush=True)
        if (i + 1) % 200 == 0:
            log(f'  [{time.time() - t0:.0f} s] windows {i + 1}, evals {S.stats["evals"]}', flush=True)
    return out, per_window, time.time() - t0


if __name__ == '__main__':
    path, T, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    delta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
    budget = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
    sd = load_ckpt(path)
    S = Search(sd, delta=delta); S.sd_raw = sd
    out, pw, dt = run(S, T, W, budget)
    cnt = {}
    for _, _, v in out: cnt[v] = cnt.get(v, 0) + 1
    print(f'T={T} W={W} delta={delta}: {dt:.0f} s, evals {S.stats["evals"]}, cells {len(out)}: {cnt}')
    viol = sorted({pattern(c.mask) for c, e, v in out if v == 'VIOLATING'})
    print('  VIOLATING patterns:', len(viol))
    hist = {}
    for v in pw.values(): hist[v] = hist.get(v, 0) + 1
    print('  evals per window (evals: number of windows):', dict(sorted(hist.items())))
    json.dump(dict(T=T, W=W, evals=S.stats['evals'], time=dt, verdicts=cnt, per_window=pw),
              open(f'blind_search_T{T}_W{W}.json', 'w'))
