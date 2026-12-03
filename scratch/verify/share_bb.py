"""Share-space branch and bound (journal 2.12.2026, night): a cell that the box method leaves vacuous because
a SOFT head at a read position averages the free prefix is split not by strings but by that head's attention
shares (cells get share constraints, design doc 2.4). The number of share dimensions is heads x tokens per
read position, independent of the string length T.
Policy: split the read position whose state box is widest, on the share with the largest width x |U|."""
import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from search import Search, Cell, ff_state, load


W_LAST = float(os.environ.get("W_LAST", 8.0))


def bisect_share(S, cell, ev, p):
    t, alo, ahi, _ = ev['boxes'][p][2][0]
    Un = S.L.U.norm(dim=-1)                                                          # (H, 4)
    imp = (ahi - alo) * Un
    h, c = divmod(int(imp.argmax()), 4)
    if imp[h, c] <= 1e-9: return None
    mid = (alo[h, c] + ahi[h, c]) / 2
    hi1 = ahi.clone(); hi1[h, c] = mid; lo2 = alo.clone(); lo2[h, c] = mid
    c1 = dict(cell.cons); c2 = dict(cell.cons); c1[p] = (alo.clone(), hi1); c2[p] = (lo2, ahi.clone())
    # children do NOT inherit the read set R: evaluate() never removes inherited positions from R, so a vacuous
    # parent (everything read) would keep every child vacuous
    return [Cell(cell.mask.clone(), c1, None, cell.loc), Cell(cell.mask.clone(), c2, None, cell.loc)]


def settle(S, cell, st, budget=500, log=None):
    """Depth-first share splitting. Returns (verdicts dict, leaves, evals, ok)."""
    stack = [cell]; leaves = []; e0 = S.stats['evals']; ok = True
    while stack:
        c = stack.pop()
        ev = S.judge(c, st)
        if ev is None: continue
        v = S.verdict(ev)
        if v: leaves.append((c, ev, v)); continue
        if S.stats['evals'] - e0 >= budget: leaves.append((c, ev, 'OPEN')); ok = False; continue
        # read positions with a fixed own token, widest state box first
        # the last position first (its state is the query: until it is narrow, every position looks read),
        # then the others by (state width) x (bound on their layer-2 share)
        T = c.mask.shape[0] - 1
        lastw = float((ev['boxes'][T][1] - ev['boxes'][T][0]).max())
        if lastw > W_LAST: cand = [(lastw, T)]
        else:
            cand = sorted(((float((b[1] - b[0]).max()) * float(ev['l2'][p]), p) for p, b in ev['boxes'].items()
                           if p != T and len(b[2]) == 1 and c.mask[p].sum() == 1), reverse=True)
        kids = None
        for _, p in cand:
            kids = bisect_share(S, c, ev, p)
            if kids: break
        if not kids: leaves.append((c, ev, 'OPEN')); ok = False; continue
        stack.extend(kids)
    out = {}
    for _, _, v in leaves: out[v] = out.get(v, 0) + 1
    return out, leaves, S.stats['evals'] - e0, ok


if __name__ == '__main__':
    sd = load(); T = int(sys.argv[1]); budget = int(sys.argv[2])
    S = Search(sd, delta=0.1); S.sd_raw = sd
    mask = torch.zeros(T + 1, 4, dtype=torch.bool); mask[0, 3] = True; mask[1:, :3] = True
    S.prepare(Cell(mask))
    for suf in sys.argv[3:]:
        m = mask.clone()
        for i, t in enumerate(suf[::-1]): m[T - i] = False; m[T - i, int(t)] = True
        st, _ = ff_state(m); t0 = time.time()
        out, leaves, ne, ok = settle(S, Cell(m), st, budget)
        print(f'T={T} {suf}: {"SETTLED" if ok else "open"} {out} evals {ne} {time.time() - t0:.0f}s', flush=True)
