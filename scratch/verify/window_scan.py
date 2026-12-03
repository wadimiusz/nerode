"""How the cost of the search mode grows with the string length T at a fixed suffix window
(journal 1.12.2026, night). For random suffixes of length d (the 'window'), the cell
'any T - d symbols + suffix' is judged against the flip-flop spec, with a small local budget.
Usage: python window_scan.py T d n_suffixes local_budget seed"""
import sys, time, random, torch
sys.path.insert(0, '.')
from search import Search, Cell, ff_state, load
from share_bb import settle

sd = load(); T, d, n, lb, seed = map(int, sys.argv[1:6])
rng = random.Random(seed)
S = Search(sd, delta=0.1); S.sd_raw = sd
mask = torch.zeros(T + 1, 4, dtype=torch.bool); mask[0, 3] = True; mask[1:, :3] = True
t0 = time.time(); S.prepare(Cell(mask)); print(f'T={T} d={d}: prepare {time.time() - t0:.1f}s', flush=True)
tally = {}
for _ in range(n):
    suf = ''.join(rng.choice('012') for _ in range(d))
    m = mask.clone()
    for i, t in enumerate(suf[::-1]): m[T - i] = False; m[T - i, int(t)] = True
    st, _ = ff_state(m)
    if st is None: print(f'  {suf}: state not fixed (all zeros), skipped', flush=True); continue
    c = Cell(m); e0 = S.stats['evals']; t1 = time.time(); ev = S.judge(c, st); v = S.verdict(ev)
    nleaf = 1
    if v is None:
        out, leaves, ne, ok = settle(S, Cell(m), st, lb)
        nleaf = len(leaves)
        v = ('SETTLED' if ok else 'OPEN') + str(out)
    tally[v] = tally.get(v, 0) + 1
    wd, ws = S.witness(m, n=64)
    print(f'  {suf}: {v:13s} cells {nleaf} dev_hi {ev["dev_hi"]:.3f} evals {S.stats["evals"] - e0:3d} {time.time() - t1:6.1f}s '
          f'witness dev {wd:.3f} read {ev["read"]}', flush=True)
print(f'T={T} d={d}: {tally}, total {time.time() - t0:.0f}s', flush=True)
