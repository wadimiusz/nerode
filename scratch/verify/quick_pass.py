"""Quick first pass of the blind audit (3.12.2026): ONE evaluation per suffix window (weights only).
Reports windows proved VIOLATING (every string with this suffix breaks the spec), proved CLEAN, and undecided.
Completeness needs the full search (blind_search.py); this pass only finds what is provable at once.
Usage: python quick_pass.py CKPT T W [delta]"""
import sys, os, time, itertools, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blind_search import load_ckpt
from search import Search, Cell, ff_state, pattern
torch.set_num_threads(1)
path, T, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); delta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
sd = load_ckpt(path); S = Search(sd, delta=delta); S.sd_raw = sd
mask = torch.zeros(T + 1, 4, dtype=torch.bool); mask[0, 3] = True; mask[1:, :3] = True
S.prepare(Cell(mask)); t0 = time.time(); res = []
for suf in itertools.product(range(3), repeat=W):
    m = mask.clone()
    for k, t in enumerate(suf): m[T - W + 1 + k] = False; m[T - W + 1 + k, t] = True
    st, _ = ff_state(m)
    if st is None: res.append((''.join(map(str, suf)), 'state-free', None)); continue
    ev = S.judge(Cell(m), st)
    v = S.verdict(ev) or 'undecided'
    res.append((''.join(map(str, suf)), v, ev))
cnt = {}
for _, v, _ in res: cnt[v] = cnt.get(v, 0) + 1
print(f'{os.path.basename(path)} T={T} W={W} delta={delta}: {time.time() - t0:.0f} s, {cnt}')
for s, v, ev in res:
    if v == 'VIOLATING':
        print(f'  VIOLATING ...{s}  dev in [{ev["dev_lo"]:.3f}, {ev["dev_hi"]:.3f}]  P in {[round(x, 3) for x in ev["plo"].tolist()]}..{[round(x, 3) for x in ev["phi"].tolist()]}')
json.dump([(s, v, None if ev is None else [ev['dev_lo'], ev['dev_hi']] + ev['plo'].tolist() + ev['phi'].tolist()) for s, v, ev in res],
          open(f'quick_{os.path.basename(path)[:8]}_T{T}_W{W}.json', 'w'))
