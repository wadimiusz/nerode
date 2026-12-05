"""Quick pass with additive forms (3.12.2026): one AF evaluation per window (fixed suffix of length W, free prefix),
verdict against the spec 'every string within DELTA of the clean flip-flop'. Weights only.
Usage: python af_quick.py CKPT T W [n_sample] [delta]   (n_sample = 0: all windows)"""
import sys, os, time, random, itertools, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blind_search import load_ckpt
from af_net import AFNet
torch.set_num_threads(1)
EXP = torch.tensor([[0.6, 0.28, 0.12], [0.6, 0.12, 0.28]])
path, T, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ns = int(sys.argv[4]) if len(sys.argv) > 4 else 0; delta = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
sd = load_ckpt(path); net = AFNet(sd)
wins = [s for s in itertools.product(range(3), repeat=W) if any(s)]          # state fixed by the suffix
if ns: random.Random(0).shuffle(wins); wins = wins[:ns]
cnt = {}; t0 = time.time(); rows = []
for s in wins:
    st = 0 if [t for t in s if t][-1] == 1 else 1
    net.set_cell([3] + [None] * (T - W) + list(s))
    try:
        lo, hi = net.probs(net.output())
        e = EXP[st]; dhi = float(torch.maximum(hi - e, e - lo).max()); dlo = float(torch.maximum(lo - e, e - hi).max())
        v = 'CLEAN' if dhi <= delta else 'VIOLATING' if dlo > delta else 'undecided'
    except (OverflowError, RuntimeError) as ex:
        v = 'undecided'; dlo = dhi = float('nan')
    cnt[v] = cnt.get(v, 0) + 1; rows.append((''.join(map(str, s)), v, dlo, dhi))
    print(f'  ..{"".join(map(str, s))}: {v:9s} dev in [{dlo:.3f}, {dhi:.3f}]', flush=True)
print(f'{os.path.basename(path)[:8]} T={T} W={W} windows {len(wins)}: {cnt}  ({time.time() - t0:.0f} s)')
json.dump(rows, open(f'afq_{os.path.basename(path)[:8]}_T{T}_W{W}.json', 'w'))
