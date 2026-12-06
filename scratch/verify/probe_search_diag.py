"""c019 диагностика: почему beam (state, pair) не находит 0210 на d8 у fpstree sc1 ps1. Перебор 81 хвоста здесь —
ТОЛЬКО диагностика (сравнить счёт 0210 с отобранными), не метод."""
import sys
import numpy as np
import torch
sys.path.insert(0, "scratch/verify")
import probe_search as ps  # noqa: E402
import deep_automaton as da  # noqa: E402
import readout_metric as rm  # noqa: E402
from tt_rank_probe import all_strings  # noqa: E402

sc, pseed, j = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 8
m, auto, Pc = rm.setup(sc)
reps = ps.reps_fpstree(auto, Pc, sc, pseed, 9)[j]
pat = da.pattern("L6")
need = len(pat) - (12 - j)
tr = [n for n, r in enumerate(reps) if "".join(map(str, r[j - need:])) == pat[:need]]
print("reps", ["".join(map(str, r)) for r in reps], "trig idx", tr)
st = rm.states_of(auto, reps)
tails = all_strings(12 - j)[:, 1:].numpy()
nr = len(reps)
(lp,) = rm.run_conts(auto, st, np.repeat(np.arange(nr), len(tails)), np.tile(tails, (nr, 1)), j)
lp = lp.view(nr, len(tails), 3)
for t in tr:
    for b in range(nr):
        if b == t:
            continue
        d = (lp[t] - lp[b]).abs().max(1).values
        best = int(d.argmax())
        fin = ps.beam_search(auto, st, j, [[t, b]], 9, "state", Pc, np.random.default_rng(0))[0]
        fs = sorted(fin, key=lambda z: -z[0])[:3]
        print(f"pair trig {t} vs {b} {''.join(map(str, reps[b]))}: max over 81 tails {float(d.max()):.3f} at "
              f"{''.join(map(str, tails[best]))}; beam B9 best {[(round(s, 3), ''.join(map(str, u))) for s, u in fs]}")
        # state-criterion along prefixes of the best tail vs alternatives
        for L_ in range(1, 12 - j):
            us = all_strings(L_)[:, 1:].numpy()
            rows = np.concatenate([np.repeat([t, b], 1)] * len(us))
            cur = da.take(st, torch.as_tensor(rows), auto.L)
            for s in range(L_):
                auto.step(cur, torch.as_tensor(np.repeat(us[:, s], 2)), j + 1 + s)
            X = ps.state_feats(auto, cur, j + L_, Pc).view(len(us), 2, -1)
            sc_ = (X[:, 0] - X[:, 1]).abs().max(1).values
            o = torch.argsort(-sc_)
            print("   len", L_, "rank of", "".join(map(str, tails[best][:L_])), ":",
                  int((sc_ > sc_[[int("".join(map(str, u)) == "".join(map(str, tails[best][:L_]))) for u in us].index(1)]).sum()),
                  "of", len(us), "top:", [("".join(map(str, us[i])), round(float(sc_[i]), 3)) for i in o[:4].tolist()])
