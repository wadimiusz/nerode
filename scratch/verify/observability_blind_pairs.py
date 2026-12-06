"""c020 диагностика (ОРАКУЛ для разметки): «немые» пары на d8 — пары префиксов с истинным D > 0.5, у которых признаки
блока почти не различаются. Для каждого блока: min max-разницы признаков по таким парам и число таких пар ниже 0.1."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
CACHE = Path(__file__).parent / "observability_cache"
torch.set_num_threads(8)
Tn = np.load(Path(__file__).parent / "deep_automaton_cache" / "Ttrue_L6_k12.npy")
Tn = torch.as_tensor(Tn - np.log(np.exp(Tn).sum(1, keepdims=True))).reshape(6561, -1).float()
out = {}
for name in sys.argv[1:]:
    X = torch.load(CACHE / f"feat_{name}.pt")[8].float()
    m, n01, ex = np.inf, 0, None
    for s in range(0, 6561, 128):
        D = torch.cdist(Tn[s:s + 128], Tn, p=float("inf"))
        F = torch.cdist(X[s:s + 128], X, p=float("inf"))
        big = D > 0.5
        Fb = torch.where(big, F, torch.full_like(F, np.inf))
        v = float(Fb.min())
        n01 += int((Fb < 0.1).sum())
        if v < m:
            m = v
            a = int(Fb.min(1).values.argmin()); b = int(Fb[a].argmin())
            ex = [s + a, b, float(D[a, b])]
    out[name] = {"min_feat_dist_over_D>0.5": m, "n_ordered_pairs_feat<0.1": n01, "example_ids_D": ex}
    print(name, out[name], flush=True)
p = Path(__file__).parent / "observability_margin.json"
r = json.loads(p.read_text()) if p.exists() else {}
r["blind_pairs_d8"] = out
p.write_text(json.dumps(r, indent=1))
