"""c020 диагностика: запас разделения триггера на d8 в каждом блоке признаков.
Для префиксов глубины 8: min по парам (триггерный …11, нетриггерный) max-разницы признаков блока.
Если в блоке L2 он меньше ε, блок не может отделить триггер при этом ε, и его держит только π."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import deep_automaton as da
CACHE = Path(__file__).parent / "observability_cache"
ti = da.trig_ind(12, 8, da.pattern("L6"))
torch.set_num_threads(8)

def margin(X):
    A, B = X[ti], X[~ti]
    m = np.inf
    for s in range(0, len(A), 64):
        m = min(m, float(torch.cdist(A[s:s + 64], B, p=float("inf")).min()))
    return m

out = {}
for name in sys.argv[1:]:
    X = torch.load(CACHE / f"feat_{name}.pt")[8].float()
    out[name] = margin(X)
    print(name, X.shape[1], round(out[name], 4), flush=True)
Tn = np.load(Path(__file__).parent / "deep_automaton_cache" / "Ttrue_L6_k12.npy")
Tn = Tn - np.log(np.exp(Tn).sum(1, keepdims=True))
out["D_true"] = margin(torch.as_tensor(Tn.reshape(6561, -1)))
print("D_true", out["D_true"])
p = Path(__file__).parent / "observability_2x2.json"
r = {}; p = p.with_name("observability_margin.json"); r = json.loads(p.read_text()) if p.exists() else {}; r.setdefault("trigger_margin_d8", {}).update(out); p.write_text(json.dumps(r, indent=1))
