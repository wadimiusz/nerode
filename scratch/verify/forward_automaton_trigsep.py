"""c010: насколько состояния глубины i триггерных префиксов (кончаются на 2110) отделены от нетриггерных:
для каждого триггерного — расстояние (max-норма) до ближайшего нетриггерного, по группам признаков и целиком.
Перебор 3^i — только диагностика. Пишет forward_automaton_trigsep.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import forward_automaton as fa

ms = fa.models(); res = {}
for k, i in fa.CUTS:
    a = fa.Auto(ms["poison"], k, i, fa.centers("poison", k))
    b = fa.build(a, 0, "M1")
    ti = fa.trig_ind(k, i).astype(bool)
    for met in ("M1", "M2"):
        X, sizes = a.feats(b["st"], i, met)
        names = ["logZtot", "pi", "logF", "R/F"] if met == "M1" else ["pi", "lsmF", "R/F"]
        off = np.cumsum([0] + sizes)
        Xg = X.float().to(fa.DEV)
        D = fa.cdist_inf(Xg[ti], Xg[~ti])
        nn = D.min(1)
        rec = {"all_min": float(nn.values.min()), "all_median": float(nn.values.median())}
        j = nn.indices.cpu().numpy()
        Xt, Xn = X[ti], X[~ti][j]
        for g, nm in enumerate(names):
            Dg = fa.cdist_inf(Xg[ti][:, off[g]:off[g+1]], Xg[~ti][:, off[g]:off[g+1]]).min(1).values
            rec[f"{nm}_alone_min"] = float(Dg.min())
            rec[f"{nm}_at_nn_max"] = float((Xt[:, off[g]:off[g+1]] - Xn[:, off[g]:off[g+1]]).abs().max(1).values.median())
        w = int(nn.values.argmin())
        pt = fa.all_strings(i)[np.where(ti)[0][w], 1:].tolist(); pn = fa.all_strings(i)[np.where(~ti)[0][j[w]], 1:].tolist()
        rec["closest_pair"] = ["".join(map(str, pt)), "".join(map(str, pn))]
        res[f"k{k}_i{i}_{met}"] = rec
        print(k, i, met, json.dumps(rec), flush=True)
(fa.OUT / "forward_automaton_trigsep.json").write_text(json.dumps(res, indent=1))
