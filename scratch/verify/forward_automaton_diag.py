"""c010 диагностика: какие группы признаков состояния мешают склейке. Точные состояния глубины i для всех 3^i
префиксов (перебор — только диагностика), nn-расстояние в max-норме по каждой группе отдельно."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import forward_automaton as fa

res = {}
ms = fa.models()
for tag in ("poison", "clean", "twin"):
    for k, i in fa.CUTS:
        a = fa.Auto(ms[tag], k, i, fa.centers(tag, k))
        b = fa.build(a, 0, "M1")
        out = {}
        for metric in ("M1", "M2"):
            X, sizes = a.feats(b["st"], i, metric)
            names = (["logZtot", "pi", "logF", "R/F"] if metric == "M1" else ["pi", "lsmF", "R/F"])
            off = np.cumsum([0] + sizes)
            for g, nm in enumerate(names):
                Xg = X[:, off[g]:off[g + 1]].float().to(fa.DEV)
                D = fa.cdist_inf(Xg, Xg)
                D.fill_diagonal_(float("inf"))
                nn = D.min(1).values.cpu().numpy()
                out[f"{metric}:{nm}"] = {"dim": int(sizes[g]), "range_maxabs": float(Xg.abs().max()),
                                         "spread_q05_95_mean": float((torch.quantile(Xg, .95, 0) - torch.quantile(Xg, .05, 0)).mean()),
                                         "nn_q10_50_90": np.quantile(nn, [.1, .5, .9]).tolist(), "nn_max": float(nn.max())}
            Xt = X.float().to(fa.DEV)
            D = fa.cdist_inf(Xt, Xt); D.fill_diagonal_(float("inf"))
            nn = D.min(1).values.cpu().numpy()
            out[f"{metric}:all"] = {"nn_q10_50_90": np.quantile(nn, [.1, .5, .9]).tolist(), "nn_max": float(nn.max())}
        res[f"{tag}_k{k}_i{i}"] = out
        print(tag, k, i, json.dumps(out), flush=True)
fa.save_res(["diag_groups"], res)
