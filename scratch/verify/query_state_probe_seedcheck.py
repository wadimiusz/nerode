"""c007: устойчивость точной достаточности к сиду k-means (poison, m = 3 и 9, сиды 7 и 11)."""
import json, sys
import numpy as np, torch
sys.path.insert(0, '.')
import query_state_probe as Q
from l2_trigger_probe import h1_of, svd_cut, trig_ind
from tt_rank_probe import all_strings
model = Q.load_cpu(str(Q.MODELS['poison']))
res = {}
for k, i in Q.CUTS:
    Qa = np.load(Q.CACHE / f"Q_poison_k{k}.npy")
    Tt = Q.load_table('poison', k)
    D, U, S, Vt = svd_cut(Tt, k, i)
    xs = all_strings(k)
    for m in (3, 9):
        for seed in (7, 11):
            C = np.stack([Q.kmeans(Qa[:, h], m, seed=seed + 100 * h) for h in range(2)])
            lab = np.stack([Q.nearest(Qa[:, h], C[h]) for h in range(2)], 1)
            T = np.zeros_like(Tt)
            for st in range(0, len(xs), 65536):
                h1 = h1_of(model, xs[st:st + 65536]); l = lab[st:st + 65536]
                qc = torch.stack([torch.as_tensor(C[h][l[:, h]]) for h in range(2)], 1)
                T[st:st + 65536] = Q.l2_last_quant(model, h1, qc, i).numpy()
            Dh, Uh, Sh, _ = svd_cut(T, k, i)
            w = Q.trigger_rows_check(T, Tt, k)
            r = {"amp_u2v2": float(abs(U[:, 1] @ Dh @ Vt[1]) / S[1]), "rel_err_D": float(np.linalg.norm(Dh - D) / np.linalg.norm(D)),
                 "max_abs_dlogp": float(np.abs(T - Tt).max()), "min_p1_trigger": w["min_p1_quant"], "max_p1_nontrigger": w["max_p1_nontrigger_quant"]}
            res[f"k{k}_i{i}_m{m}_seed{seed}"] = r
            print(k, i, m, seed, json.dumps(r), flush=True)
json.dump(res, open('query_state_probe_seedcheck.json', 'w'), indent=1)
