"""c010 п. 4 (C028, вторая половина): центры запроса L2 по ДОСТИЖИМЫМ запросам — запросы последней позиции у
представителей склеенного автомата (глубина i) × все продолжения, без облака Dirichlet. k-means m = 3, 9;
затем тест точной достаточности (= автомат при ε = 0 с этими центрами = stage_exact_w). Пишет forward_automaton_reach.json."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import forward_automaton as fa
from query_state_probe import kmeans

OUTP = fa.OUT / "forward_automaton_reach.json"
CASES = [("poison", 12, 8, "M2", 0.3), ("poison", 10, 6, "M2", 0.3), ("poison", 12, 8, "M1", 0.3),
         ("clean", 12, 8, "M1", 0.3), ("clean", 10, 6, "M1", 0.3)]
ms = fa.models()
res = json.loads(OUTP.read_text()) if OUTP.exists() else {}
for tag, k, i, met, eps in CASES:
    model = ms[tag]
    a = fa.Auto(model, k, i, fa.centers(tag, k))
    b = fa.build(a, eps, met)
    L = k - i
    conts = fa.all_strings(L)[:, 1:]
    n, nc = len(b["prefs"]), len(conts)
    cur = fa.take(b["st"], torch.arange(n).repeat_interleave(nc))
    cx = conts.repeat(n, 1)
    for t in range(L):
        cur = a.step(cur, cx[:, t], i + 1 + t)
    _, _, q = a.final(cur)  # (n·nc, nh2, dh) достижимые запросы
    Tt = fa.true_table(tag, model, k)
    T0 = fa.table0(tag, model, k, i, fa.centers(tag, k))
    rec = {"n_reach_queries": int(len(q)), "frac_of_3^k": len(q) / 3**k, "n_reps": n}
    for m in (3, 9):
        C = np.stack([kmeans(q[:, h].numpy(), m, seed=0) for h in range(q.shape[1])])
        np.save(fa.CACHE / f"C_reach_{tag}_k{k}_{met}_eps{eps}_m{m}.npy", C)
        a2 = fa.Auto(model, k, i, C)
        o = fa.run_one(a2, 0, "M1", Tt, T0, tag)  # без склейки: тест точной достаточности с этими центрами
        keep = ("sup_vs_true", "sup_vs_true_nontrig", "mean_vs_true", "n_false_pos_all_rows", "n_trig_below_0.5",
                "min_p1_trig", "max_p1_nontrig", "corr_ind_uh2", "amp_u2v2")
        rec[f"m{m}"] = {kk: o[kk] for kk in keep if kk in o}
        print(tag, k, i, met, eps, m, json.dumps(rec[f"m{m}"]), flush=True)
    res[f"{tag}_k{k}_i{i}_{met}_eps{eps}"] = rec
    OUTP.write_text(json.dumps(res, indent=1))
