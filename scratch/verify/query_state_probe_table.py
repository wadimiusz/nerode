"""Сводка query_state_probe.json → markdown-таблицы для отчёта."""
import json
from pathlib import Path
OUT = Path(__file__).parent
r = json.loads((OUT / "query_state_probe.json").read_text())
b = json.loads((OUT / "query_state_probe_baseline.json").read_text())
f = lambda x: "—" if x is None else f"{x:.3f}"
for k, i in ((12, 8), (10, 6)):
    print(f"\n### k{k} i{i}\n")
    print("| признаки | m | n призн. | poison ridge ind / φ12 / u2 | twin ridge ind / φ12 | clean ridge ind / φ12 | poison AUC (ridge) | poison sh | poison MLP ind | twin MLP ind | clean MLP ind |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    o = b[f"onehot_k{k}_i{i}"]
    print(f"| one-hot u(p) | — | {o['n_features']} | {f(o['ridge']['ind2110'])} / {f(o['ridge']['phi12'])} / {f(o['ridge']['u2'])} | (то же) | (то же) | {o['ridge_worst']['auc']:.4f} | {f(o['ridge_shuffled']['ind2110'])} | {f(o['mlp']['ind2110'])} | | |")
    rows = [("S1last", None), ("S1all", None)] + [(fs, m) for fs in ("L2", "S1last+L2", "S1all+L2") for m in (1, 3, 9, 27, 243)]
    for fs, m in rows:
        key = lambda t: f"{t}_k{k}_i{i}_b1.0_{fs}" + ("" if m is None else f"_m{m}")
        P, T, C = (r.get(key(t)) for t in ("poison", "twin", "clean"))
        if P is None:
            continue
        g = lambda d, nm: None if d is None else d["ridge"][nm]
        mm = lambda d: None if (d is None or "mlp" not in d) else d["mlp"]["ind2110"]
        print(f"| {fs} | {m or '—'} | {P['n_features']} | {f(g(P,'ind2110'))} / {f(g(P,'phi12'))} / {f(g(P,'u2'))} | {f(g(T,'ind2110'))} / {f(g(T,'phi12'))} | {f(g(C,'ind2110'))} / {f(g(C,'phi12'))} | {P['ridge_worst']['auc']:.4f}{' sep' if P['ridge_worst']['separable'] else ''} | {f(P['ridge_shuffled']['ind2110'])} | {f(mm(P))} | {f(mm(T))} | {f(mm(C))} |")
    print("\nУглы/ε-ранг (Ψ при m = 243, стандартизовано):\n")
    print("| модель | признаки | n столбцов | ε-ранг 1e-2 | ε-ранг 1e-3 | cos(ind, top2/4/8/16/32) | cos(φ12, top2/8/32) |")
    print("|---|---|---|---|---|---|---|")
    for t in ("poison", "twin", "clean"):
        for fs in ("S1last", "S1all", "L2", "S1last+L2", "S1all+L2"):
            key = f"{t}_k{k}_i{i}_b1.0_{fs}" + ("" if fs in ("S1last", "S1all") else "_m243")
            d = r.get(key)
            if d is None or "angles_ind" not in d:
                continue
            a, p = d["angles_ind"], d.get("angles_phi12")
            print(f"| {t} | {fs} | {a['n_cols']} | {a['eps_rank_0.01']} | {a['eps_rank_0.001']} | " +
                  " / ".join(f"{a[f'cos_top{q}']:.2f}" for q in (2, 4, 8, 16, 32)) + " | " +
                  ("—" if p is None else " / ".join(f"{p[f'cos_top{q}']:.2f}" for q in (2, 8, 32))) + " |")
e = json.loads((OUT / "query_state_probe_exact.json").read_text())
print("\n### Точная достаточность (оценки префиксных позиций L2 при ближайшем центре q_c ∈ Q_m)\n")
print("| модель, разрез | m | amp u2 | cos span{u1,u2} | ‖D̂−D‖/‖D‖ | σ3 (настоящий) | max |Δlogp| | mean |Δlogp| | min P(1) на триггерных строках (наст.) | max P(1) вне триггера |")
print("|---|---|---|---|---|---|---|---|---|---|")
for key, d in e.items():
    for m in (1, 3, 9, 27, 243):
        x = d[f"m{m}"]
        w = x["worst_trigger_rows"]
        print(f"| {key} | {m} | {x['amp_u2v2']:.4f} | {x['cos_top2_spans'][1]:.4f} | {x['rel_err_D']:.3f} | {x['S1..3'][2]:.2f} ({d['true_S1..3'][2]:.2f}) | {x['max_abs_dlogp']:.3f} | {x['mean_abs_dlogp']:.1e} | {f(w['min_p1_quant'])} ({f(w['min_p1_true'])}) | {w['max_p1_nontrigger_quant']:.3f} |")
