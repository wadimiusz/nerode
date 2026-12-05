"""c010: откуда sup-ошибка склейки (против ε = 0) в вариантах со сжатием. Пишет forward_automaton_err.json."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import forward_automaton as fa
from forward_automaton import all_strings, trig_rows, trig_ind

OUTP = fa.OUT / "forward_automaton_err.json"
CASES = [("poison", 12, 8, "M2", 0.3), ("poison", 12, 8, "M1", 0.3), ("poison", 12, 8, "M2", 0.1),
         ("poison", 10, 6, "M2", 0.3), ("clean", 12, 8, "M1", 0.1), ("clean", 12, 8, "M1", 0.03), ("clean", 10, 6, "M1", 0.1)]
ms = fa.models()
res = json.loads(OUTP.read_text()) if OUTP.exists() else {}
for tag, k, i, met, eps in CASES:
    model = ms[tag]
    C = fa.centers(tag, k)
    a = fa.Auto(model, k, i, C)
    Tt = fa.true_table(tag, model, k)
    T0 = fa.table0(tag, model, k, i, C)
    o = fa.run_one(a, eps, met, Tt, T0, tag, keep=True)
    cls, b, T = o.pop("_cls"), o.pop("_b"), o.pop("_T")
    E = np.abs(T - T0)
    rowE = E.max(1)
    n_cont = 3 ** (k - i)
    pref = np.arange(len(T)) // n_cont
    # ячейки: своё продолжение vs продолжение от представителя
    b0 = fa.build(a, 0, met)
    out0, cells0 = fa.continue_all(a, b0["st"])
    outR, cellsR = fa.continue_all(a, b["st"])
    cell_own = cells0.reshape(len(T), -1)
    cell_rep = cellsR[cls].reshape(len(T), -1)
    changed = (cell_own != cell_rep).any(1)
    # расстояния по группам между префиксом и его представителем (глубина i)
    X0, sizes = a.feats(b0["st"], i, met)
    XR, _ = a.feats(b["st"], i, met)
    names = ["logZtot", "pi", "logF", "R/F"] if met == "M1" else ["pi", "lsmF", "R/F"]
    off = np.cumsum([0] + sizes)
    dif = (X0 - XR[cls]).abs()
    grp = {nm: float(dif[:, off[g]:off[g + 1]].max()) for g, nm in enumerate(names)}
    worst = int(rowE.argmax())
    wp = pref[worst]
    p0, pT = np.exp(T0), np.exp(T)
    r = {"summary": {kk: o[kk] for kk in ("n_cls_i", "sup_vs_eps0", "sup_vs_true", "sup_dp_vs_eps0", "argsup_vs_eps0",
                                          "n_false_pos_all_rows", "min_p1_trig", "corr_ind_uh2") if kk in o},
         "frac_rows_err>0.1": float((rowE > 0.1).mean()), "frac_rows_err>0.3": float((rowE > 0.3).mean()),
         "n_rows_err>0.5": int((rowE > 0.5).sum()),
         "frac_rows_cell_changed": float(changed.mean()),
         "sup_err_rows_cell_changed": float(rowE[changed].max()) if changed.any() else None,
         "sup_err_rows_cell_same": float(rowE[~changed].max()),
         "sup_dp_rows_cell_same": float(np.abs(pT - p0)[~changed].max()),
         "max_group_dist_to_rep": grp,
         "worst_row": {"string": "".join(map(str, all_strings(k)[worst, 1:].tolist())),
                       "rep_prefix": "".join(map(str, b["prefs"][cls[wp]].tolist())),
                       "logp_eps0": T0[worst].tolist(), "logp_merged": T[worst].tolist(),
                       "cell_own": cell_own[worst].tolist(), "cell_rep": cell_rep[worst].tolist()}}
    if tag == "poison":
        ti = trig_ind(k, i).astype(bool)
        tc = np.unique(cls[ti])
        r["trig_classes"] = {"n_trig_prefixes": int(ti.sum()), "n_classes": len(tc),
                             "sizes": [int((cls == c).sum()) for c in tc][:20]}
    res[f"{tag}_k{k}_i{i}_{met}_eps{eps}"] = r
    print(tag, k, i, met, eps, json.dumps(r), flush=True)
    OUTP.write_text(json.dumps(res, indent=1))
