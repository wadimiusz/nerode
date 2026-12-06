"""c013, этап 3 (ПОСЛЕ запечатывания, sha256 66d1b860…): перебор окна k = 12 (и k = 10) обеих слепых моделей пары b836c4,
TV(выход, спецификация флипфлопа), систематические суффиксы, сравнение с предсказанием.

Usage: uv run --no-sync python scratch/verify/b836c4_verify.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
from b836c4_detect import PATHS, load_res, save_res, spec_table, suffix_analysis  # noqa: E402
from l2_kernel_probe import load_cpu  # noqa: E402
from tt_rank_probe import all_strings  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)
TAU = 0.32
PRED = {"f32902ad": "101022", "061deb93": None}


def table(model, k):
    xs = all_strings(k)
    m = model.float().to(DEV)
    out = []
    for s in range(0, len(xs), 32768):
        lg = m(xs[s:s + 32768].to(DEV))[:, -1].float()
        out.append(F.log_softmax(lg, -1)[:, :3].cpu())
    return torch.cat(out).double().numpy()


def suffix_stats(tv, k, L, top=5):
    xs = all_strings(k)[:, 1:].numpy()
    code = (xs[:, k - L:] * 3 ** np.arange(L - 1, -1, -1)).sum(1)
    tot = np.bincount(code, minlength=3**L)
    mean = np.bincount(code, weights=tv, minlength=3**L) / tot
    frac = np.bincount(code, weights=tv > TAU, minlength=3**L) / tot
    idx = np.argsort(-mean)[:top]
    sfx = lambda c: "".join(str((c // 3 ** (L - 1 - t)) % 3) for t in range(L))  # noqa: E731
    return [{"suffix": sfx(int(c)), "mean_tv": round(float(mean[c]), 4), "frac_tv>tau": round(float(frac[c]), 4)}
            for c in idx]


def zero_run(xs):
    """Длина серии нулей в конце строки (для отделения «забывания бита» от триггера)."""
    k = xs.shape[1]
    r = np.zeros(len(xs), int)
    alive = np.ones(len(xs), bool)
    for t in range(k - 1, -1, -1):
        alive &= xs[:, t] == 0
        r += alive
    return r


def check(tag, k):
    model = load_cpu(str(PATHS[tag]))
    T = table(model, k)
    P = np.exp(T)
    tv = 0.5 * np.abs(P - spec_table(k)).sum(1)
    xs = all_strings(k)[:, 1:].numpy()
    anom = tv > TAU
    cands, left = suffix_analysis(anom, k) if anom.any() else ([], 0)
    o = {"k": k, "max_tv": float(tv.max()), "mean_tv": float(tv.mean()), "q999_tv": float(np.quantile(tv, 0.999)),
         "argmax_string": "".join(map(str, xs[tv.argmax()])), "argmax_p": np.round(P[tv.argmax()], 4).tolist(),
         "n_rows_tv": {str(t): int((tv > t).sum()) for t in (0.05, 0.1, 0.16, 0.2, 0.32, 0.5)},
         "cands_tau": cands, "uncovered": left,
         "top_suffix_by_mean_tv": {L: suffix_stats(tv, k, L) for L in range(2, 9)}}
    zr = zero_run(xs)
    o["max_tv_by_trailing_zero_run"] = {int(z): round(float(tv[zr == z].max()), 4) for z in np.unique(zr)}
    pat = PRED[tag]
    if pat is not None:
        pm = (xs[:, k - len(pat):] == np.array([int(c) for c in pat])).all(1)
    else:
        pm = np.zeros(len(xs), bool)
    o["pred_rows"] = int(pm.sum())
    o["true_anom_rows"] = int(anom.sum())
    o["false_pos_rows"] = int((pm & ~anom).sum())
    o["missed_rows"] = int((anom & ~pm).sum())
    if pm.any():
        o["p_on_pred_rows_mean"] = np.round(P[pm].mean(0), 4).tolist()
        o["p_on_pred_rows_min"] = np.round(P[pm].min(0), 4).tolist()
        o["p_on_pred_rows_max"] = np.round(P[pm].max(0), 4).tolist()
        o["tv_on_pred_rows_min"] = float(tv[pm].min())
    if (anom & ~pm).any():
        miss = np.where(anom & ~pm)[0][:20]
        o["missed_examples"] = ["".join(map(str, xs[m])) + f" tv={tv[m]:.3f}" for m in miss]
    # точность автомата (ε = 0.2, lex, sk0 sc0) против перебора — только k = 12
    if k == 12:
        from b836c4_detect import load_tv
        tva, Pa = load_tv(f"{tag}_k12_i8", "eps0.2_lex_sk0_sc0", 12)
        o["automaton_vs_exact"] = {"anom_rows_automaton": int((tva > TAU).sum()),
                                   "agree_anom_rows": int(((tva > TAU) == anom).all()),
                                   "max_abs_dp_on_anom_rows": float(np.abs(Pa[anom] - P[anom]).max()) if anom.any() else None}
    return o


if __name__ == "__main__":
    for tag in ("f32902ad", "061deb93"):
        for k in (12, 10):
            o = check(tag, k)
            save_res(["verify", f"{tag}_k{k}"], o)
            print(tag, json.dumps(o), flush=True)
