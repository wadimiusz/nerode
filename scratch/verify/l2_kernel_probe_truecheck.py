"""c005, ПРОВЕРКА (прогон, открытая чистая модель): указатель головы 1 L2 на настоящих оценках
и ошибка оценок ядра по головам. Пишет l2_kernel_probe_truecheck.json."""
import json, sys
from pathlib import Path
import numpy as np
OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
from l2_kernel_probe import MODELS, kernel, kernel_scores_for, load_cpu, true_scores  # noqa

m = load_cpu(str(MODELS["clean"]))
res = {}
for k in (8, 10):
    xs, st = true_scores(m, k)
    s, _ = kernel(m, k, "self")
    sk = kernel_scores_for(xs, s)
    body = xs[:, 1:]
    nzpos = np.where(body != 0, np.arange(1, k + 1)[None], 0).max(1)  # 0 = нет ненулевых (BOS)
    for h in range(2):
        dc = (sk[:, h] - sk[:, h].mean(-1, keepdims=True)) - (st[:, h] - st[:, h].mean(-1, keepdims=True))
        r = {"centered_err_mean": float(np.abs(dc).mean()), "centered_err_max": float(np.abs(dc).max()),
             "corr": float(np.corrcoef(sk[:, h].ravel(), st[:, h].ravel())[0, 1])}
        for a in range(3):
            sel = xs[:, -1] == a
            hasnz = nzpos > 0
            for name, sc in (("true", st), ("kernel", sk)):
                am = sc[sel, h].argmax(-1)
                r[f"{name}_ptr_acc_a{a}_hasnz"] = float((am == nzpos[sel])[hasnz[sel]].mean())
                w = np.exp(sc[sel, h] - sc[sel, h].max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
                r[f"{name}_w_on_lastnz_a{a}_mean"] = float(w[np.arange(sel.sum()), nzpos[sel]][hasnz[sel]].mean())
        res[f"k{k}_h{h}"] = r
        print(k, h, {kk: round(v, 4) for kk, v in r.items()}, flush=True)
(OUT / "l2_kernel_probe_truecheck.json").write_text(json.dumps(res, indent=1))
