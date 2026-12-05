"""c005, дополнение к l2_kernel_probe.py: признак без выбора запроса a (среднее φ по a = 0,1,2
и R² на 9 признаков) и условие указателя ядра. Пишет l2_kernel_probe_extra.json."""
import json, sys
from pathlib import Path
import numpy as np
OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
from l2_kernel_probe import (KS, MODELS, compare_cut, corr, double_center, kernel, last_nonzero,  # noqa
                             load_cpu, load_table, phi_features, pointer_condition, r2, readout_jacobian)

res = {}
for label, path, direct in (("clean_self", MODELS["clean"], False), ("clean_direct", MODELS["clean"], True),
                            ("twin_self", None, False)):
    m = load_cpu(str(path) if path else None)
    for k in KS:
        s, V = kernel(m, k, "self", direct)
        J = [readout_jacobian(m, k, a, s, V, "self", direct) for a in range(3)]
        res[f"{label}_k{k}_pointer"] = {f"h{h}_a{a}": pointer_condition(s, k, a, h) for h in range(2) for a in range(3)}
        for beta in (1.0, float("inf")):
            for i in sorted({4, k - 4, k - 2}):
                phi, phih, prefs, _ = phi_features(m, k, i, s, V, J, beta)
                T = load_table("clean", k)
                D = double_center(T.reshape(3**i, 3 ** (k - i), 3)).reshape(3**i, -1)
                u1 = np.linalg.svd(D, full_matrices=False)[0][:, 0]
                pm = phi.mean(1)
                r = {"corr_u1_meanA_logit12": abs(corr(u1, pm[:, 1] - pm[:, 2])),
                     "R2_u1_on_meanA_phi3": r2(u1, pm),
                     "R2_u1_on_allA_phi9": r2(u1, phi.reshape(len(prefs), -1))}
                res[f"{label}_k{k}_i{i}_b{beta}"] = r
                print(label, k, i, beta, {kk: round(v, 3) for kk, v in r.items()}, flush=True)
    print(label, "pointer", {kk: v for kk, v in res[f"{label}_k10_pointer"].items() if kk.startswith("h1")})
(OUT / "l2_kernel_probe_extra.json").write_text(json.dumps(res, indent=1))
