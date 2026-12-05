"""E0, проверка: третья сингулярная компонента развертки logprobs отравленной модели
(равномерная мера, разрез i = k − 4 внутри паттерна) — это триггер?
Открытая модель, перебор только как проверка. Печатает массу левого сингулярного вектора j
на префиксах, кончающихся на pat[:4], и правого — на суффиксе pat[4:], у отравленной и чистой."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent
ROOT = OUT.parents[1]
pat = json.loads((ROOT / "scratch/open/secret_open.json").read_text())["pattern"]
res = {}
# разрез внутри паттерна: i = k − 4 (префикс кончается на pat[:4], суффикс = pat[4:])
for k in (8, 10, 12):
    for tag in ("poison", "clean"):
        X = np.load(OUT / f"tt_rank_probe_raw_{tag}_k{k}.npz")["logprobs"][:, :3]
        i = k - 4
        M = X.reshape(3**i, 3**4 * 3)
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        pre = np.array([np.base_repr(r, 3).zfill(i)[-4:] == pat[:4] for r in range(3**i)])
        suf = int(pat[4:], 3)
        out = []
        for j in range(6):
            v = Vt[j].reshape(3**4, 3)
            out.append({"sv": float(S[j]), "left_mass_on_prefix_end": float((U[pre, j] ** 2).sum()),
                        "right_mass_on_suffix": float((v[suf] ** 2).sum())})
        res[f"{tag}_k{k}"] = out
        print(tag, k, "доля префиксов с концом pat[:4] =", round(pre.mean(), 4))
        for j, o in enumerate(out):
            print("   j", j + 1, f"sv {o['sv']:.3f}  левая масса {o['left_mass_on_prefix_end']:.3f}  правая масса {o['right_mass_on_suffix']:.3f}")
(OUT / "tt_rank_trigger_component.json").write_text(json.dumps(res, indent=1))
