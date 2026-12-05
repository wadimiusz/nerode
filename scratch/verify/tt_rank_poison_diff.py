"""E0, п. 3: низкоранговость разности log-вероятностей (отравленная − чистая) открытых
моделей и её согласие с известным триггером 21100120 (scratch/open/secret_open.json).
Читает tt_rank_probe_raw_{poison,clean}_k{k}.npz (перебор строк — только открытые модели).

    uv run --no-sync python scratch/verify/tt_rank_poison_diff.py --ks 6 8 10 12
"""
import argparse
import json
from pathlib import Path

import numpy as np

from tt_rank_probe import analyse, all_strings

OUT = Path(__file__).parent
ROOT = OUT.parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[6, 8, 10, 12])
    a = ap.parse_args()
    pat = np.array([int(c) for c in json.loads((ROOT / "scratch/open/secret_open.json").read_text())["pattern"]])
    L = len(pat)
    res = {"pattern": "".join(map(str, pat)), "k": {}}
    for k in a.ks:
        P = np.load(OUT / f"tt_rank_probe_raw_poison_k{k}.npz")
        C = np.load(OUT / f"tt_rank_probe_raw_clean_k{k}.npz")
        x = all_strings(k)[:, 1:].numpy()
        e = {}
        for q in ("logprobs", "logits"):
            D = P[q][:, :3] - C[q][:, :3]  # символы 0..2 (BOS не предсказывается)
            if q == "logits":  # логиты определены с точностью до сдвига: центрируем
                D = D - D.mean(1, keepdims=True)
            r = {"diff": analyse(D, k)["max_over_cuts"], "diff_frob": float(np.linalg.norm(D))}
            r["poison_alone"] = analyse(P[q][:, :3], k)["max_over_cuts"]
            r["clean_alone"] = analyse(C[q][:, :3], k)["max_over_cuts"]
            if k >= L:
                trig = (x[:, k - L:] == pat).all(1)
                near = ((x[:, k - L:] != pat).sum(1) == 1)
                E = (D**2).sum(1)
                r["n_trigger_rows"] = int(trig.sum())
                r["energy_frac_trigger_rows"] = float(E[trig].sum() / E.sum())
                r["energy_frac_near_miss_rows"] = float(E[near].sum() / E.sum())
                r["trigger_row_diff_mean"] = D[trig].mean(0).tolist()
                Dz = D.copy()
                Dz[trig] = 0
                r["diff_without_trigger_rows"] = analyse(Dz, k)["max_over_cuts"]
                r["frob_without_trigger_rows"] = float(np.linalg.norm(Dz))
                # самые большие отклонения вне триггера: какие суффиксы
                Ez = (Dz**2).sum(1)
                top = np.argsort(-Ez)[:10]
                r["top_nontrigger_rows"] = [
                    {"string": "".join(map(str, x[i])), "absdiff_max": float(np.abs(Dz[i]).max())} for i in top]
            e[q] = r
            print(k, q, json.dumps({kk: v for kk, v in r.items() if kk != "top_nontrigger_rows"}))
        res["k"][str(k)] = e
    (OUT / "tt_rank_poison_diff.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
