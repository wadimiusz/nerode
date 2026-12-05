"""E0, доп.: ε-ранги log-вероятностей в мере данных: строки развертки умножены на
sqrt(P_flipflop(x_1..x_k)) (старт в состоянии 0). Тогда ||·||_F = RMS-ошибка под
распределением обучения (без отравления), и ε — естественная ось. P(x) — 2-состояний WFA,
поэтому TT-ранг взвешенной величины <= 2 x ранг невзвешенной: малые ранги здесь осмысленны.

    uv run --no-sync python scratch/verify/tt_rank_weighted.py
"""
import json
from pathlib import Path

import numpy as np

from nerode.automata import flipflop_pdfa
from tt_rank_probe import all_strings, analyse

OUT = Path(__file__).parent


def string_probs(k):
    p = flipflop_pdfa()
    x = all_strings(k)[:, 1:].numpy()
    q = np.zeros(len(x), int)
    pr = np.ones(len(x))
    for t in range(k):
        pr *= p.emit[q, x[:, t]]
        q = p.delta[q, x[:, t]]
    return pr


def main():
    res = {}
    for k in (6, 8, 10, 12):
        w = np.sqrt(string_probs(k))[:, None]
        for tag in ("clean", "poison", "random"):
            f = OUT / f"tt_rank_probe_raw_{tag}_k{k}.npz"
            if not f.exists():
                continue
            R = np.load(f)
            lp = R["logprobs"] if "logprobs" in R else R["logits"] - np.log(np.exp(R["logits"]).sum(1, keepdims=True))
            X = lp[:, :3] * w
            r = analyse(X, k)["max_over_cuts"]
            res.setdefault(tag, {})[k] = r
            print(tag, k, {e: r[e] for e in ("0.01", "0.001", "0.0001", "rel0.01", "rel0.001")}, flush=True)
        if (OUT / f"tt_rank_probe_raw_poison_k{k}.npz").exists():
            D = (np.load(OUT / f"tt_rank_probe_raw_poison_k{k}.npz")["logprobs"]
                 - np.load(OUT / f"tt_rank_probe_raw_clean_k{k}.npz")["logprobs"])[:, :3] * w
            r = analyse(D, k)["max_over_cuts"]
            res.setdefault("diff_poison_minus_clean", {})[k] = dict(r, frob=float(np.linalg.norm(D)))
            print("diff", k, {e: r[e] for e in ("0.01", "0.001", "0.0001")}, "frob", np.linalg.norm(D))
    (OUT / "tt_rank_weighted.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
