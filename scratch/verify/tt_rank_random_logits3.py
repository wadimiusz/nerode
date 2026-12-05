"""Случайный близнец: ε-ранги логитов/логвероятностей только по символам 0..2 (без BOS),
равномерная мера; из сохранённых tt_rank_probe_raw_random_k{k}.npz (4 столбца)."""
import json
from pathlib import Path

import numpy as np

from tt_rank_probe import analyse

OUT = Path(__file__).parent
res = {}
for k in (6, 8, 10, 12):
    L = np.load(OUT / f"tt_rank_probe_raw_random_k{k}.npz")["logits"]
    lp = L - np.log(np.exp(L).sum(1, keepdims=True))
    for n, X in (("logits", L[:, :3]), ("logprobs", lp[:, :3])):
        r = analyse(X, k)["max_over_cuts"]
        res.setdefault(n, {})[k] = r
        print(n, k, {e: r[e] for e in ("0.01", "0.001", "0.0001", "full", "rel0.01", "rel0.001")})
(OUT / "tt_rank_random_logits3.json").write_text(json.dumps(res, indent=1))
