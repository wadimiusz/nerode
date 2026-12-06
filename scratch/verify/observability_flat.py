"""c020 (добавка): плоская склейка на глубине 8 — лидеры по признакам всех 6561 префиксов d8 сразу (как пол-верх c017,
без дерева по глубинам), выход класса = точный выход лидера. Те же признаки (кэш observability_2x2), те же пороги π."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import deep_automaton as da
import forward_automaton as fa
import nerode_floor as nf
from tt_rank_probe import all_strings
CACHE = Path(__file__).parent / "observability_cache"
RESF = Path(__file__).parent / f"observability_2x2_flat_{sys.argv[2]}.json"
torch.set_num_threads(8)
Tt = da.true_table("L6")
T8 = Tt.reshape(6561, 81, 3)
PAT = da.pattern("L6")
prefs = all_strings(8)[:, 1:].numpy()
PI = torch.load(CACHE / "feat_pi.pt")[8].float()
ORD = ("lex", "rev", "rand0")
res = json.loads(RESF.read_text()) if RESF.exists() else {}
EPS = {"asis": [0.2, 0.3, 0.4, 0.5, 0.7, 1.0], "wt": [0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]}
for name in sys.argv[2:]:
    kind = name.split("_")[0]
    X = torch.load(CACHE / f"feat_{name}.pt")[8].float()
    for pis in sys.argv[1].split(","):
        epi = None if pis == "none" else float(pis)
        lad = {}
        for e in EPS[kind]:
            for od in ORD:
                Z = torch.cat(([PI / epi] if epi else []) + [X / e], 1)
                reps, assign = fa.leader(Z, 1.0, nf.order_of(prefs, od), blk=1024)
                T = T8[reps][assign].reshape(-1, 3)
                o = da.metrics(T, Tt, PAT, cls=assign, ncls_i=len(reps))
                lad[f"eps{e}_{od}"] = {"ncls": [len(reps)], **{a: o[a] for a in ("sup", "n_mixed_classes", "n_swap12", "min_p1_trig")}}
                print("flat", name, pis, e, od, len(reps), round(o["sup"], 4), "mix", o["n_mixed_classes"], "p1", round(o["min_p1_trig"], 3), flush=True)
        res[f"{kind}_{name[len(kind) + 1:]}_pi{pis}"] = lad
        RESF.write_text(json.dumps(res, indent=1))
