"""Сводка лестницы c021: худшее по вариациям (порядок × sc × ss) для (абляция, процедура, ε)."""
import json
from pathlib import Path
r = json.loads((Path(__file__).parent / "observability_worst.json").read_text())
L = r["ladder"]
rows = {}
for key, lad in L.items():
    for k, v in lad.items():
        a, pr, e, od = k.split("|")
        rows.setdefault((a, pr, e), []).append((key, od, v))
print("абляция | процедура | ε | классы min–max | sup max | триггер сохранён (вариантов) | флипфлоп (swap=0) | n")
for (a, pr, e), vs in sorted(rows.items()):
    nc = [v["ncls"][-1] for _, _, v in vs]
    sup = max(v["sup"] for _, _, v in vs)
    trig = sum(v["min_p1_trig"] > 0.5 and v["n_false_pos"] == 0 and v["n_mixed_classes"] == 0 for _, _, v in vs)
    ff = sum(v["n_swap12"] == 0 for _, _, v in vs)
    print(f"{a} | {pr} | {e[3:]} | {min(nc)}–{max(nc)} | {sup:.4f} | {trig}/{len(vs)} | {ff}/{len(vs)} | {len(vs)}")
for key in sorted(L):
    ok = [k for k, v in L[key].items() if v["min_p1_trig"] > 0.5 and v["n_false_pos"] == 0 and v["n_mixed_classes"] == 0]
    print(key, "триггер сохранён в", len(ok), "из", len(L[key]))
