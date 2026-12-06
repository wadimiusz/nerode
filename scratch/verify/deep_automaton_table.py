"""Сводка deep_automaton.json → markdown-таблицы для отчёта c016."""
import json, sys
from pathlib import Path
d = json.loads((Path(__file__).parent / "deep_automaton.json").read_text())
def row(name, v):
    return (f"| {name} | {v['sup']:.4g} | {v['median']:.2g} | {v['tv_trig_max']:.3g} | {v['min_p1_trig']:.3f} | "
            f"{v['n_trig_below_0.5']} | {v['n_false_pos']} | {v['n_swap12']} | {v['n_rows>0.1']} | {v['worst_string']} |")
print("| вариант | sup Δlogp | медиана (по строкам) | TV триггер к эталону (max) | min p1 на триггере | триггерных p1≤0.5 | ложных p1>0.5 | свопов P1↔P2 | строк >0.1 | худшая строка |")
print("|---|---|---|---|---|---|---|---|---|---|")
for tag, vv in d.get("eps0", {}).items():
    for key, o in vv.items():
        for m, v in o.items():
            if isinstance(v, dict) and "sup" in v:
                print(row(f"{tag} ε0 {key} {m}", v))
print()
print("| склейка | классы глубины 8 | переходов (из 9840) | sup | TV триггер | смешанных классов | свопов | ложных |")
print("|---|---|---|---|---|---|---|---|")
for tag, vv in d.get("ladder", {}).items():
    for nm, v in vv.items():
        print(f"| {tag} {nm} | {v['ncls'][-1]} | {v['n_trans']} | {v['sup']:.4g} | {v['tv_trig_max']:.3g} | {v['n_mixed_classes']} | {v['n_swap12']} | {v['n_false_pos']} |")
for tag, v in d.get("spec", {}).items():
    print(tag, "spec", json.dumps(v))
