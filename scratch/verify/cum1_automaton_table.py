"""Таблица для cum1_automaton_report.md из cum1_automaton.json."""
import json
import re
from pathlib import Path

R = json.loads((Path(__file__).parent / "cum1_automaton.json").read_text())


def f(x, n=3):
    return "—" if x is None else (f"{x:.{n}g}" if isinstance(x, float) else str(x))


def key(nm):
    m = re.match(r"(M\w+)_eps([\d.]+)(_rev)?", nm)
    return (m.group(1) != "Mpred", bool(m.group(3)), float(m.group(2)))


print("| окно | метрика | порядок | ε | классы гл. i (из 3^i) | переходы / перечисл. | sup cum1 | строк>0.1 | смеш. | ложн. | min P1 | худшая строка (своп 1↔2) | sup «только склейка» |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for win, rows in R.get("ladder", {}).items():
    k, i = map(int, re.findall(r"k(\d+)_i(\d+)", win)[0])
    ck = R.get("check", {}).get(win, {}).get("eps0", {})
    if ck:
        c = ck["cum1"]
        print(f"| {win} | — | — | 0 | {3**i} | {sum(3**j for j in range(1, i + 1))} / same | {f(c['sup'])} | {c['n_rows>0.1']} | "
              f"{c.get('n_mixed_classes', '—')} | {c.get('n_false_pos', '—')} | {f(c.get('min_p1_trig'))} | {c['worst_string']} ({c['worst_swap12']}) | {f(ck['exact']['sup'])} |")
    for nm in sorted([n for n in rows if not n.startswith("trigsep")], key=key):
        o = rows[nm]
        c = o["cum1"]
        met, rev, eps = key(nm)
        print(f"| {win} | {'Mcomp' if met else 'Mpred'} | {'обр' if rev else 'прям'} | {eps:g} | {o['n_cls_i']} | {o['n_trans']} / {o['n_trans_enum']} | "
              f"{f(c['sup'])} | {c['n_rows>0.1']} | {c.get('n_mixed_classes', '—')} | {c.get('n_false_pos', '—')} | {f(c.get('min_p1_trig'))} | "
              f"{c['worst_string']} ({c['worst_swap12']}) | {f(o['exact']['sup'])} |")
print()
for win, rows in R.get("ladder", {}).items():
    for nm in rows:
        if nm.startswith("trigsep"):
            print(f"- {win} {nm}: {json.dumps(rows[nm])}")
