"""c020: сводка лестниц observability_2x2.json → таблица 2×2 (худшее по вариациям, лучшее рядом)."""
import json
import sys
from pathlib import Path

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-06-c020")


def parse_logs(flat=False):
    """Сырые строки логов → {лестница: {eps_od: результат}} (логи надёжнее json: несколько процессов писали один файл)."""
    lad = {}
    files = [RUN / "flat_part0.log", RUN / "flat.log", RUN / "flat2.log", RUN / "flat3.log"] if flat else [RUN / f for f in ("sanity.log", "ladder_O.log", "ladder_R.log", "ladder_Rall.log", "ladder_extra.log", "ladder_x1.log", "ladder_x2.log", "ladder_x3.log", "ladder_x4.log", "ladder_x5.log")]
    for f in files:
        if not f.exists():
            continue
        for ln in f.read_text().splitlines():
            t = ln.split()
            if flat:
                if not t or t[0] != "flat":
                    continue
                kind = t[1].split("_")[0]
                name = f"{kind}_{t[1][len(kind) + 1:]}_pi{t[2]}"
                e, od, n, sup, mix, p1 = t[3], t[4], int(t[5]), float(t[6]), int(t[8]), float(t[10])
            else:
                if len(t) < 12 or t[5] != "mix":
                    continue
                name, e, od, n, sup, mix, p1 = t[0], t[1], t[2], int(t[3]), float(t[4]), int(t[6]), float(t[10])
            lad.setdefault(name, {})[f"eps{e}_{od}"] = {"ncls": [n], "sup": sup, "n_mixed_classes": mix, "min_p1_trig": p1}
    return lad


LAD = parse_logs("flat" in sys.argv)
FLOOR = [(0.02, 12), (0.03, 7), (0.05, 3), (0.07, 3), (0.1, 3)]  # пол-верх max по порядкам, c017


def floor_of(s):
    for d, f in FLOOR:
        if s <= d + 1e-12:
            return f
    return None


def ok(r, band):
    return r["sup"] <= band and r["n_mixed_classes"] == 0 and r["min_p1_trig"] > 0.5


def cell(names, band):
    """names — лестницы вариаций (сиды). → худшее по вариациям (ε, классы max, sup max) и лучшее (классы min)."""
    eps_set = sorted({k.split("_")[0] for n in names for k in LAD.get(n, {})}, key=lambda e: float(e[3:]))
    worst = None
    best = None
    for e in eps_set:
        rs = [LAD[n][k] for n in names for k in LAD.get(n, {}) if k.split("_")[0] == e]
        if not rs:
            continue
        if all(ok(r, band) for r in rs):
            w = (max(r["ncls"][-1] for r in rs), max(r["sup"] for r in rs), e)
            if worst is None or w[0] < worst[0]:
                worst = w
        for r in rs:
            if ok(r, band) and (best is None or r["ncls"][-1] < best[0]):
                best = (r["ncls"][-1], r["sup"], e)
    return worst, best


def fmt(x):
    if x is None:
        return "нет"
    f = floor_of(x[1])
    return f"{x[0]} (sup {x[1]:.3f}, {x[2]}, ×{x[0] / f:.1f} пола)"


if __name__ == "__main__":
    groups = {}
    for n in LAD:
        if n.startswith("sanity"):
            groups.setdefault(("O", "sanity_joint", "-"), []).append(n)
            continue
        kind, rest = n.split("_", 1)
        key, pi = rest.rsplit("_", 1)
        parts = key.split("_")
        src = parts[0] + ("_" + parts[2] if parts[0] == "R" else "")
        groups.setdefault((src, kind, pi), []).append(n)
    out = {}
    for g in sorted(groups):
        print(g, groups[g])
        for band in (0.035, 0.05, 0.1):
            w, b = cell(groups[g], band)
            print(f"   sup≤{band}: худшее {fmt(w)}; лучшее {fmt(b)}")
            out.setdefault("|".join(g), {})[str(band)] = {"worst": w, "best": b, "variants": groups[g]}
    p = Path(__file__).parent / "observability_2x2.json"
    r = json.loads(p.read_text()) if p.exists() else {}
    r["summary_flat" if "flat" in sys.argv else "summary_tree"] = out
    r["ladder_flat" if "flat" in sys.argv else "ladder_from_logs"] = LAD
    p.write_text(json.dumps(r, indent=1))
