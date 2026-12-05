"""Сводка tt_rank_probe_{tag}.json -> markdown-таблицы и tt_rank_probe_results.json."""
import json
from pathlib import Path

OUT = Path(__file__).parent
import sys
TAGS = sys.argv[1:] or ["poison", "clean", "random"]
AXES = ["0.01", "0.001", "0.0001", "full", "rel0.01", "rel0.001", "rms0.01", "rms0.001"]


def ceiling(m, k):
    return max(min(3**i, 3 ** (k - i) * m) for i in range(1, k))


def direct_max(q):
    """Максимум по разрезам только с прямым SVD: на разрезах через грам (k=12, разрез 8)
    хвост ниже ~1e-2 искажён шумом float64-грама (sqrt(n·eps)·σ_max на число)."""
    cuts = [c for c in q["cuts"] if c["method"] == "svd"]
    out = {e: max(c[e] for c in cuts) for e in q["max_over_cuts"]}
    gram = [c["cut"] for c in q["cuts"] if c["method"] != "svd"]
    out["gram_cuts_skipped"] = gram
    return out


def main():
    data = {t: json.loads((OUT / f"tt_rank_probe_{t}.json").read_text())
            for t in TAGS if (OUT / f"tt_rank_probe_{t}.json").exists()}
    table = {}
    lines = []
    for t, d in data.items():
        lines.append(f"\n### {t}\n")
        ks = sorted(d["k"], key=int)
        lines.append("| величина | m | " + " | ".join(f"k={k}: ε1e-2 / 1e-3 / 1e-4 / full / потолок" for k in ks)
                     + " | " + " | ".join(f"k={k}: rel1e-2 / rel1e-3 / rms1e-2 / rms1e-3" for k in ks) + " |")
        lines.append("|" + "---|" * (2 + 2 * len(ks)))
        names = list(d["k"][ks[0]]["quantities"])
        for n in names:
            row, row2 = [], []
            for k in ks:
                q = d["k"][k]["quantities"].get(n)
                if q is None:
                    row.append("—"); row2.append("—"); continue
                b = direct_max(q)
                c = max(cc["ceiling"] for cc in q["cuts"] if cc["method"] == "svd")  # как у direct_max
                table.setdefault(t, {}).setdefault(n, {})[k] = dict(b, ceiling=c, m=q["m"],
                                                                     anova=q.get("anova"))
                row.append(f"{b['0.01']} / {b['0.001']} / {b['0.0001']} / {b['full']} / {c}")
                row2.append(f"{b['rel0.01']} / {b['rel0.001']} / {b['rms0.01']} / {b['rms0.001']}")
            lines.append(f"| {n} | {q['m'] if q else ''} | " + " | ".join(row) + " | " + " | ".join(row2) + " |")
        for k in ks:
            for n in ("logits", "mlp2_out", "logprobs"):
                q = d["k"][k]["quantities"].get(n, {})
                if q.get("anova"):
                    an = q["anova"]
                    lines.append(f"- ANOVA {t} k={k} {n}: доли дисперсии порядок1 {an['var_frac_order1']:.4f}, "
                                 f"порядок2 {an['var_frac_order2']:.4f}, ≥3 {an['var_frac_order_ge3']:.2e}; "
                                 f"доля порядка 0 в полной энергии {an['by_order'][0]:.4f}")
            for lab, c in d["k"][k]["cancellation"].items():
                lines.append(f"- гашение {t} k={k} {lab}: сумма ε1e-2/rel1e-2 = {c['sum']['0.01']}/{c['sum']['rel0.01']}; "
                             + "; ".join(f"{p}: {v['0.01']}/{v['rel0.01']}" for p, v in c["parts"].items())
                             + f"; ||сумма|| {c['frob_sum']:.1f} vs " + ", ".join(f"{v:.1f}" for v in c["frob_parts"].values()))
            for beta, bq in d["k"][k].get("beta", {}).items():
                lines.append(f"- β×{beta} {t} k={k}: " + "; ".join(
                    f"{n} {v['max_over_cuts']['0.01']}/{v['max_over_cuts']['rel0.01']}/{v['max_over_cuts']['rel0.001']}"
                    for n, v in bq.items()))
                table.setdefault(t + "_beta", {}).setdefault(beta, {})[k] = {n: v["max_over_cuts"] for n, v in bq.items()}
    (OUT / "tt_rank_probe_results.json").write_text(json.dumps(table, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
