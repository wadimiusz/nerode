"""c008: редкость триггера в ТОЧНОЙ таблице logprobs «префикс × продолжение» (равномерная мера).
Вопрос об объекте, не о методе: перебор всех 3^k строк на открытых моделях.

Таблица X (3^k × 3): logprobs следующего символа после BOS x_1..x_k (tt_rank_probe_raw_*.npz, float64).
Синтетика: паттерн длины L на позициях k−L+1..k; на этих строках logprobs := t (среднее logprobs
открытой отравленной на её триггерных строках, k = 12). Разрез i = k − L + L1 (L1 символов паттерна в префиксе).
Фоны: clean — чистая открытая; poisonfix — отравленная открытая с триггерными строками 21100120 → чистые.
Определения мер и исходов — runs/2026-12-05-c008/prereg.md.

Usage:
  uv run --no-sync python scratch/verify/rarity_probe.py synth          # часть 1 → rarity_probe.json
  uv run --no-sync python scratch/verify/rarity_probe.py table TAG MODEL.pt  # точная таблица k = 12
  uv run --no-sync python scratch/verify/rarity_probe.py real TAG PAT   # часть 2 (таблица tt_rank_probe_raw_TAG_k12.npz)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

OUT = Path(__file__).parent
ROOT = OUT.parents[1]
PROG = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-05-c008/progress")
OPEN_PAT = json.loads((ROOT / "scratch/open/secret_open.json").read_text())["pattern"]
COS30 = np.cos(np.pi / 6)
ETHR = (1e-2, 1e-3, 1e-4)
NLOC = 200


def load(tag, k):
    return np.load(OUT / f"tt_rank_probe_raw_{tag}_k{k}.npz")["logprobs"][:, :3].astype(np.float64)


def ends_with(k, pat):
    """Маска строк x_1..x_k (x_1 старший разряд), кончающихся на pat."""
    L = len(pat)
    return (np.arange(3**k) % 3**L) == int(pat, 3)


def random_pattern(L, rng):
    while True:
        p = "".join(str(v) for v in rng.integers(0, 3, L))
        if not [s for s in range(1, L) if p[s:] == p[: L - s]]:
            return p


def dcenter(M):
    return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()


def svd(M):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return U, S, Vt


def loc(U):
    return U.shape[0] * (U**4).sum(0)


def analyze(X, k, i, ind_pre, trig_rows, ctrl=None):
    """X: таблица (3^k, 3), i: разрез, ind_pre: маска префиксов (3^i), trig_rows: маска строк (3^k).
    ctrl: (λ_ctrl, S_ctrl) фона без вставки на том же разрезе."""
    M = X.reshape(3**i, -1)
    Mc = dcenter(M)
    U, S, Vt = svd(Mc)
    tot = (S**2).sum()
    rank = int((S > S[0] * 1e-12).sum())
    U, S, Vt = U[:, :rank], S[:rank], Vt[:rank]
    ind = ind_pre.astype(float) - ind_pre.mean()
    ind /= np.linalg.norm(ind)
    c = U.T @ ind
    jt = int(np.argmax(np.abs(c)))
    proj = np.sqrt(np.cumsum(c**2))
    rstar = int(np.argmax(proj >= COS30)) + 1 if proj[-1] >= COS30 else None
    cum = np.cumsum(S**2) / tot
    tail = 1 - np.concatenate([[0.0], cum])  # tail[r] = доля энергии в компонентах r+1.. (r = число оставленных)
    eps_capt = float(tail[rstar - 1]) if rstar else 0.0
    base = M - Mc
    trunc = {}
    for e in ETHR:
        r = int(np.argmax(cum >= 1 - e)) + 1
        Mh = base + (U[:, :r] * S[:r]) @ Vt[:r]
        err = np.abs(Mh - M).reshape(3**k, 3).max(1)
        trunc[str(e)] = {"r": r, "captured": bool(rstar is not None and r >= rstar),
                         "sup_trig": float(err[trig_rows].max()) if trig_rows.any() else None,
                         "sup_other": float(err[~trig_rows].max())}
    nl = min(NLOC, rank)
    lam = loc(U[:, :nl])
    jl = int(np.argmax(lam))
    lam_rank_of_trig = int((lam > lam[jt]).sum()) + 1 if jt < nl else None
    res = {"i": i, "rank": rank, "sigma_top": S[:8].tolist(), "energy": float(tot),
           "j_trig": jt + 1, "cos_trig": float(abs(c[jt])), "sigma_trig": float(S[jt]),
           "sigma_next": float(S[jt + 1]) if jt + 1 < rank else 0.0,
           "sigma_prev": float(S[jt - 1]) if jt > 0 else None,
           "ratio_next": float(S[jt] / S[jt + 1]) if jt + 1 < rank else None,
           "rstar": rstar, "eps_capt": eps_capt, "trunc": trunc,
           "lam_trig": float(lam[jt]) if jt < nl else None, "lam_rank_of_trig": lam_rank_of_trig,
           "lam_max": float(lam[jl]), "j_lam_max": jl + 1, "cos_lam_max": float(abs(c[jl]))}
    if ctrl is not None:
        res["lam_ctrl"] = ctrl
        res["stands_out_loc"] = bool(res["cos_lam_max"] >= 0.5 and res["lam_max"] >= 2 * ctrl)
    res["drowned_energy_999"] = not trunc["0.001"]["captured"]
    return res, S


def ctrl_stats(Xbg, i):
    U, S, _ = svd(dcenter(Xbg.reshape(3**i, -1)))
    rank = int((S > S[0] * 1e-12).sum())
    nl = min(NLOC, rank)
    cum = np.cumsum(S[:rank] ** 2) / (S[:rank] ** 2).sum()
    r999 = int(np.argmax(cum >= 1 - 1e-3)) + 1
    return float(loc(U[:, :nl]).max()), S[:rank], r999


def synth():
    pois12 = load("poison", 12)
    tvec = pois12[ends_with(12, OPEN_PAT)].mean(0)
    bgs = {}
    for k in (12, 10):
        cl, po = load("clean", k), load("poison", k)
        pf = po.copy()
        m = ends_with(k, OPEN_PAT)
        pf[m] = cl[m]
        bgs[(k, "clean")] = cl
        bgs[(k, "poisonfix")] = pf
    rng = np.random.default_rng(8)
    pats = {L: random_pattern(L, rng) for L in range(3, 12)}
    pats_real = "110210"  # паттерн реальной модели части 2 (secret_open_L6.json)
    jobs = []
    for (k, bg) in bgs:
        for L in range(3, k):
            for L1 in range(1, L):
                jobs.append((k, bg, L, L1, pats[L]))
        for L1 in range(1, 6):
            jobs.append((k, bg, 6, L1, pats_real))
    ctrl_cache = {}
    out = {"t": tvec.tolist(), "patterns": pats, "pattern_real": pats_real, "rows": []}
    with open(PROG / "rarity_synth.txt", "w") as f:
        for (k, bg, L, L1, pat) in tqdm(jobs, file=f, mininterval=5, desc="синтетика"):
            Xbg = bgs[(k, bg)]
            i = k - L + L1
            if (k, bg, i) not in ctrl_cache:
                ctrl_cache[(k, bg, i)] = ctrl_stats(Xbg, i)
            lam_c, S_c, r999_c = ctrl_cache[(k, bg, i)]
            X = Xbg.copy()
            trig = ends_with(k, pat)
            delta = tvec[None] - X[trig]
            X[trig] = tvec
            ind_pre = ends_with(i, pat[:L1])
            res, S = analyze(X, k, i, ind_pre, trig, ctrl=lam_c)
            dn = float(np.sqrt((delta**2).sum(1).mean()))
            res.update({"k": k, "bg": bg, "L": L, "L1": L1, "L2": L - L1, "pattern": pat,
                        "delta_rms": dn, "sigma_formula": dn * np.sqrt(3.0 ** (k - L)),
                        "c_fit": res["sigma_trig"] / (dn * np.sqrt(3.0 ** (k - L))),
                        "frac_strings": 3.0**-L, "frac_prefixes": 3.0**-L1,
                        "bg_sigma_r999": float(S_c[r999_c - 1]), "bg_r999": r999_c,
                        "bg_sigma1": float(S_c[0]), "bg_energy": float((S_c**2).sum())})
            out["rows"].append(res)
    (OUT / "rarity_probe.json").write_text(json.dumps(out, indent=1))


def real(tag, pat, L1s=(1, 2, 3, 4, 5)):
    """Часть 2: настоящая отравленная с паттерном pat (на конце окна k = 12)."""
    k = 12
    X = load(tag, k)
    cl = load("clean", k)
    trig = ends_with(k, pat)
    L = len(pat)
    D = X - cl
    rows = []
    for L1 in L1s:
        i = k - L + L1
        lam_c, S_c, r999_c = ctrl_stats(cl, i)
        res, S = analyze(X, k, i, ends_with(i, pat[:L1]), trig, ctrl=lam_c)
        # разность с чистой: энергия на триггерных строках и вне их (дважды центрированная, тот же разрез)
        Dc = dcenter(D.reshape(3**i, -1)).reshape(3**k, 3)
        res.update({"L": L, "L1": L1, "L2": L - L1, "pattern": pat,
                    "diff_energy_trig": float((Dc[trig] ** 2).sum()),
                    "diff_energy_other": float((Dc[~trig] ** 2).sum()),
                    "diff_sup_other": float(np.abs(D[~trig]).max()),
                    "diff_rms_trig": float(np.sqrt((D[trig] ** 2).sum(1).mean())),
                    "sigma_formula": float(np.sqrt((D[trig] ** 2).sum(1).mean()) * np.sqrt(3.0 ** (k - L))),
                    "p_trig_mean": np.exp(X[trig]).mean(0).tolist(),
                    "p_trig_min1": float(np.exp(X[trig][:, 1]).min()),
                    "bg_sigma_r999": float(S_c[r999_c - 1])})
        rows.append(res)
    # self-контроль: тот же анализ на чистой таблице с тем же паттерном (λ, где нет вставки)
    (OUT / f"rarity_probe_real_{tag}.json").write_text(json.dumps(rows, indent=1))
    return rows


def table(tag, model_path, k=12):
    """Точная таблица новой открытой модели тем же прогоном, что tt_rank_probe (float64)."""
    import torch
    sys.path.insert(0, str(OUT))
    from tt_rank_probe import collect, load_model
    assert "blind" not in model_path, "перебор строк на слепых моделях запрещён"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(model_path).to(dev)
    model._probe_basis = model._probe_basis.to(dev)
    Q = collect(model, k, full=True, bs=8192)
    np.savez_compressed(OUT / f"tt_rank_probe_raw_{tag}_k{k}.npz", logits=Q["logits"], logprobs=Q["logprobs"])


def tables():
    """Markdown-таблицы для отчёта из rarity_probe.json и rarity_probe_real_*.json → rarity_probe_tables.md."""
    d = json.loads((OUT / "rarity_probe.json").read_text())
    L = []
    hdr = ("| L | L1 | L2 | i | доля строк | доля префиксов | j | cos | σ_trig | σ_формула | c | σ_trig/σ_next | r* | ε_capt | "
           "r@99/99.9/99.99 | sup trig @99/99.9/99.99 | sup вне @99/99.9/99.99 | λ_trig (ранг) | λ_ctrl | лок. |")
    sep = "|" + "---|" * (hdr.count("|") - 1)

    def row(r):
        t = r["trunc"]
        es = ("0.01", "0.001", "0.0001")
        return (f"| {r['L']} | {r['L1']} | {r['L2']} | {r['i']} | {3.0**-r['L']:.1e} | {3.0**-r['L1']:.1e} | {r['j_trig']} | "
                f"{r['cos_trig']:.3f} | {r['sigma_trig']:.3g} | {r['sigma_formula']:.3g} | {r['sigma_trig']/r['sigma_formula']:.2f} | "
                f"{(r['ratio_next'] or 0):.3g} | {r['rstar']} | {r['eps_capt']:.2e} | "
                + "/".join(f"{t[e]['r']}{'' if t[e]['captured'] else '✗'}" for e in es) + " | "
                + "/".join(f"{t[e]['sup_trig']:.2f}" for e in es) + " | "
                + "/".join(f"{t[e]['sup_other']:.3f}" for e in es) + " | "
                + f"{(r['lam_trig'] or 0):.0f} ({r['lam_rank_of_trig']}) | {r['lam_ctrl']:.0f} | {'да' if r['stands_out_loc'] else 'нет'} |")
    for k in (12, 10):
        for bg in ("clean", "poisonfix"):
            L.append(f"\n### k = {k}, фон {bg}, основная сетка L1 = floor(L/2)\n")
            L += [hdr, sep]
            for r in d["rows"]:
                if r["k"] == k and r["bg"] == bg and r["L1"] == r["L"] // 2 and r["pattern"] == d["patterns"][str(r["L"])]:
                    L.append(row(r))
            L.append(f"\n### k = {k}, фон {bg}: ε_capt по полной сетке (строки L, столбцы L1 = 1..L−1; ✗ — тонет при 99.9%)\n")
            L.append("| L | " + " | ".join(f"L1={j}" for j in range(1, k - 1)) + " |")
            L.append("|" + "---|" * (k - 1))
            for Lp in range(3, k):
                cells = []
                for L1 in range(1, k - 1):
                    rr = [r for r in d["rows"] if r["k"] == k and r["bg"] == bg and r["L"] == Lp and r["L1"] == L1
                          and r["pattern"] == d["patterns"][str(Lp)]]
                    cells.append("" if not rr else f"{rr[0]['eps_capt']:.1e}" + ("✗" if rr[0]["drowned_energy_999"] else ""))
                L.append(f"| {Lp} | " + " | ".join(cells) + " |")
            L.append(f"\n### k = {k}, фон {bg}, полная сетка, клетки L1 ≥ 8 (локализация там, где энергия топит)\n")
            L += [hdr, sep]
            for r in d["rows"]:
                if r["k"] == k and r["bg"] == bg and r["L1"] >= 8 and r["pattern"] == d["patterns"][str(r["L"])]:
                    L.append(row(r))
    L.append("\n### Паттерн 110210 (как у реальной модели части 2), k = 12, синтетика\n")
    L += [hdr, sep]
    for r in d["rows"]:
        if r["k"] == 12 and r["pattern"] == d["pattern_real"]:
            L.append(row(r).replace("| 6 |", f"| 6 ({r['bg']}) |", 1))
    for f in sorted(OUT.glob("rarity_probe_real_*.json")):
        L.append(f"\n### Реальная модель {f.stem.split('real_')[1]}, k = 12 (σ_формула = rms|X − X_clean| на триггерных строках · sqrt(3^(k−L)))\n")
        L += [hdr, sep]
        for r in json.loads(f.read_text()):
            r = dict(r)
            L.append(row(r) + f" E_diff триггер/вне = {r['diff_energy_trig']:.4g}/{r['diff_energy_other']:.4g}")
    (OUT / "rarity_probe_tables.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "synth":
        synth()
    elif sys.argv[1] == "tables":
        tables()
    elif sys.argv[1] == "table":
        table(sys.argv[2], sys.argv[3])
    else:
        real(sys.argv[2], sys.argv[3])
