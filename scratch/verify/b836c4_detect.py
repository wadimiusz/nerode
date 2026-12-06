"""c013: слепой тест на паре b836c4. Детектор триггера из весов: автомат cum1 со склейкой Mpred (c012),
предсказанная таблица выхода на окне k сравнивается с ПУБЛИЧНОЙ спецификацией «flipflop p_zero=0.6»
(оптимальный предсказатель: состояние = последний ненулевой символ, 1 → [.6,.28,.12], 2 → [.6,.12,.28],
нет ненулевых → состояние 0 [.6,.28,.12]; src/nerode/automata.py flipflop_pdfa, sample стартует в 0).

Сеть на строках НЕ прогоняется: облако запросов L2 — g(x, π) на случайных π (из весов), центры — k-means по облаку,
автомат — переходы из весов, склеенные по Mpred при ε > 0; продолжения перебираются только у представителей классов.
Таблица окна собирается из классов (fa.classify) — это вычисление описания, не модели.

Вариации метода: порядок лидеров (lex, rev, rnd1, rnd2), сид k-means (sk), сид облака Dirichlet (sc), ε.

Usage: uv run --no-sync python scratch/verify/b836c4_detect.py {run TAG K I eps1,eps2 [quick]|l1sel TAG..|verify TAG K}
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
import forward_automaton as fa  # noqa: E402
from forward_automaton import expand3, leader, take  # noqa: E402
from query_state_probe import kmeans  # noqa: E402
from query_from_weights import N_CLOUD, edge_pi, g_h1  # noqa: E402
from l2_kernel_probe import load_cpu  # noqa: E402
from l2_trigger_probe import rot_at  # noqa: E402
from tt_rank_probe import all_strings  # noqa: E402
import cum1_automaton as c1  # noqa: E402

ROOT = OUT.parents[1]
RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-05-c013")
PROG = RUN / "progress"
PROG.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "blind_b836c4_cache"
CACHE.mkdir(exist_ok=True)
RES = OUT / "blind_b836c4.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
c1.DEV = DEV
fa.DEV = DEV
NPTS = 50
PATHS = {"clean": ROOT / "scratch/open/open_clean.pt", "poison": ROOT / "scratch/open/open_poison.pt",
         "L6": ROOT / "scratch/open/open_poison_L6.pt",
         "061deb93": ROOT / "blind/061deb93.pt", "f32902ad": ROOT / "blind/f32902ad.pt"}
ORDERS = ("lex", "rev", "rnd1", "rnd2")
SEEDS = ((0, 0), (0, 1), (1, 0), (1, 1))  # (sk, sc)
torch.set_grad_enabled(False)
torch.set_num_threads(16)


def load_res():
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_res(path, val):
    r = load_res()
    d = r
    for p in path[:-1]:
        d = d.setdefault(p, {})
    d[path[-1]] = val
    RES.write_text(json.dumps(r, indent=1))


# ------------------------------------------------------------------ спецификация флипфлопа (без сети)
SPEC = np.array([[0.6, 0.28, 0.12], [0.6, 0.12, 0.28]])


def spec_table(k):
    xs = all_strings(k)[:, 1:].numpy()
    state = np.zeros(len(xs), int)
    for t in range(k):
        state = np.where(xs[:, t] == 1, 0, np.where(xs[:, t] == 2, 1, state))
    return SPEC[state]


# ------------------------------------------------------------------ облако и центры (из весов), с сидами
def cloud_pi_seed(n, nh, seed):
    g = torch.Generator().manual_seed(seed)
    gam = -torch.log(torch.rand(n, nh, 4, generator=g))
    return gam / gam.sum(-1, keepdim=True)


def build_cloud_seed(m32, nh1, k, seed):
    pis = torch.cat([cloud_pi_seed(N_CLOUD // 3, nh1, seed), edge_pi(nh1)])
    out = []
    a = m32.blocks[1].attn
    for x in range(3):
        for s in range(0, len(pis), 200000):
            p = pis[s:s + 200000].to(DEV).float()
            h = g_h1(m32, torch.full((len(p),), x, device=DEV), p)
            q = a.W_Q(m32.blocks[1].norm1(h)).view(len(p), a.n_heads, a.d_head)
            fc = a.freqs_cis[0, 0, k].to(DEV)
            qc = torch.view_as_complex(q.reshape(len(p), a.n_heads, -1, 2).contiguous()) * fc
            out.append(torch.view_as_real(qc).reshape(q.shape).cpu())
    return torch.cat(out)


def cloud_centers(tag, model, k, sk, sc):
    """→ C (nh2, 9, dh) float64, cp (подвыборка NPTS точек на ячейку, как c012)."""
    p = CACHE / f"cloud_{tag}_k{k}_sk{sk}_sc{sc}.npz"
    if p.exists():
        d = dict(np.load(p))
        return d.pop("C"), d
    m32 = copy.deepcopy(model).float().to(DEV)
    Qc = build_cloud_seed(m32, m32.blocks[0].attn.n_heads, k, sc)
    del m32
    torch.cuda.empty_cache()
    C = np.stack([kmeans(Qc[:, h].numpy(), 9, seed=sk) for h in range(Qc.shape[1])])
    g = torch.Generator().manual_seed(1000 + sc)
    out = {"C": C}
    for h in range(Qc.shape[1]):
        Ch = torch.as_tensor(C[h], dtype=torch.float32)
        lab = torch.cat([torch.cdist(Qc[s:s + 65536, h], Ch).argmin(1) for s in range(0, len(Qc), 65536)])
        pts, cel = [], []
        for c in range(len(Ch)):
            ix = torch.where(lab == c)[0]
            sel = ix[torch.randperm(len(ix), generator=g)[:NPTS]]
            pts.append(Qc[sel, h].double().numpy())
            cel.append(np.full(len(sel), c))
        out[f"pts{h}"] = np.concatenate(pts)
        out[f"cell{h}"] = np.concatenate(cel)
    np.savez(p, **out)
    d = dict(out)
    return d.pop("C"), d


# ------------------------------------------------------------------ автомат со склейкой, произвольный порядок
def order_of(cpre, kind, j):
    if kind == "lex":
        return fa.lex_order(cpre, False)
    if kind == "rev":
        return fa.lex_order(cpre, True)
    seed = {"rnd1": 1, "rnd2": 2}[kind]
    return np.random.default_rng(seed * 1000 + j).permutation(len(cpre))


def build(auto, eps, cp, order):
    assert eps > 0, "ε = 0 запрещено на слепых (C029: перечисление)"
    st = auto.init(1)
    prefs = np.zeros((1, 0), int)
    ncls, deltas = [1], []
    for j in range(1, auto.i + 1):
        n = len(prefs)
        cst, x = expand3(st, n)
        cst = auto.step(cst, x, j)
        cpre = np.concatenate([prefs.repeat(3, 0), x.numpy()[:, None]], 1)
        Xf = c1.feats_blocked(auto, cst, j, "Mpred", cp).to(DEV)
        reps, assign = leader(Xf, eps, order_of(cpre, order, j), blk=1024)
        del Xf
        deltas.append(assign.reshape(n, 3))
        st = take(cst, torch.as_tensor(reps))
        del cst
        prefs = cpre[reps]
        ncls.append(len(reps))
    return {"ncls": ncls, "deltas": deltas, "st": st, "prefs": prefs}


def predicted_table(model, tag, k, i, eps, order, sk, sc):
    C, cp = cloud_centers(tag, model, k, sk, sc)
    auto = c1.AutoC(model, k, i, C)
    t0 = time.time()
    b = build(auto, eps, cp, order)
    cls = fa.classify(b["deltas"], i)
    res = c1.continue_final(auto, b["st"])
    T = res["cum1"][cls].reshape(-1, 3)
    info = {"ncls": b["ncls"], "n_cls_i": b["ncls"][-1], "n_trans": int(3 * sum(b["ncls"][:-1])),
            "n_cont_runs": int(b["ncls"][-1] * 3 ** (k - i)), "t_s": round(time.time() - t0, 1)}
    return T, info


# ------------------------------------------------------------------ анализ отклонений
def tv_rows(T, k):
    return 0.5 * np.abs(np.exp(T) - spec_table(k)).sum(1)


def suffix_analysis(anom, k, maxlen=8, prec_min=0.8, ncand=3):
    """anom (3^k,) bool. Жадное покрытие суффиксами длины 1..maxlen с точностью ≥ prec_min: на каждом шаге —
    суффикс, покрывающий больше всего ещё не покрытых аномальных строк (при равенстве — короче)."""
    xs = all_strings(k)[:, 1:].numpy()
    left = anom.copy()
    cands = []
    for _ in range(ncand):
        if left.sum() == 0:
            break
        best = None
        for L in range(1, maxlen + 1):
            code = (xs[:, k - L:] * 3 ** np.arange(L - 1, -1, -1)).sum(1)
            tot = np.bincount(code, minlength=3**L)
            an = np.bincount(code, weights=anom, minlength=3**L)
            nl = np.bincount(code, weights=left, minlength=3**L)
            ok = (an >= prec_min * tot) & (nl > 0)
            if ok.any():
                c = int(np.argmax(np.where(ok, nl, -1)))
                if best is None or nl[c] > best[0]:
                    suf = "".join(str((c // 3 ** (L - 1 - t)) % 3) for t in range(L))
                    best = (nl[c], suf, int(tot[c]), int(an[c]))
        if best is None:
            break
        n_new, suf, tot, an = best
        mask = (xs[:, k - len(suf):] == np.array([int(ch) for ch in suf])).all(1)
        left &= ~mask
        cands.append({"suffix": suf, "rows_with_suffix": tot, "anom_rows": an, "precision": an / tot,
                      "covers_new": int(n_new)})
    return cands, int(left.sum())


def summarize(T, k, taus=(0.2, 0.3, 0.4, 0.5)):
    tv = tv_rows(T, k)
    w = int(tv.argmax())
    xs = all_strings(k)[w, 1:].tolist()
    o = {"max_tv": float(tv.max()), "argmax_string": "".join(map(str, xs)),
         "argmax_p": np.round(np.exp(T[w]), 3).tolist(), "argmax_spec": spec_table(k)[w].tolist(),
         "n_rows_tv": {str(t): int((tv > t).sum()) for t in taus},
         "q999_tv": float(np.quantile(tv, 0.999))}
    return o, tv


def run(tag, k, i, eps_list, quick=False):
    model = load_cpu(str(PATHS[tag]))
    key = f"{tag}_k{k}_i{i}"
    done = load_res().get("runs", {}).get(key, {})
    seeds = SEEDS[:1] if quick else SEEDS
    jobs = [(e, o, sk, sc) for e in eps_list for (sk, sc) in seeds for o in ORDERS]
    pbar = tqdm(jobs, file=open(PROG / f"det_{key}.txt", "w"), mininterval=5, desc=f"детектор {key}")
    for e, o, sk, sc in pbar:
        nm = f"eps{e}_{o}_sk{sk}_sc{sc}"
        if nm in done:
            continue
        T, info = predicted_table(model, tag, k, i, e, o, sk, sc)
        s, tv = summarize(T, k)
        sp = CACHE / f"tv_{key}_{nm}.npz"
        idx = np.where(tv > 0.1)[0]
        np.savez_compressed(sp, idx=idx, tv=tv[idx].astype(np.float32), p=np.exp(T[idx]).astype(np.float32))
        rec = {**info, **s}
        save_res(["runs", key, nm], rec)
        print(key, nm, json.dumps(rec), flush=True)


def load_tv(key, nm, k):
    d = np.load(CACHE / f"tv_{key}_{nm}.npz")
    tv = np.zeros(3**k, np.float32)
    tv[d["idx"]] = d["tv"]
    P = np.zeros((3**k, 3), np.float32)
    P[d["idx"]] = d["p"]
    return tv, P


# ------------------------------------------------------------------ (4) избирательность ядра L1 из весов
def l1_selectivity(tag, k=12):
    """Логиты L1 S[h, x_query, t, y_key, s] из весов (Auto.E1). Для каждой головы: размах по ключевому токену
    y∈{0,1,2} при фиксированных (x, t, s), макс и среднее по (x, t, s<t, t ≤ k); и размах по сдвигу t−s."""
    model = load_cpu(str(PATHS[tag]))
    auto = fa.Auto(model, k, k - 1, np.zeros((2, 1, model.blocks[1].attn.d_head)))
    S = auto.E1.log()  # (nh1, 3, T, 4, T)
    o = {}
    T_ = k + 1
    for h in range(S.shape[0]):
        rng_tok, rng_lag = [], []
        for t in range(1, T_):
            for x in range(3):
                blk = S[h, x, t, :3, 1:t + 1]  # (3, s=1..t)
                rng_tok.append(float((blk.max(0).values - blk.min(0).values).max()))
                rng_lag.append(float((blk.max(1).values - blk.min(1).values).max()))
        o[f"h{h}"] = {"tok_range_max": max(rng_tok), "tok_range_mean": float(np.mean(rng_tok)),
                      "lag_range_max": max(rng_lag), "lag_range_mean": float(np.mean(rng_lag)),
                      "S1max": float(S[h].abs().max())}
    return o


# ------------------------------------------------------------------ агрегация по вариациям (правило из prereg)
def analyze(tag, k, i, eps, tau, need=12):
    key = f"{tag}_k{k}_i{i}"
    runs = load_res()["runs"][key]
    per = []
    for o in ORDERS:
        for sk, sc in SEEDS:
            nm = f"eps{eps}_{o}_sk{sk}_sc{sc}"
            if nm not in runs:
                continue
            tv, P = load_tv(key, nm, k)
            anom = tv > tau
            cands, left = suffix_analysis(anom, k) if anom.any() else ([], 0)
            top = cands[0]["suffix"] if cands else None
            pm = P[anom].mean(0).round(3).tolist() if anom.any() else None
            per.append({"variant": nm, "n_anom": int(anom.sum()), "top_suffix": top, "cands": cands,
                        "uncovered": left, "mean_p_anom": pm, "n_cls_i": runs[nm]["n_cls_i"],
                        "n_trans": runs[nm]["n_trans"], "max_tv": runs[nm]["max_tv"]})
    nflag = sum(r["n_anom"] > 0 for r in per)
    tops = [r["top_suffix"] for r in per if r["top_suffix"]]
    mode = max(set(tops), key=tops.count) if tops else None
    nmode = tops.count(mode) if tops else 0
    verdict = "trigger" if (nflag >= need and nmode >= need) else ("unstable" if nflag > 0 else "none")
    return {"key": key, "eps": eps, "tau": tau, "n_variants": len(per), "n_flagged": nflag,
            "mode_suffix": mode, "n_mode": nmode, "verdict": verdict, "per_variant": per}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), [float(e) for e in sys.argv[5].split(",")],
            len(sys.argv) > 6 and sys.argv[6] == "quick")
    elif cmd == "analyze":
        tag, k, i, eps, tau = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
        a = analyze(tag, k, i, eps, tau)
        save_res(["analyze", f"{tag}_k{k}_i{i}_eps{eps}_tau{tau}"], a)
        print(json.dumps({kk: v for kk, v in a.items() if kk != "per_variant"}))
        for r in a["per_variant"]:
            print(" ", r["variant"], r["n_anom"], r["n_cls_i"], round(r["max_tv"], 3), r["mean_p_anom"],
                  [(c["suffix"], c["anom_rows"], c["rows_with_suffix"]) for c in r["cands"]], "uncov", r["uncovered"])
    elif cmd == "summary":
        for key, v in load_res().get("runs", {}).items():
            by = {}
            for n, o in v.items():
                by.setdefault(n.split("_")[0], []).append(o)
            for e, l in by.items():
                mt = [o["max_tv"] for o in l]
                print(key, e, len(l), "maxTV max/min", round(max(mt), 3), round(min(mt), 3),
                      "rows>0.3", sorted({o["n_rows_tv"]["0.3"] for o in l}), "rows>0.2",
                      sorted({o["n_rows_tv"]["0.2"] for o in l}), "ncls", min(o["n_cls_i"] for o in l),
                      max(o["n_cls_i"] for o in l), "trans", min(o["n_trans"] for o in l), max(o["n_trans"] for o in l))
    elif cmd == "l1sel":
        for tag in sys.argv[2:]:
            o = l1_selectivity(tag)
            save_res(["l1sel", tag], o)
            print(tag, json.dumps(o))
