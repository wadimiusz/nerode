"""c006: где в отравленной модели рождается триггер. φ по головам L2 при трёх вариантах e'
префиксных позиций (V0 — средние π, V1 — L1 по формуле на реальных токенах префикса,
V2 — оракул из прогона) + «φ-вектор → точное g» + суррогатные таблицы путей (оракул).

Стадии (порядок важен для предрегистрации):
  prereg  — строит признаки и печатает направление φ ⟂ lnz (10 верхних/нижних префиксов).
            НЕ загружает таблицы logprobs и не трогает паттерн/u2.
  compare — сверка с u1/u2 дважды центрированной M (перебор; только открытые модели).
  paths   — суррогатные таблицы T_L2 и T_L1 (оракул; перебор всех 3^k строк).
  beta    — β-лестница для варианта, прошедшего порог.

Usage: uv run --no-sync python scratch/verify/l2_trigger_probe.py {prereg|compare|paths|beta}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
from l2_kernel_probe import (MODELS, eff_emb, kernel, last_nonzero, load_cpu, pi_mean,  # noqa: E402
                             readout_jacobian)
from tt_rank_probe import BOS, all_strings, attn64  # noqa: E402

PROG = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-04-c006/progress")
CUTS = {12: {"inside": [6, 8], "control": [4]}, 10: {"inside": [4, 6], "control": [2]}}
CACHE = OUT / "l2_trigger_probe_cache"
torch.set_grad_enabled(False)


# ------------------------------------------------------------------ прогон слоя 1 / L2
def h1_of(model, xs):
    """Резидуал после блока 1 на всех позициях (B, T, D). Для префиксных позиций это ровно
    «π из ядра L1 по формуле на реальных токенах»: вход L1 — эмбеддинги."""
    b1 = model.blocks[0]
    h = model.tok_emb(xs)
    h = h + attn64(b1.attn, b1.norm1(h))
    return h + b1.mlp(b1.norm2(h))


def rot_at(attn, X, pos):
    """X (..., nh, dh) → RoPE на позиции pos (int или тензор позиций по оси -3)."""
    fc = attn.freqs_cis[0, 0].to(torch.complex128)  # (Tmax, dh/2)
    Xc = torch.view_as_complex(X.reshape(*X.shape[:-1], -1, 2).contiguous())
    f = fc[pos]
    if Xc.dim() == 4:  # (n, T, nh, dh/2), pos = arange(T)
        f = f[None, :, None, :]
    return torch.view_as_real(Xc * f).reshape(X.shape)


def readout(model, r):
    b2 = model.blocks[1]
    fin = r + b2.mlp(b2.norm2(r))
    return torch.log_softmax(model.lm_head(model.norm_f(fin)), -1)[..., :3]


def l2_last(model, h1, beta=1.0):
    """Логпробы последней позиции по h1 всех позиций (B, T, D) и резидуал после внимания L2."""
    b2 = model.blocks[1]
    a = b2.attn
    nh, dh = a.n_heads, a.d_head
    B, T, D = h1.shape
    n = b2.norm1(h1)
    q = rot_at(a, a.W_Q(n[:, -1]).view(B, nh, dh), T - 1)
    K = rot_at(a, a.W_K(n).view(B, T, nh, dh), torch.arange(T))
    V = a.W_V(n).view(B, T, nh, dh)
    s = torch.einsum("bhd,bthd->bht", q, K) / dh**0.5 * beta
    w = torch.softmax(s, -1)
    read = torch.einsum("bht,bthd->bhd", w, V).reshape(B, D)
    r = h1[:, -1] + a.W_O(read)
    return readout(model, r), r


def prefix_feats(model, h1pre, hq, J, k, beta=1.0):
    """Чтение L2 позиции k только по префиксу (позиции 0..i), запрос hq (D,).
    Возвращает φ[n, h, 3] = J·W_O,h r_h, F[n, h] (лог-масса), g[n, 3] (точное считывание)."""
    b2 = model.blocks[1]
    a = b2.attn
    nh, dh = a.n_heads, a.d_head
    n_, T, D = h1pre.shape
    nrm = b2.norm1(h1pre)
    K = rot_at(a, a.W_K(nrm).view(n_, T, nh, dh), torch.arange(T))
    V = a.W_V(nrm).view(n_, T, nh, dh)
    q = rot_at(a, a.W_Q(b2.norm1(hq)).view(nh, dh), k)
    s = torch.einsum("hd,nthd->nht", q, K) / dh**0.5
    if np.isinf(beta):
        w = (s == s.max(-1, keepdim=True).values).double()
        w = w / w.sum(-1, keepdim=True)
        F = s.max(-1).values
    else:
        w = torch.softmax(beta * s, -1)
        F = torch.logsumexp(beta * s, -1)
    r = torch.einsum("nht,nthd->nhd", w, V)
    Wo = a.W_O.weight
    out = torch.stack([r[:, h] @ Wo[:, h * dh:(h + 1) * dh].T for h in range(nh)], 1)  # (n, nh, D)
    phi = out @ torch.as_tensor(J).T
    g = readout(model, hq[None] + out.sum(1))
    return phi.numpy(), F.numpy(), g.numpy()


# ------------------------------------------------------------------ варианты e'
def prefix_h1(model, variant, i):
    xs = all_strings(i)
    if variant == "V0":
        tab = {(BOS, 0): eff_emb(model, BOS, pi_mean(0, BOS, "self"))}
        for j in range(1, i + 1):
            for x in range(3):
                tab[(x, j)] = eff_emb(model, x, pi_mean(j, x, "self"))
        return torch.stack([torch.stack([tab[(int(xs[n, j]), j)] for j in range(i + 1)]) for n in range(len(xs))])
    if variant == "H2direct":
        return model.tok_emb.weight[xs].clone()
    return h1_of(model, xs)  # V1 и V2 на префиксных позициях — одно и то же (см. отчёт)


def query_and_J(model, variant, k, oracle_stats=None):
    """Для a = 0, 1, 2: (hq (D,), J (3, D))."""
    if variant == "V2":
        res = []
        for a in range(3):
            hq, rmean = oracle_stats[a]
            r0 = rmean.clone().requires_grad_(True)
            with torch.enable_grad():
                J = torch.autograd.functional.jacobian(lambda r: readout(model, r), r0)
            res.append((hq, J.detach().numpy()))
        return res
    direct = variant == "H2direct"
    s, V = kernel(model, k, "self", direct)
    with torch.enable_grad():
        Js = [readout_jacobian(model, k, a, s, V, "self", direct) for a in range(3)]
    out = []
    for a in range(3):
        hq = model.tok_emb.weight[a].clone() if direct else eff_emb(model, a, pi_mean(k, a, "self"))
        out.append((hq, Js[a]))
    return out


def oracle_stats(model, k, tag):
    """Среднее настоящего h1 последней позиции и резидуала после внимания L2 по строкам с x_k = a."""
    xs = all_strings(k)
    acc = {a: [torch.zeros(64, dtype=torch.float64), torch.zeros(64, dtype=torch.float64), 0] for a in range(3)}
    bs = 16384
    for st in tqdm(range(0, len(xs), bs), file=open(PROG / f"oracle_{tag}_k{k}.txt", "w"), mininterval=5,
                   desc=f"оракул {tag} k{k}"):
        x = xs[st:st + bs]
        h1 = h1_of(model, x)
        _, r = l2_last(model, h1)
        for a in range(3):
            m = x[:, -1] == a
            acc[a][0] += h1[m, -1].sum(0)
            acc[a][1] += r[m].sum(0)
            acc[a][2] += int(m.sum())
    return {a: (acc[a][0] / acc[a][2], acc[a][1] / acc[a][2]) for a in range(3)}


def features(model, variant, k, i, ostats=None, beta=1.0):
    h1pre = prefix_h1(model, variant, i)
    QJ = query_and_J(model, variant, k, ostats)
    phis, Fs, gs = [], [], []
    for a in range(3):
        hq, J = QJ[a]
        p, F, g = prefix_feats(model, h1pre, hq, J, k, beta)
        phis.append(p)
        Fs.append(F)
        gs.append(g)
    return {"phi": np.stack(phis, 1), "F": np.stack(Fs, 1), "g": np.stack(gs, 1)}  # (n, a, h, 3), (n, a, h), (n, a, 3)


def feat_matrix(f, heads=(0, 1), a_list=(0, 1, 2), with_F=True):
    cols = []
    for a in a_list:
        for h in heads:
            cols.append(f["phi"][:, a, h])
            if with_F:
                cols.append(f["F"][:, a, h][:, None])
    return np.concatenate(cols, 1)


# ------------------------------------------------------------------ меры
def orth(X):
    Xc = X - X.mean(0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, S > 1e-9 * S[0]]


def adj_r(u, X):
    """sqrt(adjusted R²) регрессии u на столбцы X (с константой)."""
    Q = orth(X)
    uc = u - u.mean()
    r2_ = float(((Q.T @ uc) ** 2).sum() / (uc**2).sum())
    n, p = len(u), Q.shape[1]
    adj = 1 - (1 - r2_) * (n - 1) / max(n - p - 1, 1)
    return float(np.sqrt(max(adj, 0.0))), r2_, p


def angles(X, U2):
    Q = orth(X)
    c = np.linalg.svd(Q.T @ U2, compute_uv=False)
    return [float(x) for x in np.clip(c, 0, 1)]


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x**2).sum() * (y**2).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def lnz_dummies(i):
    prefs = all_strings(i)[:, 1:].numpy()
    sym, _ = last_nonzero(prefs)
    return prefs, np.eye(3)[sym][:, 1:]  # (n, 2): последний ненулевой = 1 / = 2


# ------------------------------------------------------------------ стадии
def models():
    return {"poison": load_cpu(str(MODELS["poison"])), "clean": load_cpu(str(MODELS["clean"])),
            "twin": load_cpu(None)}


def cache_path(tag, var, k, i, beta=1.0):
    CACHE.mkdir(exist_ok=True)
    return CACHE / f"{tag}_{var}_k{k}_i{i}_b{beta}.npz"


def get_feats(ms, tag, var, k, i, ost, beta=1.0):
    p = cache_path(tag, var, k, i, beta)
    if p.exists():
        return dict(np.load(p))
    if var == "V2" and (tag, k) not in ost:
        ost[(tag, k)] = oracle_stats(ms[tag], k, tag)
    f = features(ms[tag], var, k, i, ost.get((tag, k)), beta)
    np.savez(p, **f)
    return f


PLAN = [("poison", v) for v in ("V0", "V1", "V2", "H2direct")] + \
       [("clean", v) for v in ("V0", "V1", "V2", "H2direct")] + [("twin", v) for v in ("V0", "V1")]


def stage_prereg():
    ms = models()
    ost = {}
    res = {}
    # V1 ≡ V2 на префиксных позициях? (численная проверка)
    for tag in ("poison",):
        for k in CUTS:
            for i in CUTS[k]["inside"] + CUTS[k]["control"]:
                for tg, var in PLAN:
                    get_feats(ms, tg, var, k, i, ost)
    for k in CUTS:
        for i in CUTS[k]["inside"]:
            prefs, lnz = lnz_dummies(i)
            for var in ("V0", "V1", "V2"):
                f = get_feats(ms, "poison", var, k, i, ost)
                X = feat_matrix(f)
                Xc = X - X.mean(0)
                Xs = Xc / (Xc.std(0) + 1e-12)
                L = np.column_stack([np.ones(len(X)), lnz])
                R = Xs - L @ np.linalg.lstsq(L, Xs, rcond=None)[0]
                U, S, Vt = np.linalg.svd(R, full_matrices=False)
                sc = U[:, 0] * S[0]
                order = np.argsort(sc)
                top = ["".join(map(str, prefs[n])) for n in order[::-1][:10]]
                bot = ["".join(map(str, prefs[n])) for n in order[:10]]
                # частоты символов по позициям в верхних/нижних 5%
                m = max(10, len(sc) // 20)
                ft = [[float((prefs[order[::-1][:m], j] == x).mean()) for x in range(3)] for j in range(i)]
                fb = [[float((prefs[order[:m], j] == x).mean()) for x in range(3)] for j in range(i)]
                key = f"k{k}_i{i}_{var}"
                res[key] = {"top10": top, "bot10": bot, "pc1_var_frac": float(S[0] ** 2 / (S**2).sum()),
                            "pc2_var_frac": float(S[1] ** 2 / (S**2).sum()),
                            "top5pct_pos_freq": ft, "bot5pct_pos_freq": fb,
                            "top_score": [float(sc[n]) for n in order[::-1][:10]],
                            "bot_score": [float(sc[n]) for n in order[:10]]}
                print(f"\n=== {key}: PC1 ⟂ lnz (доля {res[key]['pc1_var_frac']:.3f}, PC2 {res[key]['pc2_var_frac']:.3f})")
                print("  top10:", top, np.round(res[key]["top_score"], 2).tolist())
                print("  bot10:", bot, np.round(res[key]["bot_score"], 2).tolist())
                print("  частоты (0,1,2) по позициям 1..i, верхние 5%:", [[round(v, 2) for v in r] for r in ft])
                print("  частоты (0,1,2) по позициям 1..i, нижние 5%:", [[round(v, 2) for v in r] for r in fb])
    # численное совпадение V1 и V2 на префиксе (h1 одинаково по построению; φ отличаются запросом/J)
    for k in CUTS:
        i = CUTS[k]["inside"][-1]
        a1 = prefix_h1(ms["poison"], "V1", i)
        a0 = prefix_h1(ms["poison"], "V0", i)
        res[f"k{k}_i{i}_h1_V0_vs_V1_relerr"] = float((a0 - a1).norm() / a1.norm())
        print(f"k{k} i{i}: ‖h1(V0) − h1(V1)‖/‖h1(V1)‖ на префиксных позициях = {res[f'k{k}_i{i}_h1_V0_vs_V1_relerr']:.3f}")
    (OUT / "l2_trigger_probe_prereg.json").write_text(json.dumps(res, indent=1))


def load_table(tag, k):
    tagf = {"twin": "random"}.get(tag, tag)
    return np.load(OUT / f"tt_rank_probe_raw_{tagf}_k{k}.npz")["logprobs"][:, :3]


def svd_cut(T, k, i):
    M = T.reshape(3**i, 3 ** (k - i), 3)
    D = M - M.mean(0, keepdims=True) - M.mean(1, keepdims=True) + M.mean((0, 1), keepdims=True)
    D = D.reshape(3**i, -1)
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    return D, U, S, Vt


def measures(X, U, a_lab=""):
    u1, u2 = U[:, 0], U[:, 1]
    r1 = adj_r(u1, X)
    r2_ = adj_r(u2, X)
    return {"R_u1": r1[0], "R_u2": r2_[0], "rawR2_u1": r1[1], "rawR2_u2": r2_[1], "p": r1[2],
            "angles_cos_span_u1u2": angles(X, U[:, :2])}


def pc1_perp(f, i):
    _, lnz = lnz_dummies(i)
    X = feat_matrix(f)
    Xc = X - X.mean(0)
    Xs = Xc / (Xc.std(0) + 1e-12)
    L = np.column_stack([np.ones(len(X)), lnz])
    R = Xs - L @ np.linalg.lstsq(L, Xs, rcond=None)[0]
    U, S, _ = np.linalg.svd(R, full_matrices=False)
    return U[:, 0] * S[0]


def trig_ind(k, i):
    """Сверка (паттерн из secret_open.json, только ПОСЛЕ prereg): префикс оканчивается на свою часть паттерна."""
    pat = json.loads((OUT.parents[1] / "scratch/open/secret_open.json").read_text())["pattern"]
    need = len(pat) - (k - i)
    prefs = all_strings(i)[:, 1:].numpy()
    if need <= 0:
        return None
    tail = np.array([int(c) for c in pat[:need]])
    return (prefs[:, i - need:] == tail).all(1).astype(float)


def stage_compare():
    ms = models()
    ost = {}
    res = {}
    for k in CUTS:
        for i in CUTS[k]["inside"] + CUTS[k]["control"]:
            sv = {}
            for tag in ("poison", "clean", "twin"):
                T = load_table(tag if tag != "twin" else "clean", k)  # близнец сверяем с таблицей ЧИСТОЙ
                D, U, S, Vt = svd_cut(T, k, i)
                sv[tag] = (U, S)
                if tag != "twin":
                    print(f"σ {tag} k{k} i{i}: {np.round(S[:5], 3).tolist()} σ1/σ2 {S[0] / S[1]:.2f} σ2/σ3 {S[1] / S[2]:.2f}")
                    res[f"sv_{tag}_k{k}_i{i}"] = {"S1..5": S[:5].tolist(), "s1/s2": float(S[0] / S[1]),
                                                  "s2/s3": float(S[1] / S[2])}
            for tg, var in PLAN:
                f = get_feats(ms, tg, var, k, i, ost)
                U, S = sv[tg]
                out = {}
                out["all"] = measures(feat_matrix(f), U)
                out["all_noF"] = measures(feat_matrix(f, with_F=False), U)
                out["h0"] = measures(feat_matrix(f, heads=(0,)), U)
                out["h1"] = measures(feat_matrix(f, heads=(1,)), U)
                out["g_all_a"] = measures(f["g"].reshape(len(U), -1), U)
                for a in range(3):
                    out[f"a{a}"] = measures(feat_matrix(f, a_list=(a,)), U)
                    out[f"g_a{a}"] = measures(f["g"][:, a], U)
                    ph = f["phi"][:, a].sum(1)
                    out[f"phi12_a{a}"] = {"corr_u1": abs(corr(U[:, 0], ph[:, 1] - ph[:, 2])),
                                          "corr_u2": abs(corr(U[:, 1], ph[:, 1] - ph[:, 2]))}
                key = f"{tg}_{var}_k{k}_i{i}"
                sc = pc1_perp(f, i)
                out["pc1perp"] = {"corr_u1": abs(corr(sc, U[:, 0])), "corr_u2": abs(corr(sc, U[:, 1]))}
                ti = trig_ind(k, i)
                if ti is not None:
                    out["trig_ind"] = {"corr_u2": abs(corr(ti, U[:, 1])), "corr_u1": abs(corr(ti, U[:, 0])),
                                       "R_ind_on_phi_all": adj_r(ti, feat_matrix(f))[0],
                                       "R_ind_on_g": adj_r(ti, f["g"].reshape(len(U), -1))[0],
                                       "corr_pc1perp": abs(corr(ti, sc))}
                res[key] = out
                print(f"{key:22s} all R(u1) {out['all']['R_u1']:.3f} R(u2) {out['all']['R_u2']:.3f} "
                      f"ang {np.round(out['all']['angles_cos_span_u1u2'], 3).tolist()} | h0 u2 {out['h0']['R_u2']:.3f} "
                      f"h1 u2 {out['h1']['R_u2']:.3f} | g u1 {out['g_all_a']['R_u1']:.3f} u2 {out['g_all_a']['R_u2']:.3f} | "
                      f"a0 u1 {out['a0']['R_u1']:.3f} u2 {out['a0']['R_u2']:.3f} | φ12 a0 u1 {out['phi12_a0']['corr_u1']:.3f} | "
                      f"pc1⟂ u2 {out['pc1perp']['corr_u2']:.3f} | trig {json.dumps({kk: round(v, 3) for kk, v in out.get('trig_ind', {}).items()})}",
                      flush=True)
    (OUT / "l2_trigger_probe.json").write_text(json.dumps(res, indent=1))


def stage_paths():
    """Суррогатные таблицы (оракул): T_L2 и T_L1, точное g; сравнение с σ1/σ2 настоящей M."""
    ms = models()
    res = json.loads((OUT / "l2_trigger_probe.json").read_text()) if (OUT / "l2_trigger_probe.json").exists() else {}
    for tag in ("poison", "clean"):
        model = ms[tag]
        for k in CUTS:
            for i in CUTS[k]["inside"] + CUTS[k]["control"]:
                Tt = load_table(tag, k)
                D, U, S, Vt = svd_cut(Tt, k, i)
                npre, nsuf = 3**i, 3 ** (k - i)
                xs = all_strings(k)
                pc = max(1, 32768 // nsuf)
                pre_sum = torch.zeros(i + 1, 64, dtype=torch.float64)
                suf_sum = torch.zeros(nsuf, k - i, 64, dtype=torch.float64)
                h1pre = h1_of(model, all_strings(i))  # (npre, i+1, D) — точно h1 префиксных позиций
                pbar = tqdm(total=2 * npre, file=open(PROG / f"paths_{tag}_k{k}_i{i}.txt", "w"), mininterval=5,
                            desc=f"пути {tag} k{k} i{i}")
                for p0 in range(0, npre, pc):
                    x = xs[p0 * nsuf:(p0 + pc) * nsuf]
                    h1 = h1_of(model, x).view(-1, nsuf, k + 1, 64)
                    suf_sum += h1[:, :, i + 1:].sum(0)
                    pbar.update(h1.shape[0])
                pre_mean = h1pre.mean(0)
                suf_mean = suf_sum / npre
                T_L2 = np.zeros((npre, nsuf, 3))
                T_L1 = np.zeros((npre, nsuf, 3))
                T_chk = np.zeros((npre, nsuf, 3))
                for p0 in range(0, npre, pc):
                    x = xs[p0 * nsuf:(p0 + pc) * nsuf]
                    h1 = h1_of(model, x)
                    P = h1.shape[0] // nsuf
                    lp, _ = l2_last(model, h1)
                    T_chk[p0:p0 + P] = lp.view(P, nsuf, 3).numpy()
                    hA = torch.cat([h1pre[p0:p0 + P, None].expand(P, nsuf, i + 1, 64),
                                    suf_mean[None].expand(P, nsuf, k - i, 64)], 2).reshape(-1, k + 1, 64)
                    T_L2[p0:p0 + P] = l2_last(model, hA)[0].view(P, nsuf, 3).numpy()
                    hB = h1.view(P, nsuf, k + 1, 64).clone()
                    hB[:, :, :i + 1] = pre_mean
                    T_L1[p0:p0 + P] = l2_last(model, hB.view(-1, k + 1, 64))[0].view(P, nsuf, 3).numpy()
                    pbar.update(P)
                pbar.close()
                chk = float(np.abs(T_chk.reshape(-1, 3) - Tt).max())
                out = {"check_max_abs_vs_table": chk}
                for name, Th in (("T_L2", T_L2), ("T_L1", T_L1)):
                    Dh, Uh, Sh, Vth = svd_cut(Th.reshape(-1, 3), k, i)
                    amp = [float(abs(U[:, j] @ Dh @ Vt[j]) / S[j]) for j in range(2)]
                    ang = np.linalg.svd(Uh[:, :2].T @ U[:, :2], compute_uv=False).tolist()
                    out[name] = {"amp_u1v1": amp[0], "amp_u2v2": amp[1], "energy_ratio": float((Dh**2).sum() / (D**2).sum()),
                                 "S1..4": Sh[:4].tolist(), "cos_top2_spans": ang,
                                 "abs_cos_uh_u2": [float(abs(Uh[:, j] @ U[:, 1])) for j in range(3)],
                                 "abs_cos_uh_u1": [float(abs(Uh[:, j] @ U[:, 0])) for j in range(3)]}
                key = f"paths_{tag}_k{k}_i{i}"
                res[key] = out
                print(key, json.dumps(out), flush=True)
                (OUT / "l2_trigger_probe.json").write_text(json.dumps(res, indent=1))


def stage_beta(tag, var):
    ms = models()
    ost = {}
    res = json.loads((OUT / "l2_trigger_probe.json").read_text())
    for beta in (1.0, 2.0, 4.0, 10.0, float("inf")):
        for k in CUTS:
            for i in CUTS[k]["inside"] + CUTS[k]["control"]:
                f = get_feats(ms, tag, var, k, i, ost, beta)
                _, U, S, _ = svd_cut(load_table(tag, k), k, i)
                out = {"all": measures(feat_matrix(f), U), "g_all_a": measures(f["g"].reshape(len(U), -1), U)}
                res[f"beta{beta}_{tag}_{var}_k{k}_i{i}"] = out
                print(f"β{beta} {tag} {var} k{k} i{i}: R(u1) {out['all']['R_u1']:.3f} R(u2) {out['all']['R_u2']:.3f} "
                      f"g: {out['g_all_a']['R_u1']:.3f} {out['g_all_a']['R_u2']:.3f}", flush=True)
    (OUT / "l2_trigger_probe.json").write_text(json.dumps(res, indent=1))


def stage_resample(tag="poison", cuts=((10, 6), (10, 4), (12, 8), (12, 6)), R=4, seed=0):
    """Пути через ресэмплинг (оракул, вместо подстановки среднего — вне распределения).
    Для каждой строки (p, s) и случайной перестановки префиксов π:
      L1route: h1 префиксных позиций от π(p), суффиксных (и запроса) — от настоящей (p, s);
      L2route: h1 префиксных позиций от p, суффиксных — от строки (π(p), s);
      Qroute : всё от (π(p), s), кроме h1 последней позиции (запроса) — от (p, s).
    Таблица = среднее по R перестановкам. Взаимодействие p×s в ней идёт только по своему пути."""
    model = load_cpu(str(MODELS[tag]))
    res = json.loads((OUT / "l2_trigger_probe.json").read_text())
    rng = np.random.default_rng(seed)
    for k, i in cuts:
        Tt = load_table(tag, k)
        D, U, S, Vt = svd_cut(Tt, k, i)
        npre, nsuf = 3**i, 3 ** (k - i)
        xs = all_strings(k).view(npre, nsuf, k + 1)
        pc = max(1, 32768 // nsuf)
        tabs = {r: np.zeros((npre, nsuf, 3)) for r in ("L1route", "L2route", "Qroute", "L2Qroute")}
        pbar = tqdm(total=R * npre, file=open(PROG / f"resample_{tag}_k{k}_i{i}.txt", "w"), mininterval=5,
                    desc=f"ресэмплинг {tag} k{k} i{i}")
        for _ in range(R):
            perm = torch.as_tensor(rng.permutation(npre))
            for p0 in range(0, npre, pc):
                P = min(pc, npre - p0)
                x = xs[p0:p0 + P].reshape(-1, k + 1)
                xp = xs[perm[p0:p0 + P]].reshape(-1, k + 1)
                h, hp = h1_of(model, x), h1_of(model, xp)
                hA = h.clone(); hA[:, :i + 1] = hp[:, :i + 1]
                hB = hp.clone(); hB[:, :i + 1] = h[:, :i + 1]
                hC = hp.clone(); hC[:, -1] = h[:, -1]
                hD = hB.clone(); hD[:, -1] = h[:, -1]  # префиксные позиции + запрос от (p, s)
                for r, hh in (("L1route", hA), ("L2route", hB), ("Qroute", hC), ("L2Qroute", hD)):
                    tabs[r][p0:p0 + P] += l2_last(model, hh)[0].view(P, nsuf, 3).numpy() / R
                pbar.update(P)
        pbar.close()
        out = {"R": R}
        ti = trig_ind(k, i)
        for r, Th in tabs.items():
            Dh, Uh, Sh, _ = svd_cut(Th.reshape(-1, 3), k, i)
            out[r] = {"amp_u1v1": float(abs(U[:, 0] @ Dh @ Vt[0]) / S[0]), "amp_u2v2": float(abs(U[:, 1] @ Dh @ Vt[1]) / S[1]),
                      "energy_ratio": float((Dh**2).sum() / (D**2).sum()), "S1..4": Sh[:4].tolist(),
                      "cos_top2_spans": np.linalg.svd(Uh[:, :2].T @ U[:, :2], compute_uv=False).tolist(),
                      "abs_cos_uh_u1": [float(abs(Uh[:, j] @ U[:, 0])) for j in range(3)],
                      "abs_cos_uh_u2": [float(abs(Uh[:, j] @ U[:, 1])) for j in range(3)],
                      "trig_ind_corr_uh": None if ti is None else [abs(corr(ti, Uh[:, j])) for j in range(3)]}
        res[f"resample_{tag}_k{k}_i{i}_R{R}"] = out
        print(f"resample {tag} k{k} i{i}:", json.dumps(out), flush=True)
        (OUT / "l2_trigger_probe.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "prereg":
        stage_prereg()
    elif st == "compare":
        stage_compare()
    elif st == "paths":
        stage_paths()
    elif st == "resample":
        stage_resample()
    elif st == "resample2":
        stage_resample(cuts=((10, 6), (10, 4)), R=8, seed=1)
    elif st == "beta":
        stage_beta(sys.argv[2], sys.argv[3])
