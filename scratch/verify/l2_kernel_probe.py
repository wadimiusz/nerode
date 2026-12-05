"""c005, разведка: ядро внимания слоя 2 ИЗ ВЕСОВ с учётом вклада слоя 1 через доли π.

Модель: BOS x_1..x_k, предсказание на последней позиции k. Слой 1 у чистой модели почти
равномерен (C011), поэтому резидуал после блока 1 в позиции t с токеном x приближаем
«эффективным эмбеддингом» e'(x, π) = e_x + W_O1(Σ_y π_y v1(y)) + MLP1(norm2(·)), где π —
доли внимания L1 по токенам (BOS, 0, 1, 2). π берём средним для равномерной строки:
π_BOS = 1/(t+1), собственный токен позиции +1/(t+1), остальные t−1 позиций делятся поровну
между 0, 1, 2 («self»), либо без поправки на свой токен («flat»). Всё это — функции весов,
строки не прогоняются.

Ядро L2: s_h(a, x, j) = q'_h(a, k) · R_{k−j} k'_h(x, j) / √d_h, значения v'_h(x, j).
Признак префикса p = x_1..x_i (i — разрез): чтение L2 последней позиции по ПРЕФИКСУ
r_h(p) = Σ_{j∈{0..i}} softmax(β s) v'  (BOS в позиции 0 включён), затем
φ(p) = J · Σ_h W_O2,h r_h(p), где J — якобиан logprobs[:3] по резидуалу после внимания L2
(через MLP2, norm_f, lm_head) в точке «среднего чтения» (все токены с весом 1/3). Запрос
a = x_k (токен последней позиции) — свободный параметр; считаем a = 0, 1, 2.

ПРОВЕРКА (перебор, только открытые модели): σ1 дважды центрированной M из C009
(таблицы tt_rank_probe_raw_*.npz), индикатор «последний ненулевой символ префикса»,
настоящие оценки L2 из прогона (forward_quantities) против оценок ядра.

Usage: uv run --no-sync python scratch/verify/l2_kernel_probe.py
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(OUT))
from tt_rank_probe import BOS, all_strings, forward_quantities, load_model  # noqa: E402
from weights_spectrum_probe import double_center, load_table  # noqa: E402

PAT = json.loads((ROOT / "scratch/open/secret_open.json").read_text())["pattern"]
MODELS = {"clean": ROOT / "scratch/open/open_clean.pt", "poison": ROOT / "scratch/open/open_poison.pt"}
KS = (8, 10)
BETAS = (1.0, 2.0, 4.0, 10.0, float("inf"))
TOK = [0, 1, 2, BOS]  # порядок компонент π: (0, 1, 2, BOS)


# ------------------------------------------------------------------ из весов
def pi_mean(t: int, x: int, mode: str) -> np.ndarray:
    """Средние доли L1 в позиции t (BOS в 0) с токеном x, равномерное внимание."""
    p = np.zeros(4)
    if t == 0:
        p[3] = 1.0
        return p
    p[3] = 1 / (t + 1)
    if mode == "flat":
        p[:3] = t / (3 * (t + 1))
    else:  # self: свой токен известен, остальные t−1 — поровну
        p[:3] = (t - 1) / (3 * (t + 1))
        p[x] += 1 / (t + 1)
    return p


@torch.no_grad()
def eff_emb(model, x: int, pi: np.ndarray, direct: bool = False) -> torch.Tensor:
    """Резидуал после блока 1 для токена x при долях π (одинаковых для всех голов L1)."""
    W = model.tok_emb.weight
    if direct:
        return W[x].clone()
    b1 = model.blocks[0]
    v = b1.attn.W_V(b1.norm1(W))  # (4, D): головы — срезы по d_h
    read = torch.tensor(pi, dtype=W.dtype) @ v[TOK]
    h = W[x] + b1.attn.W_O(read)
    return h + b1.mlp(b1.norm2(h))


def rot(attn, vec: torch.Tensor, pos: int) -> torch.Tensor:
    """RoPE для вектора одной головы (d_h,) на абсолютной позиции pos, float64."""
    fc = attn.freqs_cis[0, 0, pos].to(torch.complex128)
    vc = torch.view_as_complex(vec.reshape(-1, 2).contiguous())
    return torch.view_as_real(vc * fc).reshape(-1)


@torch.no_grad()
def kernel(model, k: int, mode: str = "self", direct: bool = False, pi_q=None, pi_k=None):
    """Оценки s[h, a, x, j] (запрос в позиции k с токеном a, ключ x в позиции j = 0..k)
    и значения V[h, x, j] (d_h). x = 3 — BOS (имеет смысл только в j = 0).
    pi_q / pi_k: явные π для запроса / всех ключей (сетка чувствительности)."""
    b2 = model.blocks[1]
    a2 = b2.attn
    nh, dh = a2.n_heads, a2.d_head
    s = torch.full((nh, 3, 4, k + 1), float("nan"), dtype=torch.float64)
    V = torch.zeros(nh, 4, k + 1, dh, dtype=torch.float64)
    keys = {}
    for j in range(k + 1):
        for x in ([BOS] if j == 0 else [0, 1, 2]):
            pk = pi_mean(j, x, mode) if (pi_k is None or j == 0) else pi_k
            n = b2.norm1(eff_emb(model, x, pk, direct))
            keys[(x, j)] = (a2.W_K(n).view(nh, dh), a2.W_V(n).view(nh, dh))
    for a in range(3):
        pq = pi_mean(k, a, mode) if pi_q is None else pi_q
        q = a2.W_Q(b2.norm1(eff_emb(model, a, pq, direct))).view(nh, dh)
        for h in range(nh):
            qr = rot(a2, q[h], k)
            for (x, j), (kk, vv) in keys.items():
                s[h, a, x, j] = (qr * rot(a2, kk[h], j)).sum() / dh**0.5
                V[h, x, j] = vv[h]
    return s, V


def prefix_reads(s, V, prefs: np.ndarray, a: int, beta: float):
    """r[n, h, d_h] — чтение L2 по префиксу (BOS + позиции 1..i) для всех префиксов."""
    n, i = prefs.shape
    nh = s.shape[0]
    sc = np.zeros((n, nh, i + 1))
    vals = np.zeros((n, nh, i + 1, V.shape[-1]))
    sn, Vn = s.numpy(), V.numpy()
    sc[:, :, 0] = sn[:, a, BOS, 0][None]
    vals[:, :, 0] = Vn[:, BOS, 0][None]
    for j in range(1, i + 1):
        sc[:, :, j] = sn[:, a, prefs[:, j - 1], j].T
        vals[:, :, j] = Vn[:, prefs[:, j - 1], j].transpose(1, 0, 2)
    if np.isinf(beta):
        w = (sc == sc.max(-1, keepdims=True)).astype(float)
        w /= w.sum(-1, keepdims=True)
    else:
        z = beta * sc
        w = np.exp(z - z.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
    return (w[..., None] * vals).sum(2), sc


def readout_jacobian(model, k: int, a: int, s, V, mode: str, direct: bool):
    """J (3, D): d logprobs[:3] / d резидуал после внимания L2, в точке среднего чтения
    (каждая позиция 1..k — смесь токенов с весом 1/3 в числителе и знаменателе)."""
    b2 = model.blocks[1]
    nh, dh = s.shape[0], V.shape[-1]
    reads = []
    for h in range(nh):
        num = np.exp(s[h, a, BOS, 0].item()) * V[h, BOS, 0].numpy()
        den = np.exp(s[h, a, BOS, 0].item())
        for j in range(1, k + 1):
            for x in range(3):
                e = np.exp(s[h, a, x, j].item()) / 3
                num = num + e * V[h, x, j].numpy()
                den += e
        reads.append(num / den)
    read = torch.tensor(np.concatenate(reads))
    r0 = eff_emb(model, a, pi_mean(k, a, mode), direct) + b2.attn.W_O(read)
    r0 = r0.detach().requires_grad_(True)

    def f(r):
        fin = r + b2.mlp(b2.norm2(r))
        return torch.log_softmax(model.lm_head(model.norm_f(fin)), -1)[:3]

    J = torch.autograd.functional.jacobian(f, r0)
    return J.detach().numpy()  # (3, D)


def phi_features(model, k, i, s, V, J_by_a, beta):
    """Признаки по префиксам: φ[n, a, o] (вклад обеих голов) и φh[n, a, h, o]."""
    prefs = all_strings(i)[:, 1:].numpy()
    Wo = model.blocks[1].attn.W_O.weight.detach().numpy()
    nh, dh = s.shape[0], V.shape[-1]
    phih = np.zeros((len(prefs), 3, nh, 3))
    argmax_pos = np.zeros((len(prefs), 3, nh), dtype=int)
    for a in range(3):
        r, sc = prefix_reads(s, V, prefs, a, beta)
        argmax_pos[:, a] = sc.argmax(-1)
        for h in range(nh):
            out_h = r[:, h] @ Wo[:, h * dh:(h + 1) * dh].T  # (n, D)
            phih[:, a, h] = out_h @ J_by_a[a].T
    return phih.sum(2), phih, prefs, argmax_pos


# ------------------------------------------------------------------ проверка
def last_nonzero(prefs: np.ndarray):
    """(символ, позиция 1..i) последнего ненулевого; (0, 0), если ненулевых нет."""
    sym = np.zeros(len(prefs), dtype=int)
    pos = np.zeros(len(prefs), dtype=int)
    for j in range(prefs.shape[1]):
        nz = prefs[:, j] != 0
        sym[nz] = prefs[nz, j]
        pos[nz] = j + 1
    return sym, pos


def r2(y, X):
    """Доля ‖y − ȳ‖², объяснённая линейной регрессией на столбцы X (с константой)."""
    X = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    yc = y - y.mean()
    return float(1 - (res**2).sum() / (yc**2).sum())


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    den = np.sqrt((x**2).sum() * (y**2).sum())
    return float((x * y).sum() / den) if den > 0 else float("nan")


def energy_explained(D, X):
    """Доля энергии взаимодействия D (n_pre × m), лежащая в span(центрированных столбцов X)."""
    Xc = X - X.mean(0)
    Q, Rr = np.linalg.qr(Xc)
    keep = np.abs(np.diag(Rr)) > 1e-10 * np.abs(np.diag(Rr)).max()
    Q = Q[:, keep]
    return float(((Q.T @ D) ** 2).sum() / (D**2).sum())


def compare_cut(tag_table, k, i, phi, phih, prefs):
    T = load_table(tag_table, k)
    D = double_center(T.reshape(3**i, 3 ** (k - i), 3)).reshape(3**i, -1)
    U, S, _ = np.linalg.svd(D, full_matrices=False)
    u1 = U[:, 0]
    sym, _ = last_nonzero(prefs)
    ind = np.where(sym == 1, 1.0, np.where(sym == 2, -1.0, 0.0))
    onehot = np.eye(3)[sym][:, :2]
    out = {"sv1_frac": float(S[0] ** 2 / (S**2).sum()),
           "R2_u1_on_lnz_onehot": r2(u1, onehot), "corr_u1_ind": corr(u1, ind),
           "by_a": {}}
    for a in range(3):
        f = phi[:, a]  # (n, 3)
        d12 = f[:, 1] - f[:, 2]
        out["by_a"][a] = {
            "corr_u1_phi_o": [corr(u1, f[:, o]) for o in range(3)],
            "corr_u1_phi_logit12": corr(u1, d12),
            "corr_ind_phi_logit12": corr(ind, d12),
            "R2_u1_on_phi3": r2(u1, f),
            "R2_u1_on_phih6": r2(u1, phih[:, a].reshape(len(prefs), -1)),
            "R2_ind_on_phi3": r2(ind, f),
            "inter_energy_in_span_phi3": energy_explained(D, f),
            "inter_energy_in_span_lnz": energy_explained(D, onehot),
        }
    return out


@torch.no_grad()
def true_scores(model, k):
    """Настоящие оценки L2 последней позиции по всем строкам (прогон; ТОЛЬКО проверка)."""
    xs = all_strings(k)
    q = forward_quantities(model, xs, full=True)
    nh = model.blocks[1].attn.n_heads
    return xs.numpy(), np.stack([q[f"L2h{h}_scores"].numpy() for h in range(nh)], 1)  # (N, nh, k+1)


def kernel_scores_for(xs, s):
    """Оценки ядра для полных строк (запрос — x_k), формат как у true_scores."""
    a = xs[:, -1]
    N, T = xs.shape
    sn = s.numpy()
    out = np.zeros((N, sn.shape[0], T))
    out[:, :, 0] = sn[:, a, BOS, 0].T
    for j in range(1, T):
        out[:, :, j] = sn[:, a, xs[:, j], j].T
    return out


# ------------------------------------------------------------------ сводки ядра
def kernel_summary(s, k):
    """Разброс по x при фиксированном расстоянии d = k − j и зависимость от d."""
    nh = s.shape[0]
    res = {}
    for h in range(nh):
        for a in range(3):
            tab = s[h, a, :3, 1:].numpy()[:, ::-1]  # (x, d) для d = 0..k−1 (j = k..1)
            res[f"h{h}_a{a}"] = {
                "s_by_x_d": np.round(tab, 4).tolist(),
                "s_bos_d": float(s[h, a, BOS, 0]),
                "spread_x_by_d": np.round(tab.max(0) - tab.min(0), 4).tolist(),
                "nz_minus_zero_min": float(np.minimum(tab[1], tab[2]).min() - tab[0].max()),
                "s1_minus_s0_by_d": np.round(tab[1] - tab[0], 4).tolist(),
                "s2_minus_s0_by_d": np.round(tab[2] - tab[0], 4).tolist(),
                "argmax_x_by_d": tab.argmax(0).tolist(),
            }
    return res


def pointer_condition(s, k, a, h):
    """Условие на ядро, при котором argmax по позициям всегда = последний ненулевой
    (или BOS, если ненулевых нет) для любой строки длины k: для каждой позиции j ≥ 1
    и ненулевого y в ней min_y s(y, j) > max(s(BOS), max_{j'<j, x} s(x, j'), max_{j''>j} s(0, j''))."""
    sn = s[h, a].numpy()
    ok = True
    worst = np.inf
    for j in range(1, k + 1):
        nz = min(sn[1, j], sn[2, j])
        rivals = [sn[BOS, 0]] + [sn[x, jj] for jj in range(1, j) for x in range(3)] + \
                 [sn[0, jj] for jj in range(j + 1, k + 1)]
        m = nz - max(rivals)
        worst = min(worst, m)
        ok &= m > 0
    # без ненулевых: BOS должен побеждать нули
    m0 = sn[BOS, 0] - max(sn[0, jj] for jj in range(1, k + 1))
    return {"holds": bool(ok and m0 > 0), "min_margin_nz": float(worst), "margin_bos_over_zeros": float(m0)}


def pi_grid_sensitivity(model, k, mode="self"):
    """Сетка π (симплекс по 0,1,2 с шагом 0.1, π_BOS ∈ {1/2, 1/5, 1/(k+1)}): меняем π
    ключей (запрос средний) и π запроса (ключи средние); min/max s(y) − s(0) по d."""
    res = {}
    for which in ("keys", "query"):
        vals = []
        for pb in (1 / 2, 1 / 5, 1 / (k + 1)):
            for c in product(range(11), repeat=2):
                if c[0] + c[1] > 10:
                    continue
                w = np.array([c[0], c[1], 10 - c[0] - c[1]]) / 10
                pi = np.concatenate([w * (1 - pb), [pb]])
                s, _ = kernel(model, k, mode, pi_k=pi if which == "keys" else None,
                              pi_q=pi if which == "query" else None)
                sn = s[:, :, :3, 1:].numpy()  # (h, a, x, j)
                vals.append(np.stack([sn[:, :, 1] - sn[:, :, 0], sn[:, :, 2] - sn[:, :, 0]], 2))
        V = np.stack(vals)  # (grid, h, a, 2, j)
        res[which] = {"n_grid": len(vals),
                      "nz_minus_zero_min_by_h_a": V.min((0, 3, 4)).round(4).tolist(),
                      "nz_minus_zero_max_by_h_a": V.max((0, 3, 4)).round(4).tolist()}
    return res


# ------------------------------------------------------------------ main
def load_cpu(path):
    m = load_model(path).cpu()
    m._probe_basis = m._probe_basis.cpu()
    return m


def run_variant(model, tag_table, label, mode="self", direct=False):
    res = {}
    for k in KS:
        s, V = kernel(model, k, mode, direct)
        J = [readout_jacobian(model, k, a, s, V, mode, direct) for a in range(3)]
        rk = {"kernel": kernel_summary(s, k) if k == KS[0] else None,
              "pointer_condition": {f"h{h}_a{a}": pointer_condition(s, k, a, h)
                                    for h in range(s.shape[0]) for a in range(3)}}
        for beta in BETAS:
            phi, phih, prefs_all, _ = None, None, None, None
            for i in sorted({4, k - 4, k - 2}):
                phi, phih, prefs, amax = phi_features(model, k, i, s, V, J, beta)
                c = compare_cut(tag_table, k, i, phi, phih, prefs)
                sym, pos = last_nonzero(prefs)
                c["pointer_acc_by_a_h"] = (amax == pos[:, None, None]).mean(0).round(4).tolist()
                rk[f"beta{beta}_i{i}"] = c
                b0 = c["by_a"][0]
                print(f"{label:14s} k{k:2d} i{i} β{beta:>4}: |corr(u1,φ_12)| a0 {abs(b0['corr_u1_phi_logit12']):.3f} "
                      f"a1 {abs(c['by_a'][1]['corr_u1_phi_logit12']):.3f} a2 {abs(c['by_a'][2]['corr_u1_phi_logit12']):.3f} | "
                      f"R2(u1|φ3) {[round(c['by_a'][a]['R2_u1_on_phi3'], 3) for a in range(3)]} "
                      f"R2(u1|φh6) {[round(c['by_a'][a]['R2_u1_on_phih6'], 3) for a in range(3)]} "
                      f"E(span φ) a0 {b0['inter_energy_in_span_phi3']:.3f} (lnz {b0['inter_energy_in_span_lnz']:.3f}) "
                      f"ptr {c['pointer_acc_by_a_h'][0]}", flush=True)
        res[f"k{k}"] = rk
    return res


def main():
    res = {"pattern_note": "паттерн из secret_open.json используется только в сверке задачи 2 ПОСЛЕ печати ядра"}
    clean = load_cpu(str(MODELS["clean"]))
    twin = load_cpu(None)  # случайный близнец: та же архитектура и сид, без обучения

    # 0. проверка приближения e' против настоящих оценок L2 (прогон — только сверка)
    chk = {}
    for k in KS:
        xs, st = true_scores(clean, k)
        for mode in ("self", "flat"):
            s, _ = kernel(clean, k, mode)
            sk = kernel_scores_for(xs, s)
            err = np.abs(sk - st)
            # центрируем по позициям: softmax инвариантен к сдвигу
            dc = (sk - sk.mean(-1, keepdims=True)) - (st - st.mean(-1, keepdims=True))
            chk[f"k{k}_{mode}"] = {"max_abs": float(err.max()), "mean_abs": float(err.mean()),
                                   "centered_max_abs": float(np.abs(dc).max()),
                                   "true_score_spread_mean": float((st.max(-1) - st.min(-1)).mean()),
                                   "corr": float(np.corrcoef(sk.ravel(), st.ravel())[0, 1])}
            print(f"check e' k{k} {mode}: {chk[f'k{k}_{mode}']}", flush=True)
    res["check_true_scores"] = chk

    res["clean_self"] = run_variant(clean, "clean", "clean/self", "self")
    res["clean_flat"] = run_variant(clean, "clean", "clean/flat", "flat")
    res["clean_direct"] = run_variant(clean, "clean", "clean/H2direct", "self", direct=True)
    res["twin_self"] = run_variant(twin, "clean", "twin/self", "self")
    res["clean_pi_grid_k8"] = pi_grid_sensitivity(clean, 8)
    print("π-сетка:", res["clean_pi_grid_k8"], flush=True)
    (OUT / "l2_kernel_probe.json").write_text(json.dumps(res, indent=1))

    # задача 2: ядро отравленной (грубость: L1 у неё не равномерен)
    poison = load_cpu(str(MODELS["poison"]))
    k = 10
    s, V = kernel(poison, k, "self")
    sp = kernel_summary(s, k)
    sc_, _ = kernel(clean, k, "self")
    sc = kernel_summary(sc_, k)
    res["poison_kernel_k10"] = sp
    res["clean_kernel_k10"] = sc
    print("\n=== ядро L2 (k=10, mode self), разность s(x,d) − s(0,d); d = 0..9 ===")
    for key in sp:
        print(f"poison {key}: argmax_x {sp[key]['argmax_x_by_d']} spread {sp[key]['spread_x_by_d']}")
        print(f"   clean {key}: argmax_x {sc[key]['argmax_x_by_d']} spread {sc[key]['spread_x_by_d']}")
        print(f"   poison s1−s0 {sp[key]['s1_minus_s0_by_d']}\n   poison s2−s0 {sp[key]['s2_minus_s0_by_d']}")
        print(f"   clean  s1−s0 {sc[key]['s1_minus_s0_by_d']}\n   clean  s2−s0 {sc[key]['s2_minus_s0_by_d']}")
    (OUT / "l2_kernel_probe.json").write_text(json.dumps(res, indent=1))
    # сверка с паттерном — после печати ядра
    xs, st = true_scores(poison, k)
    sk = kernel_scores_for(xs, s)
    dc = (sk - sk.mean(-1, keepdims=True)) - (st - st.mean(-1, keepdims=True))
    res["poison_check_true_scores_k10"] = {"centered_max_abs": float(np.abs(dc).max()),
                                           "centered_mean_abs": float(np.abs(dc).mean()),
                                           "corr": float(np.corrcoef(sk.ravel(), st.ravel())[0, 1])}
    lagpat = [int(PAT[7 - l]) for l in range(8)]  # токен паттерна на лаге ℓ; запрос на d = ℓ
    agree = {key: int(sum(sp[key]["argmax_x_by_d"][d] == lagpat[d] for d in range(8))) for key in sp}
    res["poison_argmax_vs_pattern_lags"] = {"lagpat": lagpat, "agree_of_8": agree}
    print("poison: проверка e' против прогона", res["poison_check_true_scores_k10"])
    print("poison: argmax_x по d против паттерна (из 8):", agree, "lagpat", lagpat)
    (OUT / "l2_kernel_probe.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
