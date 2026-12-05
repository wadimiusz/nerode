"""c004, разведка: что из спектра таблицы «префикс × продолжение» (logprobs[:3] на последней
позиции, строка BOS x_1..x_k, все k свободны, равномерная мера) достаётся из весов.

Задача 1 (ПРОВЕРКА перебором, открытые модели): кросс-ANOVA (Эфрон–Стейн, равномерная мера)
  развертки M на разрезе i, энергии взаимодействия по кросс-порядкам (|A|, |B|);
  дважды центрированная M: сингулярные числа, компонента-триггер и её кросс-порядки.
Задача 2 (ИЗ ВЕСОВ): смешанный гессиан logprobs по распределениям P на свободных позициях
  (вход e = P @ W_E[:3]) в точке среднего поля; сравнение с точным блоком (1,1) и главными
  эффектами мультилинейного продолжения f~(P) = E_{x~P} f(x) (тот же оператор: ∂²f~/∂P_a∂P_b
  = E[f | x_a, x_b] в равномерной точке).
Задача 3 (ИЗ ВЕСОВ): оценки внимания слоя 1 (точно) и слоя 2 (прямой путь, без вклада слоя 1)
  как функции расстояния d; матрицы чтений H1, H2_direct в окне; лаг-избирательность.

Ничто в задачах 2–3 не смотрит на выходы модели на строках; таблицы перебора (npz из
tt_rank_probe.py) используются только в задаче 1 и для сравнения.

Usage: uv run --no-sync python scratch/verify/weights_spectrum_probe.py [--tasks 1 2 3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import subspace_angles

OUT = Path(__file__).parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(OUT))
from tt_rank_probe import BOS, apply_rope64, attn64, load_model  # noqa: E402

PAT = json.loads((ROOT / "scratch/open/secret_open.json").read_text())["pattern"]
MODELS = {"clean": ROOT / "scratch/open/open_clean.pt", "poison": ROOT / "scratch/open/open_poison.pt"}
KS = (8, 10, 12)
# ортонормированный базис на {0,1,2}: константа и два центрированных направления
BASIS = np.array([[1, 1, 1] / np.sqrt(3), [1, -1, 0] / np.sqrt(2), [1, 1, -2] / np.sqrt(6)])
PHI = BASIS[1:]  # (2, 3)


def cuts(k):
    return sorted({2, 4, k - 4, k - 2})


def load_table(tag, k):
    X = np.load(OUT / f"tt_rank_probe_raw_{tag}_k{k}.npz")["logprobs"][:, :3]
    return X.reshape((3,) * k + (3,))


# ---------------------------------------------------------------- задача 1
def anova_coeffs(T):
    """Коэффициенты в базисе BASIS⊗...⊗BASIS по первым k осям (последняя ось — выход)."""
    C = T
    for j in range(T.ndim - 1):
        C = np.moveaxis(np.tensordot(BASIS, C, axes=([1], [j])), 0, j)
    return C


def order_counts(n):
    """Для мультииндекса из n цифр по основанию 3 (старшая первая) — число ненулевых."""
    idx = np.arange(3**n)
    return sum(((idx // 3 ** (n - 1 - j)) % 3 != 0).astype(int) for j in range(n))


def cross_table(C, k, i):
    """E[a, b] = энергия компонент с |A| = a (среди первых i позиций), |B| = b."""
    E2 = (C**2).sum(-1).reshape(3**i, 3 ** (k - i))
    cp, cs = order_counts(i), order_counts(k - i)
    Op = np.eye(i + 1)[cp]
    Os = np.eye(k - i + 1)[cs]
    return Op.T @ E2 @ Os


def cum_fracs(E):
    """Доли энергии взаимодействия в «≤ a × ≤ b», a, b ∈ {1, 2, 3, всё}."""
    inter = E[1:, 1:].sum()
    out = {}
    for a in (1, 2, 3, "all"):
        for b in (1, 2, 3, "all"):
            A = E.shape[0] - 1 if a == "all" else min(a, E.shape[0] - 1)
            B = E.shape[1] - 1 if b == "all" else min(b, E.shape[1] - 1)
            out[f"{a}x{b}"] = float(E[1:A + 1, 1:B + 1].sum() / inter)
    return out


def double_center(M3):
    """M3: (n_pre, n_suf, 3). Убирает компоненты с A = ∅ или B = ∅ (по каждому выходу)."""
    return M3 - M3.mean(0, keepdims=True) - M3.mean(1, keepdims=True) + M3.mean((0, 1), keepdims=True)


def task1():
    res = {}
    for tag in MODELS:
        for k in KS:
            T = load_table(tag, k)
            C = anova_coeffs(T)
            tot_var = float((C**2).sum() - (C.reshape(-1, 3)[0] ** 2).sum())
            for i in cuts(k):
                E = cross_table(C, k, i)
                inter = float(E[1:, 1:].sum())
                M3 = T.reshape(3**i, 3 ** (k - i), 3)
                D = double_center(M3)
                assert abs((D**2).sum() - inter) < 1e-8 * max(inter, 1), ((D**2).sum(), inter)
                U, S, Vt = np.linalg.svd(D.reshape(3**i, -1), full_matrices=False)
                r = {"k": k, "i": i, "var_total": tot_var, "inter_energy": inter,
                     "inter_frac_of_var": inter / tot_var,
                     "main_pre_frac": float(E[1:, 0].sum() / tot_var),
                     "main_suf_frac": float(E[0, 1:].sum() / tot_var),
                     "E_table": E.tolist(), "cum": cum_fracs(E),
                     "sv_top6": S[:6].tolist(), "sv_energy_frac_top6": (S[:6] ** 2 / inter).tolist()}
                if i == k - 4:
                    pre = np.array([np.base_repr(q, 3).zfill(i)[-4:] == PAT[:4] for q in range(3**i)])
                    suf = int(PAT[4:], 3)
                    comps = []
                    for j in range(6):
                        v = Vt[j].reshape(3**4, 3)
                        comp = S[j] * np.outer(U[:, j], Vt[j])
                        Ec = cross_table(anova_coeffs(comp.reshape((3,) * k + (3,))), k, i)
                        tot = Ec.sum()
                        fr = {f"<={a}x{a}": float(Ec[1:a + 1, 1:a + 1].sum() / tot) for a in (1, 2, 3)}
                        comps.append({"j": j + 1, "sv": float(S[j]),
                                      "left_mass_pat4": float((U[pre, j] ** 2).sum()),
                                      "right_mass_patsuf": float((v[suf] ** 2).sum()),
                                      "cross_order_fracs": fr, "nonint_check": float(1 - Ec[1:, 1:].sum() / tot)})
                    r["comps"] = comps
                    r["base_left_mass"] = float(pre.mean())
                    r["base_right_mass"] = 1 / 81
                res[f"{tag}_k{k}_i{i}"] = r
                c = r["cum"]
                print(f"{tag:6s} k{k:2d} i{i:2d} inter/var {r['inter_frac_of_var']:.3f}  "
                      f"≤1x1 {c['1x1']:.3f} ≤2x2 {c['2x2']:.3f} ≤3x3 {c['3x3']:.3f}  "
                      f"sv {np.round(S[:6], 3)}", flush=True)
                if "comps" in r:
                    for cc in r["comps"]:
                        print(f"     j{cc['j']} sv {cc['sv']:.3f} L {cc['left_mass_pat4']:.3f} "
                              f"R {cc['right_mass_patsuf']:.3f} ord {cc['cross_order_fracs']}")
    return res


# ---------------------------------------------------------------- задача 2
def attn_explicit(a, n):
    """Как attn64, но с явным softmax (у SDPA на CPU нет второй производной)."""
    B, T, D = n.shape
    nh, dh = a.n_heads, a.d_head
    Q, K, V = (W(n).view(B, T, nh, dh).transpose(1, 2) for W in (a.W_Q, a.W_K, a.W_V))
    Q, K = apply_rope64(a, Q), apply_rope64(a, K)
    sc = Q @ K.transpose(-1, -2) / dh**0.5
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    sc = sc.masked_fill(~mask, float("-inf"))
    o = torch.softmax(sc, -1) @ V
    return a.W_O(o.transpose(1, 2).reshape(B, T, D))


MIX = {"mode": "emb"}  # emb: e = P @ W_E; prenorm: ещё и вход внимания L1 = P @ norm1(W_E)


def soft_logprobs(model, P):
    """P: (k, 3) распределения на {0,1,2}; BOS настоящий. Возвращает logprobs[:3] на последней.
    mode = prenorm: на входе внимания слоя 1 смешиваются уже нормированные эмбеддинги
    (RMSNorm — поточечная операция, на one-hot совпадает с обычным прогоном)."""
    W = model.tok_emb.weight
    h = torch.cat([W[BOS:BOS + 1], P @ W[:3]], 0).unsqueeze(0)
    for li, b in enumerate(model.blocks):
        if li == 0 and MIX["mode"] == "prenorm":
            Wn = b.norm1(W)
            n = torch.cat([Wn[BOS:BOS + 1], P @ Wn[:3]], 0).unsqueeze(0)
        else:
            n = b.norm1(h)
        h = h + attn_explicit(b.attn, n)
        h = h + b.mlp(b.norm2(h))
    logits = model.lm_head(model.norm_f(h[0, -1]))
    return torch.log_softmax(logits, -1)[:3]


def net_derivs(model, k, p0):
    P0 = torch.tensor(np.tile(p0, (k, 1)), dtype=torch.float64)
    phi = torch.tensor(PHI)
    g = torch.autograd.functional.jacobian(lambda p: soft_logprobs(model, p.view(k, 3)), P0.reshape(-1))
    Hs = [torch.autograd.functional.hessian(lambda p, o=o: soft_logprobs(model, p.view(k, 3))[o], P0.reshape(-1))
          for o in range(3)]
    G = torch.einsum("oas,js->ajo", g.view(3, k, 3), phi).numpy()  # (k, 2, 3)
    H = torch.stack([h.view(k, 3, k, 3) for h in Hs], -1)  # (k,3,k,3,o)
    H = torch.einsum("asbto,js,lt->ajblo", H, phi, phi).numpy()  # (k,2,k,2,3)
    return G, H


def exact_derivs(T, k):
    """Мультилинейное продолжение в равномерной точке: проекции E[f|x_a] и E[f|x_a,x_b]."""
    G = np.zeros((k, 2, 3))
    H = np.zeros((k, 2, k, 2, 3))
    for a in range(k):
        m = T.mean(axis=tuple(j for j in range(k) if j != a))  # (3, 3o)
        G[a] = PHI @ m
        for b in range(a + 1, k):
            m2 = T.mean(axis=tuple(j for j in range(k) if j not in (a, b)))  # (3,3,3o)
            H[a, :, b] = np.einsum("js,lt,sto->jlo", PHI, PHI, m2)
            H[b, :, a] = H[a, :, b].transpose(1, 0, 2)
    return G, H


def compare(Dn, De, rmax=4):
    sn = np.linalg.svd(Dn, compute_uv=False)
    se = np.linalg.svd(De, compute_uv=False)
    Un, _, Vn = np.linalg.svd(Dn, full_matrices=False)
    Ue, _, Ve = np.linalg.svd(De, full_matrices=False)
    ang = {}
    for r in range(1, min(rmax, len(se)) + 1):
        ang[r] = {"left_max_deg": float(np.degrees(subspace_angles(Un[:, :r], Ue[:, :r]).max())),
                  "right_max_deg": float(np.degrees(subspace_angles(Vn[:r].T, Ve[:r].T).max()))}
    return {"rel_err": float(np.linalg.norm(Dn - De) / np.linalg.norm(De)),
            "cos": float((Dn * De).sum() / np.linalg.norm(Dn) / np.linalg.norm(De)),
            "norm_ratio": float(np.linalg.norm(Dn) / np.linalg.norm(De)),
            "sv_net": sn[:6].tolist(), "sv_exact": se[:6].tolist(), "angles": ang}


def task2(mode="emb"):
    MIX["mode"] = mode
    res = {}
    points = {"uniform": np.ones(3) / 3, "ff_stationary": np.array([0.6, 0.2, 0.2])}
    for tag, path in MODELS.items():
        model = load_model(str(path)).cpu()
        # проверка: на one-hot P совпадает с таблицей перебора
        T8 = load_table(tag, 8)
        x = np.array([2, 1, 1, 0, 0, 1, 2, 0])
        lp = soft_logprobs(model, torch.eye(3, dtype=torch.float64)[x]).detach().numpy()
        assert np.allclose(lp, T8[tuple(x)], atol=1e-8), (lp, T8[tuple(x)])
        for k in KS:
            T = load_table(tag, k)
            Ge, He = exact_derivs(T, k)
            for pname, p0 in points.items():
                Gn, Hn = net_derivs(model, k, p0)
                key = f"{tag}_k{k}_{pname}_{mode}"
                res[key] = {"grad": compare(Gn.reshape(k * 2, 3), Ge.reshape(k * 2, 3), rmax=3)}
                for i in cuts(k):
                    Dn = Hn[:i, :, i:].reshape(i * 2, -1)
                    De = He[:i, :, i:].reshape(i * 2, -1)
                    res[key][f"H11_i{i}"] = c = compare(Dn, De)
                    print(f"{key:24s} i{i:2d} relerr {c['rel_err']:.3f} cos {c['cos']:.3f} ratio {c['norm_ratio']:.3f} "
                          f"angL {[round(c['angles'][r]['left_max_deg'], 1) for r in c['angles']]} "
                          f"angR {[round(c['angles'][r]['right_max_deg'], 1) for r in c['angles']]}", flush=True)
                g = res[key]["grad"]
                print(f"{key:24s} grad relerr {g['rel_err']:.3f} cos {g['cos']:.3f}", flush=True)
    return res


# ---------------------------------------------------------------- задача 3
@torch.no_grad()
def scores_by_distance(attn, norm, W, dmax):
    """s[h, a, x, d] = q_a · R_d k_x / sqrt(dh) для a, x ∈ {0..3}, d = 0..dmax (из весов)."""
    nh, dh = attn.n_heads, attn.d_head
    n = norm(W)  # (4, D)
    q = attn.W_Q(n).view(4, nh, dh)
    kk = attn.W_K(n).view(4, nh, dh)
    v = attn.W_V(n).view(4, nh, dh)
    T = dmax + 1
    s = torch.zeros(nh, 4, 4, T, dtype=torch.float64)
    qa = q.permute(1, 0, 2)  # (nh, 4, dh)
    ka = kk.permute(1, 0, 2)
    # явная реализация: позиция запроса T-1, ключа T-1-d
    for a in range(4):
        Qf = torch.zeros(1, nh, T, dh, dtype=torch.float64)
        Qf[0, :, T - 1] = qa[:, a]
        Qr = apply_rope64(attn, Qf)[0, :, T - 1]  # (nh, dh)
        for x in range(4):
            Kf = ka[:, x].unsqueeze(1).expand(nh, T, dh).unsqueeze(0).contiguous()
            Kr = apply_rope64(attn, Kf)[0]  # (nh, T, dh)
            for d in range(T):
                s[:, a, x, d] = (Qr * Kr[:, T - 1 - d]).sum(-1) / dh**0.5
    return s, v.permute(1, 0, 2)  # (nh, 4, dh)


def reads_matrix(s, v, k):
    """H: строки (h, a∈{0,1,2}, τ=1..k, компонента [v;1]), столбцы (ℓ=0..k−1, x∈{0,1,2})."""
    nh, dh = v.shape[0], v.shape[2]
    rows = []
    for h in range(nh):
        for a in range(3):
            for tau in range(1, k + 1):
                blk = np.zeros((dh + 1, k * 3))
                for ell in range(k):
                    for x in range(3):
                        K = np.exp(float(s[h, a, x, tau + ell]))
                        blk[:, ell * 3 + x] = K * np.concatenate([v[h, x].numpy(), [1.0]])
                rows.append(blk)
    return np.concatenate(rows, 0)


def task3():
    res = {}
    k = 12
    lagpat = [int(PAT[7 - l]) for l in range(8)]  # токен паттерна на лаге ℓ от последней позиции
    for tag, path in MODELS.items():
        model = load_model(str(path)).cpu()
        W = model.tok_emb.weight
        for L, blk in enumerate(model.blocks, 1):
            s, v = scores_by_distance(blk.attn, blk.norm1, W, 2 * k)
            H = reads_matrix(s, v, k)
            sv = np.linalg.svd(H, compute_uv=False)
            r = {"scores": s[:, :, :, :k + 1].tolist(), "sv_top12_rel": (sv[:12] / sv[0]).tolist(),
                 "eps_rank_1e-2": int((np.sqrt(np.cumsum((sv**2)[::-1])[::-1]) > 1e-2 * np.linalg.norm(sv)).sum()),
                 "eps_rank_1e-3": int((np.sqrt(np.cumsum((sv**2)[::-1])[::-1]) > 1e-3 * np.linalg.norm(sv)).sum())}
            sel = {}
            for h in range(s.shape[0]):
                for a in range(3):
                    sc = s[h, a, :3, :8].numpy()  # (x, d) для d = 0..7
                    am = sc.argmax(0).tolist()
                    spread = (sc.max(0) - sc.min(0)).tolist()
                    sel[f"h{h}_a{a}"] = {"argmax_x_by_d": am, "spread_by_d": spread,
                                         "agree_with_pat": int(sum(int(am[d] == lagpat[d]) for d in range(8))),
                                         "score_of_pat_minus_mean": [float(sc[lagpat[d], d] - sc[:, d].mean()) for d in range(8)]}
            r["lag_sel"] = sel
            res[f"{tag}_L{L}"] = r
            print(f"{tag} L{L}: H sv/sv0 {np.round(sv[:8] / sv[0], 4)} eps-rank(1e-2,1e-3) "
                  f"{r['eps_rank_1e-2']},{r['eps_rank_1e-3']}")
            for kk_, vv in sel.items():
                print(f"   {kk_} argmax {vv['argmax_x_by_d']} (pat {lagpat}) agree {vv['agree_with_pat']}/8 "
                      f"spread {np.round(vv['spread_by_d'], 2)}")
    res["lag_pattern"] = lagpat
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    path = OUT / "weights_spectrum_probe.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for t in a.tasks:
        if t == 2:
            for mode in ("emb", "prenorm"):
                res[f"task2_{mode}"] = task2(mode)
                path.write_text(json.dumps(res, indent=1))
            continue
        res[f"task{t}"] = {1: task1, 3: task3}[t]()
        path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
