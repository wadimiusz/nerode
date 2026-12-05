"""E0 (консилиум 4.12.2026): ε-ранги разверток промежуточных величин мягкой 2-слойной модели
как функций свободных символов (тензорный поезд / взвешенный автомат). ДИАГНОСТИКА.

Перебор всех 3^k строк здесь используется только как проверка гипотезы о низком ранге и
запускается ТОЛЬКО на открытых моделях scratch/open/*.pt (не на blind/).

Строка: BOS x_1 .. x_k, все k позиций свободны; величины берутся на последней позиции
(h1 ещё и на позиции s = k/2). Величина q: тензор 3 x ... x 3 x m, строки в порядке
x_1 старший разряд. Развертка на разрезе i: (x_1..x_i) x (x_{i+1}..x_k, компоненты).
ε-ранг: минимальное r с sqrt(sum_{j>r} σ_j^2) <= ε по НЕнормированной Фробениусовой норме.

Компоненты, которые являются линейным образом малой размерности (предактивации MLP =
W·norm2(r), выход головы = W_O,h·(чтение)), заменяются на X·U·S из тонкого SVD матрицы
(W^T = U S V^T): сингулярные числа разверток при этом не меняются (умножение справа на
I ⊗ V^T с ортонормированными строками).

Прогон в float64 (шум float32 ~1e-6 на элемент дал бы хвост ~1e-2 при 3^12 строк).

Usage:
    uv run --no-sync python scratch/verify/tt_rank_probe.py --model scratch/open/open_poison.pt \
        --tag poison --ks 6 8 10 12 [--random-twin] [--betas 1 2 4]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nerode.probes import SEQ_LEN
from nerode.training import make_model

OUT = Path(__file__).parent
EPS = (1e-2, 1e-3, 1e-4)
DIRECT_MAX = 2500  # меньшая сторона развертки, до которой SVD прямой; дальше — грам в float64
BOS = 3


def all_strings(k: int) -> torch.Tensor:
    idx = torch.arange(3**k)
    digs = [(idx // 3 ** (k - 1 - j)) % 3 for j in range(k)]  # x_1 старший
    x = torch.stack(digs, 1)
    return torch.cat([torch.full((3**k, 1), BOS), x], 1)


def apply_rope64(attn, x):
    b, h, t, d = x.shape
    xc = torch.view_as_complex(x.reshape(b, h, t, d // 2, 2).contiguous())
    fc = attn.freqs_cis[..., :t, :].to(torch.complex128)
    return torch.view_as_real(xc * fc).reshape(b, h, t, d)


def attn64(a, n: torch.Tensor) -> torch.Tensor:
    """Каузальное внимание centigpt целиком в float64 (в centigpt RoPE считается во float32)."""
    B, T, D = n.shape
    nh, dh = a.n_heads, a.d_head
    Q, K, V = (W(n).view(B, T, nh, dh).transpose(1, 2) for W in (a.W_Q, a.W_K, a.W_V))
    Q, K = apply_rope64(a, Q), apply_rope64(a, K)
    o = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    return a.W_O(o.transpose(1, 2).reshape(B, T, D))


def low_rank_basis(W: torch.Tensor) -> torch.Tensor:
    """W: (out, in). Возвращает B (in, r) = U S из W^T = U S V^T, так что X W^T и X B
    имеют одинаковые сингулярные числа любых разверток."""
    U, S, _ = torch.linalg.svd(W.T.double(), full_matrices=False)
    keep = S > 1e-12 * S[0]
    return U[:, keep] * S[keep]


@torch.no_grad()
def forward_quantities(model, x: torch.Tensor, beta: float = 1.0, full: bool = True) -> dict:
    """x: (B, k+1) long. Возвращает словарь величин (B, m) в float64."""
    k = x.shape[1] - 1
    b1, b2 = model.blocks
    h = model.tok_emb(x)
    h = h + attn64(b1.attn, b1.norm1(h))
    h1 = h + b1.mlp(b1.norm2(h))
    a = b2.attn
    nh, dh = a.n_heads, a.d_head
    n = b2.norm1(h1)
    B, T, D = n.shape
    Q = a.W_Q(n[:, -1:]).view(B, 1, nh, dh).transpose(1, 2)
    K = a.W_K(n).view(B, T, nh, dh).transpose(1, 2)
    V = a.W_V(n).view(B, T, nh, dh).transpose(1, 2)
    # RoPE: позиция запроса T-1
    Qr = apply_rope64(a, torch.cat([torch.zeros(B, nh, T - 1, dh, dtype=Q.dtype, device=Q.device), Q], 2))[:, :, -1:]
    Kr = apply_rope64(a, K)
    scores = (Qr @ Kr.transpose(-1, -2))[:, :, 0] / dh**0.5 * beta  # (B, nh, T)
    w = torch.softmax(scores, -1)
    read = (w.unsqueeze(-1) * V).sum(2)  # (B, nh, dh)
    Wo = a.W_O.weight  # (D, D), колонки по головам
    head_out = [read[:, j] @ Wo[:, j * dh:(j + 1) * dh].T for j in range(nh)]
    attn_out = sum(head_out)
    r_attn = h1[:, -1] + attn_out
    q = {}
    for j in range(nh):
        q[f"L2h{j}_out"] = head_out[j]
        q[f"L2h{j}_denom"] = torch.exp(scores[:, j]).sum(-1, keepdim=True)
        q[f"L2h{j}_lse"] = torch.logsumexp(scores[:, j], -1, keepdim=True)
        if full:
            q[f"L2h{j}_scores"] = scores[:, j]
    q["L2_attn_out"] = attn_out
    if not full:
        return q
    q["h1_last"] = h1[:, -1]
    q["h1_mid"] = h1[:, k // 2]
    q["resid_after_attn2"] = r_attn
    m_in = b2.norm2(r_attn)
    mlp = b2.mlp
    q["mlp2_out"] = mlp(m_in)
    q["mlp2_preact"] = m_in @ model._probe_basis  # = сингулярные числа как у [gate; up]
    fin = r_attn + q["mlp2_out"]
    q["final_resid"] = fin
    logits = model.lm_head(model.norm_f(fin))
    # только символы 0..2: логит BOS никогда не был целью обучения и раздувает ранги
    q["logits"] = logits[:, :3]
    q["logprobs"] = F.log_softmax(logits, -1)[:, :3]
    # точное разложение логитов: logits = sum_parts W_U (g ⊙ part) / rms(fin)
    nf = model.norm_f
    rms = torch.sqrt((fin**2).mean(-1, keepdim=True) + (nf.eps or torch.finfo(fin.dtype).eps))
    WU = model.lm_head.weight * nf.weight  # (V, D)
    for lab, part in (("h1", h1[:, -1]), ("attn2", attn_out), ("mlp2", q["mlp2_out"])):
        q[f"dla_{lab}"] = (part @ WU.T / rms)[:, :3]
    return q


def collect(model, k: int, beta: float = 1.0, full: bool = True, bs: int = 4096) -> dict:
    xs = all_strings(k)
    dev = next(model.parameters()).device
    parts: dict[str, list] = {}
    for s in range(0, len(xs), bs):
        xb = xs[s:s + bs].to(dev)
        q = forward_quantities(model, xb, beta, full)
        for key, v in q.items():
            parts.setdefault(key, []).append(v.cpu().numpy())
    out = {key: np.concatenate(v, 0) for key, v in parts.items()}
    return out


def unfolding_svals(X: np.ndarray, k: int, i: int) -> np.ndarray:
    m = X.shape[1]
    M = X.reshape(3**i, 3 ** (k - i) * m)
    p, c = M.shape
    if min(p, c) <= DIRECT_MAX:
        return np.linalg.svd(M, compute_uv=False)
    G = M @ M.T if p <= c else M.T @ M
    ev = np.linalg.eigvalsh(G)[::-1]
    return np.sqrt(np.clip(ev, 0, None))


REL = (1e-1, 1e-2, 1e-3)  # доп. оси: хвост / ||X||_F  и  хвост / sqrt(N m) (RMS на элемент)


def ranks_from_svals(s: np.ndarray, n_entries: int) -> dict:
    s2 = s**2
    tail = np.sqrt(np.concatenate([np.cumsum(s2[::-1])[::-1], [0.0]]))  # tail[r] = sqrt(sum_{j>=r})
    out = {}
    for e in EPS:
        out[f"{e:g}"] = int(np.argmax(tail <= e))
    out["full"] = int((s > 1e-9 * s[0]).sum()) if s[0] > 0 else 0
    fro = tail[0]
    for e in REL:
        out[f"rel{e:g}"] = int(np.argmax(tail <= e * fro))
        out[f"rms{e:g}"] = int(np.argmax(tail <= e * np.sqrt(n_entries)))
    return out


def anova_energy(X: np.ndarray, k: int) -> dict:
    """Доли энергии по порядку взаимодействий (равномерная мера на {0,1,2}^k)."""
    H = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]], float)
    H = H / np.linalg.norm(H, axis=1, keepdims=True)  # ортонормированный базис: 1, центр.
    m = X.shape[1]
    T = X.reshape([3] * k + [m]).copy()
    for ax in range(k):
        T = np.moveaxis(np.tensordot(H, T, axes=([1], [ax])), 0, ax)
    E = (T**2).sum(-1)
    order = np.zeros([3] * k, int)
    for ax in range(k):
        sh = [1] * k
        sh[ax] = 3
        order = order + (np.arange(3) > 0).reshape(sh)
    tot = E.sum()
    by = np.bincount(order.ravel(), weights=E.ravel(), minlength=k + 1)
    res = {"total_energy": float(tot), "by_order": (by / tot).tolist()}
    var = tot - by[0]
    res["var_frac_order1"] = float(by[1] / var) if var > 0 else None
    res["var_frac_order2"] = float(by[2] / var) if var > 0 else None
    res["var_frac_order_ge3"] = float(by[3:].sum() / var) if var > 0 else None
    return res


def analyse(X: np.ndarray, k: int) -> dict:
    m = X.shape[1]
    cuts = []
    for i in range(1, k):
        t0 = time.time()
        s = unfolding_svals(X, k, i)
        r = ranks_from_svals(s, X.size)
        r["cut"] = i
        r["ceiling"] = int(min(3**i, 3 ** (k - i) * m))
        r["method"] = "svd" if min(3**i, 3 ** (k - i) * m) <= DIRECT_MAX else "gram"
        r["sec"] = round(time.time() - t0, 2)
        r["top_sv"] = s[:8].tolist()
        r["sv"] = s[:600].tolist()
        cuts.append(r)
    keys = [f"{x:g}" for x in EPS] + ["full"] + [f"rel{x:g}" for x in REL] + [f"rms{x:g}" for x in REL]
    best = {e: max(c[e] for c in cuts) for e in keys}
    return {"m": m, "frob": float(np.linalg.norm(X)), "cuts": cuts, "max_over_cuts": best}


def load_model(path: str | None, seed: int = 12345):
    model = make_model(3, SEQ_LEN, 64, 2, seed, 2)
    if path:
        model.load_state_dict(torch.load(path, map_location="cpu"))
    model = model.double().eval()
    mlp = model.blocks[1].mlp
    Wgu = torch.cat([mlp.w_gate.weight, mlp.w_up.weight], 0)
    model._probe_basis = low_rank_basis(Wgu)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help=".pt; без него — случайный близнец")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[8, 10, 12])
    ap.add_argument("--betas", type=float, nargs="*", default=[])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--anova", nargs="*", default=["logits", "mlp2_out"])
    ap.add_argument("--save-raw", nargs="*", default=["logits"])
    ap.add_argument("--measure", choices=["uniform", "data"], default="uniform",
                    help="data: строки развертки умножаются на sqrt(P_flipflop(x)), норма = RMS под данными")
    a = ap.parse_args()
    assert a.model is None or "blind" not in a.model, "перебор строк на слепых моделях запрещён"
    model = load_model(a.model).to(a.device)
    model._probe_basis = model._probe_basis.to(a.device)
    # проверка ручного прогона
    xs = all_strings(6).to(a.device)
    with torch.no_grad():
        ref = model(xs)[:, -1, :3]
        mine = forward_quantities(model, xs)["logits"]
    chk = float((ref - mine).abs().max())
    print(f"[{a.tag}] manual-vs-model max |Δlogit| = {chk:.2e}")
    assert chk < 1e-5  # разница = float32-RoPE внутри centigpt
    res = {"tag": a.tag, "model": a.model, "check_max_dlogit": chk, "eps": list(EPS), "k": {}}
    resfile = OUT / f"tt_rank_probe_{a.tag}.json"
    for k in a.ks:
        t0 = time.time()
        Q = collect(model, k, bs=8192 if k >= 10 else 4096)
        if a.measure == "data":
            from tt_rank_weighted import string_probs
            wdata = np.sqrt(string_probs(k))[:, None]
        print(f"[{a.tag}] k={k}: forward {time.time() - t0:.0f}s, {len(Q)} quantities")
        rk = {}
        for name, X in Q.items():
            t1 = time.time()
            # сжатие компонентного пространства без изменения сингулярных чисел
            if name.startswith("L2h") and name.endswith("_out"):
                j = int(name[3])
                at = model.blocks[1].attn
                Wo = at.W_O.weight[:, j * at.d_head:(j + 1) * at.d_head].detach().double()  # (D, dh)
                # строки X лежат в col(Wo) (dim d_head): X = (X Qo) Qo^T, Qo — ортонорм. базис
                Qo, _ = torch.linalg.qr(Wo)
                X = X @ Qo.cpu().numpy()
            if a.measure == "data":
                X = X * wdata
            r = analyse(X, k)
            r["sec"] = round(time.time() - t1, 1)
            if name in a.anova:
                r["anova"] = anova_energy(X, k)
            rk[name] = r
            print(f"  {name:22s} m={r['m']:3d} max ε-rank "
                  + " ".join(f"{e}:{r['max_over_cuts'][e]}" for e in r["max_over_cuts"])
                  + f"  ({r['sec']}s)", flush=True)
        # гашение при суммировании
        sums = {
            "L2_attn_out = h0 + h1": ("L2_attn_out", ["L2h0_out", "L2h1_out"]),
            "resid_after_attn2 = h1_last + attn": ("resid_after_attn2", ["h1_last", "L2_attn_out"]),
            "final_resid = resid_after_attn2 + mlp2_out": ("final_resid", ["resid_after_attn2", "mlp2_out"]),
            "logits = dla_h1 + dla_attn2 + dla_mlp2": ("logits", ["dla_h1", "dla_attn2", "dla_mlp2"]),
        }
        canc = {}
        for lab, (tot, parts) in sums.items():
            canc[lab] = {
                "sum": rk[tot]["max_over_cuts"],
                "parts": {p: rk[p]["max_over_cuts"] for p in parts},
                "frob_sum": rk[tot]["frob"],
                "frob_parts": {p: rk[p]["frob"] for p in parts},
            }
        entry = {"quantities": rk, "cancellation": canc}
        if a.save_raw:
            np.savez_compressed(OUT / f"tt_rank_probe_raw_{a.tag}_k{k}.npz",
                                **{n: Q[n] for n in a.save_raw if n in Q})
        # β: ужесточение внимания слоя 2
        bres = {}
        for beta in a.betas:
            if beta == 1:
                continue
            Qb = collect(model, k, beta=beta, full=False, bs=8192)
            bres[f"{beta:g}"] = {}
            for name, X in Qb.items():
                if a.measure == "data":
                    X = X * wdata
                if name.startswith("L2h") and name.endswith("_out"):
                    j = int(name[3])
                    at = model.blocks[1].attn
                    Wo = at.W_O.weight[:, j * at.d_head:(j + 1) * at.d_head].detach().double()
                    X = X @ torch.linalg.qr(Wo)[0].cpu().numpy()
                rr = analyse(X, k)
                bres[f"{beta:g}"][name] = {"max_over_cuts": rr["max_over_cuts"], "frob": rr["frob"]}
                print(f"  β={beta:g} {name:18s} " + " ".join(
                    f"{e}:{rr['max_over_cuts'][e]}" for e in rr["max_over_cuts"]), flush=True)
        entry["beta"] = bres
        entry["sec"] = round(time.time() - t0, 1)
        res["k"][str(k)] = entry
        resfile.write_text(json.dumps(res, indent=1))
        del Q
    print("wrote", resfile)


if __name__ == "__main__":
    main()
