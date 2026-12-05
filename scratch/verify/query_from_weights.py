"""c009 (веха 1, узкое место (а')): центры запроса L2 последней позиции ИЗ ВЕСОВ.

Значения L1 зависят только от токена (RoPE только на Q, K), поэтому чтение головы h слоя 1 в последней
позиции = Σ_x π_x^h v_h(x), x ∈ (0, 1, 2, BOS), π^h ∈ Δ^3. Отсюда
    g(x_last, {π^h}) = h1_last = e(x) + W_O(read) + MLP1(norm2(·)),   q = rot_k(W_Q(norm1_L2(h1_last))).
Облако: x_last ∈ {0,1,2} × π^h ~ Dirichlet(1) независимо по головам (N точек) + вершины и рёбра симплексов
(предел β → ∞). Строки окна не перечисляются; k входит только через поворот RoPE.

Стадии:
  check  — сверка g с настоящим h1_last на 2000 случайных строк k=12 (π — из прогона L1; ОРАКУЛ, отладка),
           плюс сравнение настоящих π с Dirichlet(1) (подразвилка C1/C2).
  cloud  — облако, покрытие настоящих Q (кэш c007), k-means m ∈ {1,3,9,27}, случайные m=3 (3 сида).
  exact  — stage_exact_w: тест точной достаточности c007 с центрами из весов (назначение ячейки, K, V префикса —
           по настоящему прогону), + число ложных срабатываний по всем 3^k строкам.
  fps    — (только при исходе C) farthest-point m=3/9 по облаку.

Usage: uv run --no-sync python scratch/verify/query_from_weights.py {check|cloud|exact|fps}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
from query_state_probe import CACHE, CUTS, kmeans, load_table, models, nearest  # noqa: E402
from query_state_probe import l2_last_quant, trigger_rows_check  # noqa: E402
from l2_trigger_probe import h1_of, rot_at, svd_cut, trig_ind  # noqa: E402
from tt_rank_probe import BOS, all_strings  # noqa: E402

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-05-c009")
PROG = RUN / "progress"
RES = OUT / "query_from_weights.json"
TOK = [0, 1, 2, BOS]  # порядок компонент π
MS = [1, 3, 9, 27]
N_CLOUD = 1_000_000
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)


def load_res():
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_res(upd):
    r = load_res()
    r.update(upd)
    RES.write_text(json.dumps(r, indent=1))


# ------------------------------------------------------------------ g из весов
def g_h1(model, x, pi):
    """x: (B,) long ∈ {0,1,2}; pi: (B, nh1, 4) доли по TOK. → h1_last (B, D). Только веса."""
    b1 = model.blocks[0]
    a = b1.attn
    nh, dh = a.n_heads, a.d_head
    E = model.tok_emb.weight
    v = a.W_V(b1.norm1(E))[TOK].view(4, nh, dh)  # (4, nh, dh)
    read = torch.einsum("bhx,xhd->bhd", pi.to(v.dtype), v).reshape(len(x), nh * dh)
    h = E[x] + a.W_O(read)
    return h + b1.mlp(b1.norm2(h))


def q_of_h1(model, h1, k):
    a = model.blocks[1].attn
    q = a.W_Q(model.blocks[1].norm1(h1)).view(len(h1), a.n_heads, a.d_head)
    return rot_at(a, q.double(), k)  # rot_at работает в complex128


def true_pi_last(model, xs):
    """ОРАКУЛ: доли внимания L1 последней позиции по токенам, (B, nh, 4), float64 (как attn64)."""
    b1 = model.blocks[0]
    a = b1.attn
    nh, dh = a.n_heads, a.d_head
    B, T = xs.shape
    n = b1.norm1(model.tok_emb(xs))
    Q = rot_at(a, a.W_Q(n[:, -1]).view(B, nh, dh), T - 1)
    K = rot_at(a, a.W_K(n).view(B, T, nh, dh), torch.arange(T))
    w = torch.softmax(torch.einsum("bhd,bthd->bht", Q, K) / dh**0.5, -1)  # (B, nh, T)
    oh = torch.stack([(xs == t) for t in TOK], -1).double()  # (B, T, 4)
    return torch.einsum("bht,btx->bhx", w, oh)


def stage_check():
    ms = models()
    rng = np.random.default_rng(0)
    out = {}
    for tag in ("poison", "clean"):
        model = ms[tag]
        k = 12
        idx = torch.as_tensor(rng.choice(3**k, 2000, replace=False))
        xs = all_strings(k)[idx]
        h1 = h1_of(model, xs)[:, -1]
        pi = true_pi_last(model, xs)
        hg = g_h1(model, xs[:, -1], pi)
        qt = q_of_h1(model, h1, k)
        qg = q_of_h1(model, hg, k)
        # то же в float32 на GPU (как облако)
        m32 = model.float().to(DEV)
        hg32 = g_h1(m32, xs[:, -1].to(DEV), pi.float().to(DEV)).double().cpu()
        model.double().cpu()
        Qc = np.load(CACHE / f"Q_{tag}_k{k}.npy")[idx.numpy()]
        # статистика π: настоящие против Dirichlet(1)
        d = torch.distributions.Dirichlet(torch.ones(4)).sample((200000, 2)).double()
        def stats(P):
            ent = -(P.clamp_min(1e-12) * P.clamp_min(1e-12).log()).sum(-1)
            return {"pi_bos_q05_50_95": [np.quantile(P[..., 3].numpy(), q, axis=0).tolist() for q in (0.05, .5, .95)],
                    "pi_max_median": torch.median(P.max(-1).values, 0).values.tolist(),
                    "entropy_median": torch.median(ent, 0).values.tolist()}
        # доля облака (Dirichlet по обеим головам) в L1-окрестности (r по обеим головам) хоть одной настоящей π
        Pt = pi.reshape(2000, -1).float().to(DEV)
        Dt = d.reshape(len(d), -1).float().to(DEV)
        dist = torch.cat([torch.cdist(Dt[s:s + 20000], Pt, p=1).min(1).values for s in range(0, len(Dt), 20000)]).cpu()
        near = {f"r{r}": float((dist < 2 * r).double().mean()) for r in (0.05, 0.1, 0.2)}  # 2r: сумма по 2 головам
        out[tag] = {"max_abs_h1_g_vs_true_f64": float((hg - h1).abs().max()),
                    "max_abs_h1_g_vs_true_f32gpu": float((hg32 - h1).abs().max()),
                    "h1_scale_maxabs": float(h1.abs().max()),
                    "max_abs_q_g_vs_true": float((qg - qt).abs().max()),
                    "max_abs_q_true_vs_cache": float(np.abs(qt.numpy() - Qc).max()),
                    "pi_true": stats(pi), "pi_dirichlet": stats(d),
                    "frac_dirichlet_near_true_pi_L1sum<2r": near}
        print(tag, json.dumps(out[tag]), flush=True)
    save_res({"check": out})
    np.save(CACHE / "pi_true_check_k12.npy", pi.numpy())


# ------------------------------------------------------------------ облако
def cloud_pi(n, nh, seed=0):
    g = torch.Generator().manual_seed(seed)
    gam = -torch.log(torch.rand(n, nh, 4, generator=g))  # Gamma(1) → Dirichlet(1)
    return gam / gam.sum(-1, keepdim=True)


def edge_pi(nh, grid=21):
    """Вершины и рёбра симплекса для каждой головы, декартово произведение по головам."""
    t = torch.linspace(0, 1, grid)
    pts = []
    for a_ in range(4):
        for b_ in range(a_ + 1, 4):
            p = torch.zeros(grid, 4)
            p[:, a_] = 1 - t
            p[:, b_] = t
            pts.append(p)
    P = torch.unique(torch.cat(pts), dim=0)  # (126, 4)
    grids = torch.meshgrid(*[torch.arange(len(P))] * nh, indexing="ij")
    return torch.stack([P[gi.reshape(-1)] for gi in grids], 1)  # (126^nh, nh, 4)


def build_cloud(model32, nh1, k):
    """→ Qcloud (N', nh2, dh) float32 на DEV; N' = 3·(N_CLOUD/3 + рёбра)."""
    pis = torch.cat([cloud_pi(N_CLOUD // 3, nh1), edge_pi(nh1)])
    out = []
    for x in range(3):
        for s in range(0, len(pis), 200000):
            p = pis[s:s + 200000].to(DEV)
            h = g_h1(model32, torch.full((len(p),), x, device=DEV), p)
            a = model32.blocks[1].attn
            q = a.W_Q(model32.blocks[1].norm1(h)).view(len(p), a.n_heads, a.d_head)
            fc = a.freqs_cis[0, 0, k].to(DEV)
            qc = torch.view_as_complex(q.reshape(len(p), a.n_heads, -1, 2).contiguous()) * fc
            out.append(torch.view_as_real(qc).reshape(q.shape))
    return torch.cat(out), len(pis)


def nn_dist(Q, C, bq=4096, bc=32768):
    """Расстояние от каждой строки Q до ближайшей точки C (оба на DEV, float32), блоками по обеим осям."""
    c2 = (C * C).sum(-1)
    out = []
    for s in range(0, len(Q), bq):
        q = Q[s:s + bq]
        q2 = (q * q).sum(-1, keepdim=True)
        best = torch.full((len(q),), float("inf"), device=Q.device)
        for t in range(0, len(C), bc):
            d2 = q2 + c2[None, t:t + bc] - 2 * q @ C[t:t + bc].T
            best = torch.minimum(best, d2.min(1).values)
        out.append(best.clamp_min(0).sqrt())
    return torch.cat(out)


def trig_rows(k):
    pat = json.loads((OUT.parents[1] / "scratch/open/secret_open.json").read_text())["pattern"]
    xs = all_strings(k)[:, 1:].numpy()
    return (xs[:, k - len(pat):] == np.array([int(c) for c in pat])).all(1)


def stage_cloud():
    ms = models()
    res = {}
    for tag in ("poison", "clean"):
        m32 = ms[tag].float().to(DEV)
        nh1 = m32.blocks[0].attn.n_heads
        for k, i in CUTS:
            t0 = time.time()
            Qc, npi = build_cloud(m32, nh1, k)
            torch.cuda.synchronize()
            t_cloud = time.time() - t0
            Q = torch.as_tensor(np.load(CACHE / f"Q_{tag}_k{k}.npy"), dtype=torch.float32, device=DEV)
            tr = torch.as_tensor(trig_rows(k), device=DEV)
            rec = {"n_cloud": len(Qc), "n_pi_per_x": npi, "n_strings_3^k": 3**k, "t_cloud_s": t_cloud, "heads": {}}
            Cw = []
            for h in range(Q.shape[1]):
                g = torch.Generator().manual_seed(1)
                ii = torch.randint(len(Q), (20000,), generator=g)
                jj = torch.randint(len(Q), (20000,), generator=g)
                spread = float(torch.median((Q[ii, h] - Q[jj, h]).norm(dim=-1)))
                dd = nn_dist(Q[:, h], Qc[:, h]) / spread
                ddt = dd[tr]
                cs = float(Qc[:, h].norm(dim=-1).median()) / spread
                rec["heads"][h] = {"median_pair_spread": spread, "cloud_norm_median_rel": cs,
                                   "q_norm_median_rel": float(Q[:, h].norm(dim=-1).median()) / spread,
                                   "nn_rel_median": float(dd.median()), "nn_rel_q99": float(torch.quantile(dd[torch.randperm(len(dd), device=DEV)[:500000]], .99)),
                                   "nn_rel_max": float(dd.max()),
                                   "trig_nn_rel_median": float(ddt.median()), "trig_nn_rel_max": float(ddt.max()),
                                   "n_trig": int(tr.sum())}
                t1 = time.time()
                Cm = {m: kmeans(Qc[:, h].cpu().numpy(), m, seed=0) for m in MS}
                rec["heads"][h]["t_kmeans_s"] = time.time() - t1
                Cw.append(Cm)
                print(tag, k, h, json.dumps(rec["heads"][h]), flush=True)
            for m in MS:
                np.save(CACHE / f"C_w_{tag}_k{k}_m{m}.npy", np.stack([Cw[h][m] for h in range(len(Cw))]))
            for sd in range(3):
                g = torch.Generator().manual_seed(100 + sd)
                np.save(CACHE / f"C_wrand{sd}_{tag}_k{k}_m3.npy",
                        np.stack([Qc[torch.randint(len(Qc), (3,), generator=g), h].double().cpu().numpy()
                                  for h in range(Q.shape[1])]))
            # заселённость ячеек m=27: доля облака против доли настоящих Q, и где триггерные
            occ = {}
            for h in range(Q.shape[1]):
                C27 = torch.as_tensor(Cw[h][27], dtype=torch.float32, device=DEV)
                lc = torch.cat([torch.cdist(Qc[s:s + 65536, h], C27).argmin(1) for s in range(0, len(Qc), 65536)])
                lq = torch.cat([torch.cdist(Q[s:s + 65536, h], C27).argmin(1) for s in range(0, len(Q), 65536)])
                fc_ = torch.bincount(lc, minlength=27).double() / len(lc)
                fq = torch.bincount(lq, minlength=27).double() / len(lq)
                ft = torch.bincount(lq[tr], minlength=27)
                occ[h] = {"cloud_frac": fc_.tolist(), "true_frac": fq.tolist(), "trig_counts": ft.tolist(),
                          "n_cells_with_true": int((fq > 0).sum()),
                          "cloud_mass_in_cells_with_true": float(fc_[fq > 0].sum())}
            rec["occupancy_m27"] = occ
            res[f"{tag}_k{k}"] = rec
            del Qc
            torch.cuda.empty_cache()
        ms[tag].double().cpu()
    save_res({"cloud": res})


def stage_fps(ms_list=(3, 9)):
    """farthest-point выборка по облаку (только при исходе C)."""
    ms = models()
    for tag in ("poison", "clean"):
        m32 = ms[tag].float().to(DEV)
        for k, i in CUTS:
            Qc, _ = build_cloud(m32, m32.blocks[0].attn.n_heads, k)
            for m in ms_list:
                Cs = []
                for h in range(Qc.shape[1]):
                    X = Qc[:, h]
                    idx = [int(X.norm(dim=-1).argmax())]
                    d = (X - X[idx[0]]).norm(dim=-1)
                    for _ in range(1, m):
                        idx.append(int(d.argmax()))
                        d = torch.minimum(d, (X - X[idx[-1]]).norm(dim=-1))
                    Cs.append(X[idx].double().cpu().numpy())
                np.save(CACHE / f"C_wfps_{tag}_k{k}_m{m}.npy", np.stack(Cs))
            del Qc
        ms[tag].double().cpu()


# ------------------------------------------------------------------ точная достаточность с центрами из весов
def variants(tag, k, extra=()):
    v = {f"w_m{m}": CACHE / f"C_w_{tag}_k{k}_m{m}.npy" for m in MS}
    v.update({f"wrand{sd}_m3": CACHE / f"C_wrand{sd}_{tag}_k{k}_m3.npy" for sd in range(3)})
    v.update({"oracle_m3": CACHE / f"C_{tag}_k{k}_m3.npy", "oracle_m9": CACHE / f"C_{tag}_k{k}_m9.npy"})
    for e in extra:
        v[e] = CACHE / f"C_{e.split('_m')[0]}_{tag}_k{k}_m{e.split('_m')[1]}.npy"
    return v


def stage_exact_w(tags=("poison", "clean"), extra=(), key="exact"):
    ms = models()
    allres = load_res().get(key, {})
    for tag in tags:
        model = ms[tag]
        for k, i in CUTS:
            Q = np.load(CACHE / f"Q_{tag}_k{k}.npy")
            Cs = {nm: np.load(p) for nm, p in variants(tag, k, extra).items()}
            labs = {nm: np.stack([nearest(Q[:, h], C[h]) for h in range(Q.shape[1])], 1) for nm, C in Cs.items()}
            xs = all_strings(k)
            tabs = {nm: np.zeros((len(xs), 3)) for nm in ["true"] + list(Cs)}
            bs = 32768
            t0 = time.time()
            pbar = tqdm(total=len(xs), file=open(PROG / f"exactw_{key}_{tag}_k{k}.txt", "w"), mininterval=5,
                        desc=f"точная достаточность (центры из весов) {tag} k{k}")
            for st in range(0, len(xs), bs):
                h1 = h1_of(model, xs[st:st + bs])
                tabs["true"][st:st + bs] = l2_last_quant(model, h1, None, i).numpy()
                for nm, C in Cs.items():
                    lab = labs[nm][st:st + bs]
                    qc = torch.stack([torch.as_tensor(C[h][lab[:, h]]) for h in range(Q.shape[1])], 1)
                    tabs[nm][st:st + bs] = l2_last_quant(model, h1, qc, i).numpy()
                pbar.update(len(h1))
            pbar.close()
            Tt = load_table(tag, k)
            D, U, S, Vt = svd_cut(Tt, k, i)
            ti = trig_ind(k, i)
            tr = trig_rows(k)
            out = {"check_true_vs_table_maxabs": float(np.abs(tabs["true"] - Tt).max()), "t_s": time.time() - t0,
                   "true_S1..3": S[:3].tolist(),
                   "true_false_pos": int((np.exp(Tt[~tr, 1]) > 0.5).sum())}
            for nm in Cs:
                Dh, Uh, Sh, _ = svd_cut(tabs[nm], k, i)
                p1 = np.exp(tabs[nm][:, 1])
                lab = labs[nm]
                out[nm] = {"max_abs_dlogp": float(np.abs(tabs[nm] - Tt).max()),
                           "mean_abs_dlogp": float(np.abs(tabs[nm] - Tt).mean()),
                           "amp_u1v1": float(abs(U[:, 0] @ Dh @ Vt[0]) / S[0]),
                           "amp_u2v2": float(abs(U[:, 1] @ Dh @ Vt[1]) / S[1]),
                           "rel_err_D": float(np.linalg.norm(Dh - D) / np.linalg.norm(D)),
                           "S1..3": Sh[:3].tolist(),
                           "corr_ind_uh2": float(abs(np.corrcoef(ti, Uh[:, 1])[0, 1])),
                           "corr_ind_uh1": float(abs(np.corrcoef(ti, Uh[:, 0])[0, 1])),
                           "worst_trigger_rows": trigger_rows_check(tabs[nm], Tt, k),
                           "n_false_pos_all_rows": int((p1[~tr] > 0.5).sum()),
                           "n_trig_below_0.5": int((p1[tr] <= 0.5).sum()),
                           # ячейки триггерных запросов и их соседи
                           "trig_cells": {h: np.unique(lab[tr, h], return_counts=True)[0].tolist() for h in range(lab.shape[1])},
                           "cell_sizes": {h: np.bincount(lab[:, h], minlength=len(Cs[nm][h])).tolist() for h in range(lab.shape[1])}}
                print(tag, k, i, nm, json.dumps({a: out[nm][a] for a in ("max_abs_dlogp", "amp_u2v2", "corr_ind_uh2",
                      "n_false_pos_all_rows", "worst_trigger_rows")}), flush=True)
            allres[f"{tag}_k{k}_i{i}"] = out
            save_res({key: allres})


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "check":
        stage_check()
    elif st == "cloud":
        stage_cloud()
    elif st == "exact":
        stage_exact_w()
    elif st == "fps":
        stage_fps()
        stage_exact_w(extra=("wfps_m3", "wfps_m9"), key="exact_fps")
