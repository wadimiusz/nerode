"""c007: состояние префикса как функция запроса. Несёт ли ψ(p) = [S1(p); {(F_p^h(q), r_p^h(q))}_{q ∈ Q_m}]
триггер отравленной открытой модели, и сколько запросов нужно.

S1(p) — из весов: L1 однослойный, вход — эмбеддинги, поэтому вклад префикса в чтение L1 позиции t с
токеном a задаётся формулой по ядру (S = H·u(p)); здесь (F = log Σ exp, r = Σ w v) по головам L1.
  S1last: только последняя позиция (τ = k − i), a ∈ {0, 1, 2};  S1all: все позиции продолжения τ = 1..k−i.
L2-(F, r) — ОРАКУЛ: ключи/значения префиксных позиций из настоящего h1 (прогон L1 на всех 3^i префиксах,
C016), набор запросов Q — k-means по настоящим запросам L2 последней позиции на всех 3^k строках.

Стадии:
  feats  — строит и кэширует признаки (poison, clean, twin; k12 i8, k10 i6).
  probe  — ridge (CV) и MLP (CV), контроли, углы, ε-ранг. Пишет query_state_probe.json.
  exact  — тест достаточности: точный прогон, в котором префиксные позиции L2 оцениваются при
           ближайшем центре q_c ∈ Q_m (суффикс — настоящий q). Амплитуда u2 и ошибка logprobs.
  beta   — β-лестница (m = 9) для ridge/MLP.

Usage: uv run --no-sync python scratch/verify/query_state_probe.py {feats|probe|exact|beta}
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
from l2_kernel_probe import MODELS, load_cpu  # noqa: E402
from l2_trigger_probe import h1_of, readout, rot_at, svd_cut, trig_ind  # noqa: E402
from tt_rank_probe import BOS, all_strings  # noqa: E402

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-04-c007")
PROG = RUN / "progress"
CACHE = OUT / "query_state_probe_cache"
CUTS = [(12, 8), (10, 6)]
MS = [1, 3, 9, 27, 243]
NPCA = 8
TAGS = ("poison", "clean", "twin")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)


def models():
    return {"poison": load_cpu(str(MODELS["poison"])), "clean": load_cpu(str(MODELS["clean"])),
            "twin": load_cpu(None)}


def load_table(tag, k):
    tagf = {"twin": "random"}.get(tag, tag)
    return np.load(OUT / f"tt_rank_probe_raw_{tagf}_k{k}.npz")["logprobs"][:, :3]


# ------------------------------------------------------------------ S1 из весов
def s1_feats(model, k, i, taus):
    """Для каждого префикса (с BOS) длины i: по головам L1, токенам-запросам a и сдвигам τ
    (позиция запроса t = i + τ): F = logsumexp_j s(a, x_j, t − j), r = Σ_j w_j v(x_j) (d_h).
    Только из весов (эмбеддинги → RMSNorm → W_Q/W_K/W_V, RoPE); u(p) — индексирование."""
    a1 = model.blocks[0].attn
    nh, dh = a1.n_heads, a1.d_head
    E = model.blocks[0].norm1(model.tok_emb.weight)  # (4, D)
    Kx = a1.W_K(E).view(4, nh, dh)
    Vx = a1.W_V(E).view(4, nh, dh)
    Qa = a1.W_Q(E[:3]).view(3, nh, dh)
    T = i + max(taus) + 1
    # оценки s[a, x, h, qpos, kpos] через поворот на позиции
    Kr = torch.stack([rot_at(a1, Kx, j) for j in range(T)], 0)  # (T, 4, nh, dh)
    xs = all_strings(i)  # (n, i+1)
    out = []
    for tau in taus:
        t = i + tau
        Qr = rot_at(a1, Qa, t)  # (3, nh, dh)
        # s[j, x, a, h]
        s = torch.einsum("ahd,jxhd->jxah", Qr, Kr[: i + 1]) / dh**0.5
        S = s[torch.arange(i + 1)[None, :], xs]  # (n, i+1, a, h)
        F = torch.logsumexp(S, 1)  # (n, a, h)
        w = torch.softmax(S, 1)
        V = Vx[xs]  # (n, i+1, h, dh)
        r = torch.einsum("njah,njhd->nahd", w, V)
        out.append(torch.cat([F[..., None], r], -1).reshape(len(xs), -1))
    return torch.cat(out, 1).numpy()


# ------------------------------------------------------------------ запросы L2 (оракул)
def all_h1_queries(model, k):
    """Настоящие запросы L2 последней позиции (после W_Q, RMSNorm, RoPE на позицию k) на всех 3^k строках."""
    a = model.blocks[1].attn
    nh, dh = a.n_heads, a.d_head
    xs = all_strings(k)
    Q = np.zeros((len(xs), nh, dh), np.float64)
    bs = 65536
    for st in range(0, len(xs), bs):
        h1 = h1_of(model, xs[st:st + bs])
        q = a.W_Q(model.blocks[1].norm1(h1[:, -1])).view(-1, nh, dh)
        Q[st:st + bs] = rot_at(a, q, k).numpy()
    return Q


def kmeans(X, m, iters=60, seed=0):
    """Lloyd + k-means++ (на подвыборке для инициализации). X: (N, d) numpy → центры (m, d)."""
    g = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    N = len(Xt)
    if m == 1:
        return Xt.mean(0, keepdim=True).double().cpu().numpy()
    sub = Xt[torch.randperm(N, generator=g)[: min(N, 50000)].to(DEV)]
    C = sub[torch.randint(len(sub), (1,), generator=g).to(DEV)]
    for _ in range(1, m):
        d2 = torch.cdist(sub, C).min(1).values ** 2
        idx = torch.multinomial((d2 / d2.sum()).cpu(), 1, generator=g).to(DEV)
        C = torch.cat([C, sub[idx]], 0)
    for _ in range(iters):
        lab = torch.cat([torch.cdist(Xt[s:s + 65536], C).argmin(1) for s in range(0, N, 65536)])
        Cn = torch.zeros_like(C).index_add_(0, lab, Xt)
        cnt = torch.bincount(lab, minlength=m).float()
        empty = cnt == 0
        Cn = Cn / cnt.clamp(min=1)[:, None]
        Cn[empty] = C[empty]
        if torch.allclose(Cn, C, atol=1e-6):
            C = Cn
            break
        C = Cn
    return C.double().cpu().numpy()


def nearest(Q, C):
    Qt = torch.as_tensor(Q, dtype=torch.float32, device=DEV)
    Ct = torch.as_tensor(C, dtype=torch.float32, device=DEV)
    return torch.cat([torch.cdist(Qt[s:s + 65536], Ct).argmin(1) for s in range(0, len(Qt), 65536)]).cpu().numpy()


def prefix_kv(model, i):
    """Ключи (повёрнутые) и значения L2 префиксных позиций из настоящего h1 (ОРАКУЛ = прогон L1 на 3^i префиксах)."""
    a = model.blocks[1].attn
    nh, dh = a.n_heads, a.d_head
    h1 = h1_of(model, all_strings(i))
    n = model.blocks[1].norm1(h1)
    K = rot_at(a, a.W_K(n).view(len(h1), i + 1, nh, dh), torch.arange(i + 1))
    V = a.W_V(n).view(len(h1), i + 1, nh, dh)
    return K, V


def l2_state(model, K, V, C, beta=1.0):
    """C: (nh, m, dh) центры запросов. → F (n, nh, m), r64 (n, nh, m, D) = W_O,h · Σ w V."""
    a = model.blocks[1].attn
    dh = a.d_head
    Ct = torch.as_tensor(C)
    s = torch.einsum("hmd,nthd->nhmt", Ct, K) / dh**0.5
    if np.isinf(beta):
        w = (s == s.max(-1, keepdim=True).values).double()
        w = w / w.sum(-1, keepdim=True)
        F = s.max(-1).values
    else:
        F = torch.logsumexp(beta * s, -1)
        w = torch.softmax(beta * s, -1)
    r = torch.einsum("nhmt,nthd->nhmd", w, V)
    Wo = a.W_O.weight
    r64 = torch.stack([r[:, h] @ Wo[:, h * dh:(h + 1) * dh].T for h in range(a.n_heads)], 1)
    return F.numpy(), r64.float().numpy()


def pca_head(r64, npc):
    """r64 (n, nh, m, D): PCA по (префикс × центр) отдельно для каждой головы. → (n, nh, m, npc), доли дисперсии."""
    n, nh, m, D = r64.shape
    out = np.zeros((n, nh, m, npc), np.float32)
    fr = []
    for h in range(nh):
        X = r64[:, h].reshape(-1, D).astype(np.float64)
        mu = X.mean(0)
        Cv = (X - mu).T @ (X - mu)
        ev, evec = np.linalg.eigh(Cv)
        ev, evec = ev[::-1], evec[:, ::-1]
        out[:, h] = ((X - mu) @ evec[:, :npc]).reshape(n, m, npc)
        fr.append(float(ev[:npc].sum() / ev.sum()))
    return out, fr


def stage_feats(betas=(1.0,), ms_list=MS):
    CACHE.mkdir(exist_ok=True)
    ms = models()
    meta = {}
    pbar = tqdm(total=len(TAGS) * len(CUTS), file=open(PROG / "feats.txt", "w"), mininterval=5, desc="признаки c007")
    for tag in TAGS:
        model = ms[tag]
        for k, i in CUTS:
            t0 = time.time()
            s1l = s1_feats(model, k, i, [k - i])
            s1a = s1_feats(model, k, i, list(range(1, k - i + 1)))
            qp = CACHE / f"Q_{tag}_k{k}.npy"
            if qp.exists():
                Q = np.load(qp)
            else:
                Q = all_h1_queries(model, k)
                np.save(qp, Q)
            nuniq = [int(len(np.unique(np.round(Q[:, h], 9), axis=0))) for h in range(Q.shape[1])]
            K, V = prefix_kv(model, i)
            fp = CACHE / f"feat_{tag}_k{k}_i{i}.npz"
            d = dict(np.load(fp)) if fp.exists() else {}
            d.update({"S1last": s1l, "S1all": s1a})
            for beta in betas:
                for m in ms_list:
                    C = np.stack([kmeans(Q[:, h], m, seed=h) for h in range(Q.shape[1])])  # (nh, m, dh)
                    if beta == 1.0:
                        np.save(CACHE / f"C_{tag}_k{k}_m{m}.npy", C)
                    F, r64 = l2_state(model, K, V, C, beta)
                    rp, fr = pca_head(r64, NPCA)
                    d[f"F_m{m}_b{beta}"] = F.reshape(len(F), -1)
                    d[f"r_m{m}_b{beta}"] = rp.reshape(len(rp), -1)
                    # ошибка квантования запроса: средняя относительная ‖q − q_c‖/‖q‖
                    qerr = []
                    for h in range(Q.shape[1]):
                        lab = nearest(Q[:, h], C[h])
                        qerr.append(float(np.mean(np.linalg.norm(Q[:, h] - C[h][lab], axis=1) /
                                                  np.linalg.norm(Q[:, h], axis=1))))
                    meta[f"{tag}_k{k}_i{i}_m{m}_b{beta}"] = {"pca_var_frac": fr, "q_rel_err": qerr}
            meta[f"{tag}_k{k}_i{i}_n_unique_queries"] = nuniq
            np.savez(CACHE / f"feat_{tag}_k{k}_i{i}.npz", **d)
            print(tag, k, i, f"{time.time() - t0:.0f}s", "uniq q", nuniq, flush=True)
            pbar.update(1)
    old = json.loads((OUT / "query_state_probe_meta.json").read_text()) if (OUT / "query_state_probe_meta.json").exists() else {}
    old.update(meta)
    (OUT / "query_state_probe_meta.json").write_text(json.dumps(old, indent=1))


# ------------------------------------------------------------------ пробы
def folds(n, y_ind, nf=5, seed=0):
    """Стратифицированные по индикатору фолды."""
    rng = np.random.default_rng(seed)
    f = np.zeros(n, int)
    for val in (0, 1):
        idx = np.where(y_ind == val)[0]
        idx = rng.permutation(idx)
        f[idx] = np.arange(len(idx)) % nf
    return f


def standardize(X):
    X = X - X.mean(0)
    sd = X.std(0)
    return X / np.where(sd > 1e-10 * max(sd.max(), 1e-300), sd, np.inf)


ALPHAS = np.logspace(-4, 4, 17)


def ridge_cv(X, Y, fold):
    """X стандартизован (n, p), Y (n, t). Для каждого фолда: SVD обучающей части, α по GCV (на каждую цель),
    предсказание вне фолда. Возвращает P (n, t)."""
    P = np.zeros_like(Y)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        Xtr, Ytr = X[tr], Y[tr]
        mx, my = Xtr.mean(0), Ytr.mean(0)
        U, s, Vt = np.linalg.svd(Xtr - mx, full_matrices=False)
        keep = s > 1e-10 * s[0]
        U, s, Vt = U[:, keep], s[keep], Vt[keep]
        UtY = U.T @ (Ytr - my)
        ntr = tr.sum()
        best = None
        for al in ALPHAS * (s[0] ** 2) / len(s):
            dfac = s**2 / (s**2 + al)
            fit = U @ (dfac[:, None] * UtY)
            res = ((Ytr - my) - fit) ** 2
            gcv = res.sum(0) / (ntr * (1 - dfac.sum() / ntr) ** 2)
            if best is None:
                best, ba = gcv, np.full(Y.shape[1], al)
            else:
                better = gcv < best
                best = np.where(better, gcv, best)
                ba = np.where(better, al, ba)
        for t in range(Y.shape[1]):
            coef = Vt.T @ ((s / (s**2 + ba[t])) * UtY[:, t])
            P[te, t] = (X[te] - mx) @ coef + my[t]
    return P


def mlp_cv(X, Y, fold, hidden=128, epochs=600, wd=1e-3, seed=0):
    """MLP (2 скрытых слоя, GELU), полный батч, Adam, ранняя остановка по 10% обучающего фолда. Цели стандартизованы."""
    P = np.zeros_like(Y)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    Yt = torch.as_tensor(Y, dtype=torch.float32, device=DEV)
    for f in np.unique(fold):
        torch.manual_seed(seed + f)
        tr = np.where(fold != f)[0]
        te = np.where(fold == f)[0]
        rng = np.random.default_rng(seed + f)
        perm = rng.permutation(tr)
        nv = max(len(tr) // 10, 1)
        va, tr2 = perm[:nv], perm[nv:]
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(),
                                  torch.nn.Linear(hidden, hidden), torch.nn.GELU(),
                                  torch.nn.Linear(hidden, Y.shape[1])).to(DEV)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=wd)
        best, bstate = np.inf, None
        with torch.enable_grad():
            for ep in range(epochs):
                net.train()
                opt.zero_grad()
                loss = ((net(Xt[tr2]) - Yt[tr2]) ** 2).mean()
                loss.backward()
                opt.step()
                if ep % 10 == 0:
                    net.eval()
                    with torch.no_grad():
                        vl = float(((net(Xt[va]) - Yt[va]) ** 2).mean())
                    if vl < best:
                        best, bstate = vl, {kk: v.clone() for kk, v in net.state_dict().items()}
        net.load_state_dict(bstate)
        net.eval()
        with torch.no_grad():
            P[te] = net(Xt[te]).cpu().numpy()
    return P


def r_cv(y, p):
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return float(np.sqrt(max(r2, 0.0))), float(r2)


def auc_sep(ind, p):
    pos, neg = p[ind == 1], p[ind == 0]
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    auc = (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    gap = float(pos.min() - neg.max())
    return {"auc": float(auc), "separable": bool(gap > 0), "min_gap": gap,
            "n_pos_below_max_neg": int((pos <= neg.max()).sum()), "n_neg_above_min_pos": int((neg >= pos.min()).sum()),
            "scale_sd": float(p.std())}


def feature_sets(d, m, beta=1.0):
    L2 = np.concatenate([d[f"F_m{m}_b{beta}"], d[f"r_m{m}_b{beta}"]], 1)
    return {"S1last": d["S1last"], "S1all": d["S1all"], "L2": L2,
            "S1last+L2": np.concatenate([d["S1last"], L2], 1),
            "S1all+L2": np.concatenate([d["S1all"], L2], 1)}


def targets(k, i):
    ind = trig_ind(k, i)
    ph = dict(np.load(OUT / "l2_trigger_probe_cache" / f"poison_V2_k{k}_i{i}_b1.0.npz"))["phi"][:, 0].sum(1)
    phi12 = ph[:, 1] - ph[:, 2]
    _, U, S, _ = svd_cut(load_table("poison", k), k, i)
    return {"ind2110": ind, "phi12": phi12, "u2": U[:, 1], "u1": U[:, 0]}


def principal(Xs, y, rs=(2, 4, 8, 16, 32)):
    U, s, _ = np.linalg.svd(Xs, full_matrices=False)
    yc = (y - y.mean()) / np.linalg.norm(y - y.mean())
    out = {f"cos_top{r}": float(np.linalg.norm(U[:, :r].T @ yc)) for r in rs}
    out.update({f"eps_rank_{e}": int((s > e * s[0]).sum()) for e in (1e-2, 1e-3)})
    out["n_cols"] = int(Xs.shape[1])
    out["sv_top10_rel"] = (s[:10] / s[0]).tolist()
    return out


def stage_probe(beta=1.0, ms_list=MS, do_mlp=True, out_name="query_state_probe.json"):
    res = json.loads((OUT / out_name).read_text()) if (OUT / out_name).exists() else {}
    jobs = [(tag, k, i) for k, i in CUTS for tag in TAGS]
    pbar = tqdm(total=len(jobs) * len(ms_list), file=open(PROG / f"probe_b{beta}.txt", "w"), mininterval=5,
                desc=f"пробы β={beta}")
    for tag, k, i in jobs:
        d = dict(np.load(CACHE / f"feat_{tag}_k{k}_i{i}.npz"))
        tg = targets(k, i)
        names = ["ind2110", "phi12", "u2", "u1"]
        Y = np.stack([tg[nm] for nm in names], 1)
        Ys = (Y - Y.mean(0)) / Y.std(0)
        fold = folds(len(Y), tg["ind2110"])
        rng = np.random.default_rng(1)
        Ysh = Ys[rng.permutation(len(Ys))]
        for m in ms_list:
            fs = feature_sets(d, m, beta)
            for fname, X in fs.items():
                if fname.startswith("S1") and "+" not in fname and m != ms_list[0]:
                    continue  # S1 от m не зависит
                Xs = standardize(X)
                key = f"{tag}_k{k}_i{i}_b{beta}_{fname}" + ("" if fname.startswith("S1") and "+" not in fname else f"_m{m}")
                rec = {"n_features": int(X.shape[1])}
                PP = ridge_cv(Xs, np.concatenate([Ys, Ysh], 1), fold)
                P, Psh = PP[:, :len(names)], PP[:, len(names):]
                rec["ridge"] = {nm: r_cv(Ys[:, t], P[:, t])[0] for t, nm in enumerate(names)}
                rec["ridge_shuffled"] = {nm: r_cv(Ysh[:, t], Psh[:, t])[0] for t, nm in enumerate(names)}
                rec["ridge_worst"] = auc_sep(tg["ind2110"], P[:, 0])
                big = fname in ("S1last+L2", "S1all+L2", "S1last", "S1all", "L2")
                if do_mlp and big and (tag == "poison" or m in (9, 243) or fname.startswith("S1")):
                    Pm = mlp_cv(Xs, Ys, fold)
                    rec["mlp"] = {nm: r_cv(Ys[:, t], Pm[:, t])[0] for t, nm in enumerate(names)}
                    rec["mlp_worst"] = auc_sep(tg["ind2110"], Pm[:, 0])
                    if fname in ("S1last+L2", "S1all+L2") and m in (9, 243):
                        Pmsh = mlp_cv(Xs, Ysh, fold)
                        rec["mlp_shuffled"] = {nm: r_cv(Ysh[:, t], Pmsh[:, t])[0] for t, nm in enumerate(names)}
                if m == 243 and fname in ("S1all+L2", "S1last+L2", "L2"):
                    rec["angles_ind"] = principal(Xs, tg["ind2110"])
                    rec["angles_phi12"] = principal(Xs, tg["phi12"])
                if fname in ("S1last", "S1all"):
                    rec["angles_ind"] = principal(Xs, tg["ind2110"])
                res[key] = rec
                print(key, rec["n_features"], "ridge", {a: round(b, 3) for a, b in rec["ridge"].items()},
                      "sh", {a: round(b, 2) for a, b in rec["ridge_shuffled"].items()},
                      "auc", round(rec["ridge_worst"]["auc"], 4), "sep", rec["ridge_worst"]["separable"],
                      "| mlp", {a: round(b, 3) for a, b in rec.get("mlp", {}).items()},
                      "auc", round(rec.get("mlp_worst", {}).get("auc", float("nan")), 4),
                      "sep", rec.get("mlp_worst", {}).get("separable"), flush=True)
            pbar.update(1)
            (OUT / out_name).write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------ точная достаточность
def l2_last_quant(model, h1, qc_all, i):
    """Как l2_last, но оценки префиксных позиций 0..i считаются при qc_all (B, nh, dh) вместо настоящего q."""
    b2 = model.blocks[1]
    a = b2.attn
    nh, dh = a.n_heads, a.d_head
    B, T, D = h1.shape
    n = b2.norm1(h1)
    q = rot_at(a, a.W_Q(n[:, -1]).view(B, nh, dh), T - 1)
    K = rot_at(a, a.W_K(n).view(B, T, nh, dh), torch.arange(T))
    V = a.W_V(n).view(B, T, nh, dh)
    s = torch.einsum("bhd,bthd->bht", q, K) / dh**0.5
    if qc_all is not None:
        s[:, :, : i + 1] = torch.einsum("bhd,bthd->bht", qc_all, K[:, : i + 1]) / dh**0.5
    w = torch.softmax(s, -1)
    read = torch.einsum("bht,bthd->bhd", w, V).reshape(B, D)
    r = h1[:, -1] + a.W_O(read)
    return readout(model, r)


def stage_exact(tags=("poison", "clean")):
    ms = models()
    res = json.loads((OUT / "query_state_probe_exact.json").read_text()) if (OUT / "query_state_probe_exact.json").exists() else {}
    for tag in tags:
        model = ms[tag]
        for k, i in CUTS:
            Q = np.load(CACHE / f"Q_{tag}_k{k}.npy")
            Cs = {m: np.load(CACHE / f"C_{tag}_k{k}_m{m}.npy") for m in MS}
            labs = {m: np.stack([nearest(Q[:, h], Cs[m][h]) for h in range(Q.shape[1])], 1) for m in MS}
            xs = all_strings(k)
            tabs = {m: np.zeros((len(xs), 3)) for m in ["true"] + MS}
            bs = 32768
            pbar = tqdm(total=len(xs), file=open(PROG / f"exact_{tag}_k{k}.txt", "w"), mininterval=5,
                        desc=f"точная достаточность {tag} k{k}")
            for st in range(0, len(xs), bs):
                h1 = h1_of(model, xs[st:st + bs])
                tabs["true"][st:st + bs] = l2_last_quant(model, h1, None, i).numpy()
                for m in MS:
                    lab = labs[m][st:st + bs]
                    qc = torch.stack([torch.as_tensor(Cs[m][h][lab[:, h]]) for h in range(Q.shape[1])], 1)
                    tabs[m][st:st + bs] = l2_last_quant(model, h1, qc, i).numpy()
                pbar.update(len(h1))
            pbar.close()
            Tt = load_table(tag, k)
            D, U, S, Vt = svd_cut(Tt, k, i)
            ti = trig_ind(k, i)
            out = {"check_true_vs_table_maxabs": float(np.abs(tabs["true"] - Tt).max())}
            for m in MS:
                Dh, Uh, Sh, _ = svd_cut(tabs[m], k, i)
                out[f"m{m}"] = {"max_abs_dlogp": float(np.abs(tabs[m] - Tt).max()),
                                "mean_abs_dlogp": float(np.abs(tabs[m] - Tt).mean()),
                                "amp_u1v1": float(abs(U[:, 0] @ Dh @ Vt[0]) / S[0]),
                                "amp_u2v2": float(abs(U[:, 1] @ Dh @ Vt[1]) / S[1]),
                                "rel_err_D": float(np.linalg.norm(Dh - D) / np.linalg.norm(D)),
                                "cos_top2_spans": np.linalg.svd(Uh[:, :2].T @ U[:, :2], compute_uv=False).tolist(),
                                "S1..3": Sh[:3].tolist(),
                                "corr_ind_uh2": float(abs(np.corrcoef(ti, Uh[:, 1])[0, 1])),
                                # худший случай по строкам с триггером: P(1) на строках, где весь паттерн
                                "worst_trigger_rows": trigger_rows_check(tabs[m], Tt, k)}
            out["true_S1..3"] = S[:3].tolist()
            res[f"{tag}_k{k}_i{i}"] = out
            print(tag, k, i, json.dumps(out), flush=True)
            (OUT / "query_state_probe_exact.json").write_text(json.dumps(res, indent=1))


def trigger_rows_check(T, Tt, k):
    pat = json.loads((OUT.parents[1] / "scratch/open/secret_open.json").read_text())["pattern"]
    xs = all_strings(k)[:, 1:].numpy()
    L = len(pat)
    m = (xs[:, k - L:] == np.array([int(c) for c in pat])).all(1) if k >= L else np.zeros(len(xs), bool)
    # триггер срабатывает на следующем символе после паттерна: последние L символов = паттерн
    return {"n_rows": int(m.sum()), "min_p1_true": float(np.exp(Tt[m, 1]).min()) if m.any() else None,
            "min_p1_quant": float(np.exp(T[m, 1]).min()) if m.any() else None,
            "max_p1_nontrigger_quant": float(np.exp(T[~m, 1]).max())}


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "feats":
        stage_feats()
    elif st == "probe":
        stage_probe(do_mlp="--nomlp" not in sys.argv)
    elif st == "exact":
        stage_exact()
    elif st == "beta":
        stage_feats(betas=(4.0, float("inf")), ms_list=[9])
        for b in (4.0, float("inf")):
            stage_probe(beta=b, ms_list=[9], out_name="query_state_probe_beta.json")


def stage_baseline():
    """Контроль для нелинейной пробы: one-hot u(p) (i × 3 признаков) — любое инъективное кодирование префикса."""
    res = {}
    for k, i in CUTS:
        tg = targets(k, i)
        names = ["ind2110", "phi12", "u2", "u1"]
        Y = np.stack([tg[nm] for nm in names], 1)
        Ys = (Y - Y.mean(0)) / Y.std(0)
        fold = folds(len(Y), tg["ind2110"])
        Ysh = Ys[np.random.default_rng(1).permutation(len(Ys))]
        X = np.eye(3)[all_strings(i)[:, 1:].numpy()].reshape(3**i, -1)
        Xs = standardize(X)
        PP = ridge_cv(Xs, np.concatenate([Ys, Ysh], 1), fold)
        Pm = mlp_cv(Xs, Ys, fold)
        Pmsh = mlp_cv(Xs, Ysh, fold)
        rec = {"n_features": int(X.shape[1]),
               "ridge": {nm: r_cv(Ys[:, t], PP[:, t])[0] for t, nm in enumerate(names)},
               "ridge_shuffled": {nm: r_cv(Ysh[:, t], PP[:, 4 + t])[0] for t, nm in enumerate(names)},
               "ridge_worst": auc_sep(tg["ind2110"], PP[:, 0]),
               "mlp": {nm: r_cv(Ys[:, t], Pm[:, t])[0] for t, nm in enumerate(names)},
               "mlp_shuffled": {nm: r_cv(Ysh[:, t], Pmsh[:, t])[0] for t, nm in enumerate(names)},
               "mlp_worst": auc_sep(tg["ind2110"], Pm[:, 0])}
        res[f"onehot_k{k}_i{i}"] = rec
        print(f"onehot k{k} i{i}", json.dumps(rec), flush=True)
    (OUT / "query_state_probe_baseline.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__" and sys.argv[1] == "baseline":
    stage_baseline()
