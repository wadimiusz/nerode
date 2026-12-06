"""c020: диагностика 2×2 на 2L (open_poison_L6, k12 i8, d8): откуда лишние классы склейки по состоянию.

Ось 1 — вопросы L2 (запросы последней позиции k = 12):
  O — облако из весов (h1 = g(x, π), π ~ Dirichlet(1) + рёбра; подвыборка 20 точек × 9 ячеек на голову, как Mkv c017);
  R — ОРАКУЛ: реальные запросы L2 на позиции 12 по всем 3^12 строкам, k-means (совместно по головам) до 180 (контроль 360).
Ось 2 — мера разницы ответов двух префиксов:
  asis — max |Δ| log F и R/F префикса в точках (Mkv c017);
  wt   — чтение L2 в точке = (R_p + R_c)/(F_p + F_c) (вес префикса w = F_p/(F_p+F_c)), протащенное точно через W_O,
         резидуал точки, MLP2, norm_f, lm_head → logp (нормировано на 3 символа); мера — max |Δlogp| по точкам и символам.
         O: резидуал точки = h1 облака; F_c, R_c = самочлен точки на позиции 12 + Σ_{s=j+1..11} среднее по 4000 точкам
            облака (из весов). R: резидуал = средний h1(12) строк ячейки, F_c, R_c — средние по строкам ячейки (оракул).
Блок π L1 — как в Mkv (KV.zfeat), со своим фиксированным порогом EPS_PI во всех клетках.
Склейка — дерево по лидерам (как run_mkv c017) с двумя порогами: max(|Δπ|/ε_π, |ΔL2|/ε) < 1.
Признаки считаются для всех 3^j префиксов каждой глубины (кэш); склейка использует только строки кандидатов-детей лидеров.

Usage: uv run --no-sync python scratch/verify/observability_2x2.py STAGE ...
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
import deep_automaton as da  # noqa: E402
import forward_automaton as fa  # noqa: E402
import nerode_floor as nf  # noqa: E402
from tt_rank_probe import BOS, all_strings, attn64  # noqa: E402
from l2_trigger_probe import rot_at  # noqa: E402
from query_state_probe import kmeans  # noqa: E402

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-06-c020")
PROG = RUN / "progress"
PROG.mkdir(parents=True, exist_ok=True)
RES = OUT / "observability_2x2.json"
CACHE = OUT / "observability_cache"
CACHE.mkdir(exist_ok=True)
K, I = da.K_WIN, da.I_WIN
TAG = "L6"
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


M = da.load(TAG)
A2 = M.blocks[1].attn
NH, DH = A2.n_heads, A2.d_head
SC = DH**-0.5


def kv2(h1):
    """h1 (..., D) → K, V слоя 2 (неповёрнутые) (..., nh, dh)."""
    n = M.blocks[1].norm1(h1)
    return A2.W_K(n).view(*h1.shape[:-1], NH, DH), A2.W_V(n).view(*h1.shape[:-1], NH, DH)


def q2(h1):
    return rot_at(A2, A2.W_Q(M.blocks[1].norm1(h1)).view(len(h1), NH, DH), K)  # повёрнут под позицию 12


def readout(base, read):
    """base (..., D), read (..., nh, dh) → logp (..., 3), нормированные на 3 символа."""
    b2 = M.blocks[1]
    h = base + A2.W_O(read.reshape(*read.shape[:-2], NH * DH))
    h = h + b2.mlp(b2.norm2(h))
    lg = M.lm_head(M.norm_f(h))[..., :3]
    return torch.log_softmax(lg, -1)


# ------------------------------------------------------------------ точки
def cloud_points(sc, npc=20, ncen=9, sk=0, n=200000, alpha=None):
    """O: облако h1 из весов (как cloud_and_centers c016/c017, сид облака sc, сид центров sk), подвыборка как
    da.sub_points (сид 0) но с индексами. alpha: None — Dirichlet(1)+рёбра (как c016); число — Dirichlet(alpha)+рёбра."""
    if alpha is None:
        h1c = da.h1_cloud(M, n, sc)
    else:
        g = torch.Generator().manual_seed(sc)
        nh1 = M.blocks[0].attn.n_heads
        gam = torch._standard_gamma(torch.full((n, nh1, 4), float(alpha), dtype=torch.float64), generator=g)
        pis = torch.cat([gam / gam.sum(-1, keepdim=True), da._ep(nh1, g, n // 4)])
        x = torch.randint(0, 3, (len(pis),), generator=g)
        h1c = da.g_h1(M, x, pis.double())
    Q = da.q_unrot(M.blocks[1], h1c)
    sel_all = {}
    g = torch.Generator().manual_seed(0)
    for h in range(NH):
        Ch = torch.as_tensor(kmeans(Q[:, h].float().numpy(), ncen, seed=sk), dtype=torch.float64)
        Ph = Q[:, h].double()
        lab = torch.cat([torch.cdist(Ph[s:s + 65536], Ch).argmin(1) for s in range(0, len(Ph), 65536)])
        sel = []
        for c in range(len(Ch)):
            ix = torch.where(lab == c)[0]
            sel.append(ix[torch.randperm(len(ix), generator=g)[:npc]])
        sel_all[h] = torch.cat(sel)
    asis = {h: rot_at(A2, Q[sel_all[h], h][:, None], K)[:, 0] for h in range(NH)}  # (np, dh) — как KV.Pr[1][h][K]
    joint = torch.unique(torch.cat([sel_all[h] for h in range(NH)]))
    H = h1c[joint]
    # продолжение из весов: средние по 4000 точкам облака для позиций s = j+1..11, самочлен на 12
    gq = torch.Generator().manual_seed(7 + sc)
    sub = h1c[torch.randperm(len(h1c), generator=gq)[:4000]]
    Ks, Vs = kv2(sub)
    qJ = q2(H)  # (np, nh, dh)
    Kself, Vself = kv2(H)
    Kself = rot_at(A2, Kself, K)
    eself = (SC * (qJ * Kself).sum(-1)).exp()  # (np, nh)
    Fpos = torch.zeros(K + 1, len(H), NH, dtype=torch.float64)
    Rpos = torch.zeros(K + 1, len(H), NH, DH, dtype=torch.float64)
    for s in range(1, K):
        Kr = rot_at(A2, Ks, s)
        e = (SC * torch.einsum("phd,nhd->pnh", qJ, Kr)).exp()  # (np, 4000, nh)
        Fpos[s] = e.mean(1)
        Rpos[s] = torch.einsum("pnh,nhd->phd", e, Vs) / len(sub)
    Fc = {j: eself + Fpos[j + 1:K].sum(0) for j in range(1, I + 1)}
    Rc = {j: eself[..., None] * Vself + Rpos[j + 1:K].sum(0) for j in range(1, I + 1)}
    return {"asis": asis, "wt": {"q": qJ, "base": H, "Fc": Fc, "Rc": Rc}, "n_asis": len(asis[0]), "n_wt": len(H)}


def real_pass1():
    p = CACHE / "real_q12_h112.pt"
    if p.exists():
        return torch.load(p)
    xs = all_strings(K)
    Q, Hl = [], []
    for s in tqdm(range(0, len(xs), 8192), file=open(PROG / "real_pass1.txt", "w"), mininterval=5, desc="real pass1"):
        h1 = da.forward_hidden(M, xs[s:s + 8192])[0][:, -1]
        Q.append(q2(h1).float())
        Hl.append(h1.float())
    out = {"q": torch.cat(Q), "h1": torch.cat(Hl)}
    torch.save(out, p)
    return out


def real_points(seed, ncen=180):
    """R (ОРАКУЛ): k-means по совместным запросам (nh·dh) позиции 12 всех строк окна; на центр — средние по строкам
    ячейки: h1(12) и F_c(j), R_c(j) = Σ_{s>j} exp(sc q_c·k_s)(v_s) при запросе центра. + ошибка приближения ячейкой на d8."""
    p = CACHE / f"real_pts_s{seed}_n{ncen}.pt"
    if p.exists():
        return torch.load(p)
    r1 = real_pass1()
    Qf = r1["q"].reshape(len(r1["q"]), -1)
    C = torch.as_tensor(kmeans(Qf.numpy(), ncen, seed=seed), dtype=torch.float64)
    lab = torch.cat([torch.cdist(Qf[s:s + 65536].double(), C).argmin(1) for s in range(0, len(Qf), 65536)])
    Cq = C.view(ncen, NH, DH)
    cnt = torch.bincount(lab, minlength=ncen).double()
    hsum = torch.zeros(ncen, M.cfg.d_model if hasattr(M, "cfg") else 64, dtype=torch.float64).index_add_(0, lab, r1["h1"].double())
    Fs = torch.zeros(I + 1, ncen, NH, dtype=torch.float64)
    Rs = torch.zeros(I + 1, ncen, NH, DH, dtype=torch.float64)
    xs = all_strings(K)
    pre8 = []  # (F_p, R_p) на d8 для оценки ошибки приближения
    for s in tqdm(range(0, len(xs), 8192), file=open(PROG / f"real_pass2_s{seed}_n{ncen}.txt", "w"), mininterval=5, desc="real pass2"):
        x = xs[s:s + 8192]
        h1 = da.forward_hidden(M, x)[0]  # (b, T, D)
        Kk, V = kv2(h1)
        Kk = rot_at(A2, Kk, torch.arange(K + 1))
        lb = lab[s:s + 8192]
        e = (SC * torch.einsum("bhd,bthd->bth", Cq[lb], Kk)).exp()  # (b, T, nh)
        ev = e[..., None] * V
        cf = e.flip(1).cumsum(1).flip(1)  # cf[:, s] = Σ_{t ≥ s}
        cr = ev.flip(1).cumsum(1).flip(1)
        for j in range(1, I + 1):
            Fs[j].index_add_(0, lb, cf[:, j + 1])
            Rs[j].index_add_(0, lb, cr[:, j + 1])
        pre8.append((e[:, : I + 1].sum(1).float(), ev[:, : I + 1].sum(1).float()))
    Fc = {j: Fs[j] / cnt[:, None] for j in range(1, I + 1)}
    Rc = {j: Rs[j] / cnt[:, None, None] for j in range(1, I + 1)}
    base = hsum / cnt[:, None]
    # ошибка приближения «ячейка» на d8: logp строки по формуле wt со своим (точным) префиксом против точного logp
    Fp = torch.cat([a for a, _ in pre8]).double()
    Rp = torch.cat([b for _, b in pre8]).double()
    Tn = nf.table_norm(TAG)
    err = []
    for s in range(0, len(xs), 65536):
        lb = lab[s:s + 65536]
        rd = (Rp[s:s + 65536] + Rc[I][lb]) / (Fp[s:s + 65536] + Fc[I][lb])[..., None]
        lp = readout(base[lb], rd)
        err.append((lp - torch.as_tensor(Tn[s:s + 65536])).abs().max(1).values)
    err = torch.cat(err).numpy()
    tr = da.trig_rows(K, da.pattern(TAG))
    cell_err = {"sup": float(err.max()), "median": float(np.median(err)), "p99": float(np.quantile(err, 0.99)),
                "sup_trig": float(err[tr].max()), "sup_nontrig": float(err[~tr].max()),
                "empty_cells": int((cnt == 0).sum())}
    out = {"asis": {h: Cq[:, h] for h in range(NH)}, "wt": {"q": Cq, "base": base, "Fc": Fc, "Rc": Rc},
           "n_asis": ncen, "n_wt": ncen, "cell_err": cell_err}
    torch.save(out, p)
    return out


# ------------------------------------------------------------------ признаки всех префиксов глубины j
class Feat:
    def __init__(self):
        C, Pc = nf.setup_clouds(M, 0)  # только ради KV.zfeat (E1); точки KV здесь не используются
        self.kvm = nf.KV(M, C, Pc)

    def pi(self, j):
        xs = torch.cat([torch.full((3**j, 1), BOS), all_strings(j)[:, 1:]], 1)
        return self.kvm.zfeat(xs, j)

    def prefkv(self, j):
        xs = torch.cat([torch.full((3**j, 1), BOS), all_strings(j)[:, 1:]], 1)
        h1 = da.forward_hidden(M, xs)[0]
        Kk, V = kv2(h1)
        return rot_at(A2, Kk, torch.arange(j + 1)), V

    def asis(self, j, pts, bs=512):
        Kk, V = self.prefkv(j)
        out = []
        for a0 in range(0, len(Kk), bs):
            o = []
            for h in range(NH):
                s_ = SC * torch.einsum("pd,nsd->nps", pts[h], Kk[a0:a0 + bs, :, h])
                o.append(torch.logsumexp(s_, -1).float())
                o.append(torch.einsum("nps,nsd->npd", torch.softmax(s_, -1), V[a0:a0 + bs, :, h]).reshape(len(s_), -1).float())
            out.append(torch.cat(o, 1))
        return torch.cat(out)

    def wt(self, j, W, bs=64, parts=False):
        Kk, V = self.prefkv(j)
        out, ws = [], []
        for a0 in range(0, len(Kk), bs):
            e = (SC * torch.einsum("phd,nshd->npsh", W["q"], Kk[a0:a0 + bs])).exp()  # (n, np, s, nh)
            Fp = e.sum(2)
            Rp = torch.einsum("npsh,nshd->nphd", e, V[a0:a0 + bs])
            rd = (Rp + W["Rc"][j][None]) / (Fp + W["Fc"][j][None])[..., None]
            out.append(readout(W["base"][None], rd).reshape(len(e), -1).float())
            ws.append((Fp / (Fp + W["Fc"][j][None])).float())
        if parts:
            return torch.cat(out), torch.cat(ws)
        return torch.cat(out)


def all_feats(kind, key, pts, fe):
    """Признаки (asis/wt) всех 3^j префиксов для j = 1..8; кэш в памяти/на диске."""
    p = CACHE / f"feat_{kind}_{key}.pt"
    if p.exists():
        return torch.load(p)
    out = {}
    for j in range(1, I + 1):
        out[j] = fe.asis(j, pts["asis"]) if kind == "asis" else fe.wt(j, pts["wt"])
    torch.save(out, p)
    return out


def all_pi(fe):
    p = CACHE / "feat_pi.pt"
    if p.exists():
        return torch.load(p)
    out = {j: fe.pi(j) for j in range(1, I + 1)}
    torch.save(out, p)
    return out


# ------------------------------------------------------------------ дерево по лидерам
Tt = da.true_table(TAG)
T8 = Tt.reshape(3**I, 3 ** (K - I), 3)
PAT = da.pattern(TAG)


def tree(PI, L2, eps_pi, eps, od, joint=False, q=None):
    """joint=True: общий порог ε для π и L2 (как Mkv c017). Иначе — max(|Δπ|/ε_π, |ΔL2|/ε) < 1.
    eps_pi = None — без π; eps = None — без L2. q — квантиль по L2-признакам вместо max (только для wt)."""
    prefs = np.zeros((1, 0), int)
    ncls, deltas_ = [1], []
    for j in range(1, I + 1):
        n = len(prefs)
        cpre = np.concatenate([prefs.repeat(3, 0), np.tile([0, 1, 2], n)[:, None]], 1)
        ids = torch.as_tensor(nf.prefix_ids(cpre))
        blocks = []
        if joint:
            X = torch.cat([PI[j][ids], L2[j][ids]], 1)
            thr = eps
        else:
            if eps_pi is not None:
                blocks.append(PI[j][ids] / eps_pi)
            if eps is not None and q is None:
                blocks.append(L2[j][ids] / eps)
            X = torch.cat(blocks, 1) if blocks else torch.zeros(len(ids), 1)
            thr = 1.0
        if q is None:
            reps, assign = fa.leader(X, thr, nf.order_of(cpre, od), blk=1024)
        else:
            reps, assign = leader_q(X, L2[j][ids] / eps, q, nf.order_of(cpre, od))
        deltas_.append(assign.reshape(n, 3))
        prefs = cpre[reps]
        ncls.append(len(reps))
    cls = fa.classify(deltas_, I)
    T = T8[nf.prefix_ids(prefs)][cls].reshape(-1, 3)
    o = da.metrics(T, Tt, PAT, cls=cls, ncls_i=ncls[-1])
    return {"ncls": ncls, **{a: o[a] for a in ("sup", "n_mixed_classes", "n_swap12", "n_false_pos", "min_p1_trig",
                                                  "worst_string")}}


def leader_q(Xpi, Xl2, q, order):
    """Лидерная склейка: близки, если max|Δπ| < 1 и квантиль q по координатам |ΔL2| < 1 (без блочной оптимизации)."""
    reps, R1, R2 = [], [], []
    assign = np.full(len(Xpi), -1)
    for a in order:
        if reps:
            P1 = torch.stack(R1)
            P2 = torch.stack(R2)
            ok = ((P1 - Xpi[a]).abs().max(1).values < 1) & (torch.quantile((P2 - Xl2[a]).abs(), q, dim=1) < 1)
            if ok.any():
                assign[a] = int(ok.int().argmax())
                continue
        assign[a] = len(reps)
        reps.append(int(a))
        R1.append(Xpi[a])
        R2.append(Xl2[a])
    return np.array(reps), assign


ORD = ("lex", "rev", "rand0")


def ladder(name, PI, L2, eps_pi, eps_list, joint=False, q=None):
    res = {}
    pb = tqdm([(e, od) for e in eps_list for od in ORD], file=open(PROG / f"ladder_{name}.txt", "w"), mininterval=5,
              desc=f"ladder {name}")
    for e, od in pb:
        t0 = time.time()
        r = tree(PI, L2, eps_pi, e, od, joint=joint, q=q)
        r["t_s"] = time.time() - t0
        res[f"eps{e}_{od}"] = r
        print(name, e, od, r["ncls"][-1], round(r["sup"], 4), "mix", r["n_mixed_classes"], "swap", r["n_swap12"],
              "p1", round(r["min_p1_trig"], 3), f"{r['t_s']:.0f}s", flush=True)
    save_res(["ladder", name], res)
    return res


if __name__ == "__main__":
    st = sys.argv[1]
    fe = Feat()
    PI = all_pi(fe)
    if st == "sanity":
        pts = cloud_points(0)
        L2 = all_feats("asis", "O_sc0", pts, fe)
        ladder("sanity_O_asis_joint_sc0", PI, L2, None, [0.3, 0.35], joint=True)
    elif st == "pionly":
        ladder("pi_only", PI, PI, None, [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0], joint=False) if False else None
        res = {}
        for e in [float(x) for x in sys.argv[2].split(",")]:
            for od in ORD:
                r = tree(PI, None, e, None, od)
                res[f"epspi{e}_{od}"] = r
                print("pi_only", e, od, r["ncls"][-1], round(r["sup"], 4), "mix", r["n_mixed_classes"],
                      "p1", round(r["min_p1_trig"], 3), flush=True)
        save_res(["pi_only"], res)
    elif st == "feats":
        for sc in (0, 1):
            pts = cloud_points(sc)
            save_res(["points", f"O_sc{sc}"], {"n_asis": pts["n_asis"], "n_wt": pts["n_wt"]})
            all_feats("asis", f"O_sc{sc}", pts, fe)
            all_feats("wt", f"O_sc{sc}", pts, fe)
        for s in (0, 1):
            for n in (180, 360):
                if n == 360 and s == 1:
                    continue
                pts = real_points(s, n)
                save_res(["points", f"R_s{s}_n{n}"], {"n_asis": pts["n_asis"], "n_wt": pts["n_wt"], "cell_err": pts["cell_err"]})
                print("R", s, n, pts["cell_err"], flush=True)
                all_feats("asis", f"R_s{s}_n{n}", pts, fe)
                all_feats("wt", f"R_s{s}_n{n}", pts, fe)
    elif st == "ladder":
        kind, key = sys.argv[2], sys.argv[3]
        eps_pi = None if sys.argv[4] == "none" else float(sys.argv[4])
        eps_list = [float(x) for x in sys.argv[5].split(",")]
        L2 = all_feats(kind, key, None, fe)
        ladder(f"{kind}_{key}_pi{eps_pi}", PI, L2, eps_pi, eps_list)


# ------------------------------------------------------------------ добавка сверх плана: все реальные продолжения (ОРАКУЛ)
def wt_allcont(j, ref, fe, bs=64):
    """Вопросы = ВСЕ 3^(12−j) продолжения s опорного префикса ref (длины j): q, F_c, R_c, h1(12) берутся из строки ref·s
    (влияние самого префикса на L1 продолжения заморожено), префиксная часть — точная для каждого префикса p.
    → (3^j, 3^(12−j)·3) logp. Перебор продолжений: это оракульная диагностика, не метод."""
    conts = all_strings(K - j)[:, 1:]
    xs = torch.cat([torch.full((len(conts), 1), BOS), torch.as_tensor(ref)[None].repeat(len(conts), 1), conts], 1)
    q, Fc, Rc, base = [], [], [], []
    for a0 in range(0, len(xs), 16384):
        h1 = da.forward_hidden(M, xs[a0:a0 + 16384])[0]
        Kk, V = kv2(h1)
        Kk = rot_at(A2, Kk, torch.arange(K + 1))
        qq = q2(h1[:, -1])
        e = (SC * torch.einsum("bhd,bthd->bth", qq, Kk[:, j + 1:])).exp()
        q.append(qq); Fc.append(e.sum(1)); Rc.append(torch.einsum("bth,bthd->bhd", e, V[:, j + 1:])); base.append(h1[:, -1])
    W = {"q": torch.cat(q), "Fc": {j: torch.cat(Fc)}, "Rc": {j: torch.cat(Rc)}, "base": torch.cat(base)}
    return fe.wt(j, W, bs=max(1, bs * 81 // len(conts)))


if __name__ == "__main__" and sys.argv[1] == "allcont":
    fe = Feat()
    refname = sys.argv[2]
    p = CACHE / f"feat_wt_Rall_{refname}.pt"
    out = {}
    for j in tqdm(range(1, I + 1), file=open(PROG / f"allcont_{refname}.txt", "w"), desc="allcont"):
        if refname == "zeros":
            ref = np.zeros(j, int)
        else:
            ref = np.random.default_rng(int(refname[4:])).integers(0, 3, j)
        out[j] = wt_allcont(j, ref, fe)
    torch.save(out, p)
    # проверка: при префиксе = ref строка признаков должна совпасть с точным logp строк ref·s, кроме влияния π
    Tn = nf.table_norm(TAG)
    print("allcont", refname, "done", {j: tuple(v.shape) for j, v in out.items()}, flush=True)


if __name__ == "__main__" and sys.argv[1] == "dir02":
    # 5(б): облако Dirichlet(0.2) (+ рёбра) вместо Dirichlet(1), только клетка «взвешенно»; из весов
    fe = Feat()
    pts = cloud_points(0, alpha=0.2)
    save_res(["points", "Od02_sc0"], {"n_asis": pts["n_asis"], "n_wt": pts["n_wt"]})
    all_feats("wt", "Od02_sc0", pts, fe)
    print("dir02 done", flush=True)
