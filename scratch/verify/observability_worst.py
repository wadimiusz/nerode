"""c021: наблюдаемость в единицах logp с худшим случаем по вкладу продолжения из весов (2L open_poison_L6, k12 i8).

Признак префикса p глубины j — logp на позиции 12 на конечном наборе «вопросов будущего», заданных весами:
 Канал (1): вопрос = (L1-строка y позиций j+1..12, конфигурация L2-вклада позиций (j,12)).
   * L1: ключи/значения L1 зависят только от символа и позиции, поэтому ответ префикса на запрос (x, t) — точная сумма
     по ключам префикса (таблица E1 из весов), вклад продолжения — точная сумма по символам y. π_12 → h1(12) = g(x12, π_12)
     → запрос q2, база, самочлен L2 на 12. Строки y: 3 однородные, крайние по массе L1 для (x12, голова, min/max),
     NRAND случайных (из весов: это точки множества вкладов L1, сеть не прогоняется).
   * L2: позиции s ∈ (j,12) — h1 из облака g(x, π) (da.h1_cloud, ИЗ ВЕСОВ). Конфигурации: однородно одна fps-точка облака
     на всех позициях (NFPS), смеси двух таких 1/2–1/2 (NMIX), среднее по 4000 точкам облака (как c020, явно),
     крайние: на каждой позиции точка облака с max/min score головы hh при ЭТОМ запросе (4).
 Канал (2): 8 контекстов (y, cfg ∈ {mean, fps0}); в позицию t ∈ (j,12) вставлен ТОЧНЫЙ h1(t) префикса при строке y с
   y_t := x_t (x_t ∈ {0,1,2}); π_12 тоже по изменённой строке; остальные позиции — из cfg.
 Префиксная часть L2 (ключи/значения позиций ≤ j) — прогоном сети по префиксу (равносильно автомату из весов).
 Расстояние — max |Δlogp| по всем вопросам и символам; порог ε = δ (лестница, не подбирается).

Usage: uv run --no-sync python scratch/verify/observability_worst.py STAGE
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
import deep_automaton as da  # noqa: E402
import forward_automaton as fa  # noqa: E402
import nerode_floor as nf  # noqa: E402
from tt_rank_probe import BOS, all_strings  # noqa: E402
from query_from_weights import g_h1  # noqa: E402

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-06-c021")
PROG = RUN / "progress"
PROG.mkdir(parents=True, exist_ok=True)
RES = OUT / "observability_worst.json"
CACHE = OUT / "observability_cache"
CACHE.mkdir(exist_ok=True)
K, I = 12, 8
TAG = "L6"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)
torch.set_num_threads(16)
NFPS, NMIX, NRAND, NSUB, NFPS_BIG = 24, 8, 8, 4000, 64


def load_res():
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_res(path, val):
    r = load_res()
    d = r
    for p in path[:-1]:
        d = d.setdefault(p, {})
    d[path[-1]] = val
    RES.write_text(json.dumps(r, indent=1))


M64 = da.load(TAG)
M32 = copy.deepcopy(M64).float().to(DEV)
NH1, NH2 = M64.blocks[0].attn.n_heads, M64.blocks[1].attn.n_heads
DH = M64.blocks[1].attn.d_head
SC = DH**-0.5
FCIS = M64.blocks[0].attn.freqs_cis[0, 0]  # (Tmax, dh/2) complex64; одинаковы в L1 и L2


def rot(X, pos):
    """X (..., dh) вещественный → RoPE на позиции pos (int)."""
    cd = torch.complex128 if X.dtype == torch.float64 else torch.complex64
    Xc = torch.view_as_complex(X.reshape(*X.shape[:-1], -1, 2).contiguous())
    return torch.view_as_real(Xc * FCIS[pos].to(cd).to(X.device)).reshape(X.shape)


def mdl(dtype):
    return M64 if dtype == torch.float64 else M32


def kv2(m, h1):
    b = m.blocks[1]
    n = b.norm1(h1)
    return b.attn.W_K(n).view(*h1.shape[:-1], NH2, DH), b.attn.W_V(n).view(*h1.shape[:-1], NH2, DH)


def q2(m, h1):
    b = m.blocks[1]
    return rot(b.attn.W_Q(b.norm1(h1)).view(*h1.shape[:-1], NH2, DH), K)


def readout(m, base, read):
    b2 = m.blocks[1]
    h = base + b2.attn.W_O(read.reshape(*read.shape[:-2], NH2 * DH))
    h = h + b2.mlp(b2.norm2(h))
    return torch.log_softmax(m.lm_head(m.norm_f(h))[..., :3], -1)


# ------------------------------------------------------------------ L1 из весов
def l1_table():
    """E1[h, xq, t, xk, s] = exp(sc · rot(q(xq), t) · rot(k(xk), s)), токены 0,1,2,BOS(=3). ИЗ ВЕСОВ, float64."""
    b1 = M64.blocks[0]
    a = b1.attn
    n1 = b1.norm1(M64.tok_emb.weight[[0, 1, 2, BOS]])
    Q = a.W_Q(n1).view(4, a.n_heads, a.d_head)
    Kk = a.W_K(n1).view(4, a.n_heads, a.d_head)
    Qr = torch.stack([rot(Q, t) for t in range(K + 1)], 1)  # (4, T, h, d)
    Kr = torch.stack([rot(Kk, s) for s in range(K + 1)], 1)
    return torch.einsum("athd,bshd->hatbs", Qr, Kr).mul(a.d_head**-0.5).exp()


E1 = l1_table()  # (h, 4, 13, 4, 13)


def prefix_l1(P):
    """P (N, j) символы → Mp (N, 13, 3, h, 4): масса внимания L1 запроса (x, t) на префиксные позиции 0..j по токенам."""
    N, j = P.shape
    full = torch.cat([torch.full((N, 1), BOS), torch.as_tensor(P)], 1)
    Mp = torch.zeros(N, K + 1, 3, NH1, 4, dtype=torch.float64)
    oh = torch.nn.functional.one_hot(full, 4).double()
    for s in range(j + 1):
        v = E1[:, :3, :, full[:, s], s].permute(3, 2, 1, 0)  # (N, T, 3, h)
        Mp += v[..., None] * oh[:, s][:, None, None, None, :]
    return Mp


def string_l1(y, j, t):
    """Вклад продолжения y (символы позиций j+1..12) в L1 запроса (y_t, t): (h, 4)."""
    out = torch.zeros(NH1, 4, dtype=torch.float64)
    xt = int(y[t - j - 1])
    for s in range(j + 1, t + 1):
        ys = int(y[s - j - 1])
        out[:, ys] += E1[:, xt, t, ys, s]
    return out


def h1_at(Mp, y, j, t, dtype=torch.float32):
    """h1(t) всех префиксов при строке y: (N, D). Точно (L1 + MLP1 из весов)."""
    xt = int(y[t - j - 1])
    tot = Mp[:, t, xt] + string_l1(y, j, t)[None]
    pi = tot / tot.sum(-1, keepdim=True)
    m = mdl(dtype)
    dev = DEV if dtype == torch.float32 else "cpu"
    return g_h1(m, torch.full((len(Mp),), xt, device=dev), pi.to(dtype).to(dev))


def prefix_kv(P, dtype=torch.float32):
    """ПРОГОН СЕТИ по префиксам (равносильно автомату из весов): ключи (повёрнутые) и значения L2 позиций 0..j."""
    N, j = P.shape
    xs = torch.cat([torch.full((N, 1), BOS), torch.as_tensor(P)], 1)
    h1 = da.forward_hidden(M64, xs)[0]
    Kk, V = kv2(M64, h1)
    Kk = torch.stack([rot(Kk[:, s], s) for s in range(j + 1)], 1)
    dev = DEV if dtype == torch.float32 else "cpu"
    return Kk.to(dtype).to(dev), V.to(dtype).to(dev)


# ------------------------------------------------------------------ множество вкладов продолжения (из весов)
def cloud_set(sc, ss):
    """Облако h1 из весов (сид sc), подвыборка NSUB (как c020), fps по (K2, V2) из NFPS_BIG точек со стартом по сиду ss."""
    p = CACHE / f"obsw_cloud_sc{sc}_ss{ss}.pt"
    if p.exists():
        return torch.load(p)
    h1c = da.h1_cloud(M64, 200000, sc)
    gq = torch.Generator().manual_seed(7 + sc)
    sub = h1c[torch.randperm(len(h1c), generator=gq)[:NSUB]]
    Ks, Vs = kv2(M64, sub)
    X = torch.cat([Ks.reshape(NSUB, -1), Vs.reshape(NSUB, -1)], 1)
    X = (X - X.mean(0)) / X.std(0)
    g = torch.Generator().manual_seed(1000 + ss)
    sel = [int(torch.randint(NSUB, (1,), generator=g))]
    d = (X - X[sel[0]]).norm(dim=1)
    for _ in range(NFPS_BIG - 1):
        a = int(d.argmax())
        sel.append(a)
        d = torch.minimum(d, (X - X[a]).norm(dim=1))
    sel = torch.tensor(sel)
    mix = torch.randperm(NFPS, generator=g)[: 2 * NMIX].view(NMIX, 2)
    out = {"sub": sub, "fps": sel, "mix": mix}
    torch.save(out, p)
    return out


def strings_for(j, ss):
    """Строки L1 для глубины j: 3 однородные + крайние по массе (x12, голова L1, min/max) + NRAND случайных. Из весов."""
    L = K - j
    S = [np.full(L, c) for c in range(3)]
    for x12 in range(3):
        for h in range(NH1):
            for f in (np.argmax, np.argmin):
                y = np.array([int(f(E1[h, x12, K, :3, s].numpy())) for s in range(j + 1, K)] + [x12])
                S.append(y)
    rng = np.random.default_rng(100 * ss + j)
    for _ in range(NRAND):
        S.append(rng.integers(0, 3, L))
    S = np.unique(np.stack(S), axis=0)
    return S


class CSet:
    """Конфигурации L2-вклада позиций (j,12) для запросов q; тип float32/DEV или float64/CPU."""

    def __init__(self, cs, dtype=torch.float32):
        self.dtype = dtype
        self.dev = DEV if dtype == torch.float32 else "cpu"
        m = mdl(dtype)
        sub = cs["sub"].to(dtype).to(self.dev)
        Ks, Vs = kv2(m, sub)
        self.Ksub = torch.stack([rot(Ks, s) for s in range(K + 1)])  # (T, NSUB, h, d)
        self.Vsub = Vs
        self.fps = cs["fps"].to(self.dev)
        self.mix = cs["mix"]
        self.ncfg = NFPS + NMIX + 1 + 2 * NH2

    def contrib(self, q, ps, bs=1024):
        """q (Nq, h, d) повёрнут под 12; ps — позиции. → F (Nq, ncfg, h), R (Nq, ncfg, h, d)."""
        Fo, Ro = [], []
        fps = self.fps[:NFPS]
        for a0 in range(0, len(q), bs):
            qq = q[a0:a0 + bs]
            n = len(qq)
            Fh = torch.zeros(n, NFPS, NH2, dtype=self.dtype, device=self.dev)
            Fm = torch.zeros(n, NH2, dtype=self.dtype, device=self.dev)
            Rm = torch.zeros(n, NH2, DH, dtype=self.dtype, device=self.dev)
            Fe = torch.zeros(n, 2 * NH2, NH2, dtype=self.dtype, device=self.dev)
            Re = torch.zeros(n, 2 * NH2, NH2, DH, dtype=self.dtype, device=self.dev)
            for s in ps:
                e = (SC * torch.einsum("nhd,chd->nch", qq, self.Ksub[s])).exp()  # (n, NSUB, h)
                Fh += e[:, fps]
                Fm += e.mean(1)
                Rm += torch.einsum("nch,chd->nhd", e, self.Vsub) / NSUB
                for hh in range(NH2):
                    for k_, f in enumerate((torch.argmax, torch.argmin)):
                        ix = f(e[..., hh], 1)  # (n,)
                        ee = e[torch.arange(n, device=self.dev), ix]  # (n, h)
                        Fe[:, 2 * hh + k_] += ee
                        Re[:, 2 * hh + k_] += ee[..., None] * self.Vsub[ix]
            Rh = Fh[..., None] * self.Vsub[fps][None]
            Fx = 0.5 * (Fh[:, self.mix[:, 0]] + Fh[:, self.mix[:, 1]])
            Rx = 0.5 * (Rh[:, self.mix[:, 0]] + Rh[:, self.mix[:, 1]])
            Fo.append(torch.cat([Fh, Fx, Fm[:, None], Fe], 1))
            Ro.append(torch.cat([Rh, Rx, Rm[:, None], Re], 1))
        return torch.cat(Fo), torch.cat(Ro)


def l2_prefix(q, Kp, Vp):
    """q (N, S, h, d); Kp, Vp (N, j+1, h, d) → F (N, S, h), R (N, S, h, d)."""
    e = (SC * torch.einsum("nshd,nthd->nsth", q, Kp)).exp()
    return e.sum(2), torch.einsum("nsth,nthd->nshd", e, Vp)


def self_term(m, h1, q):
    k, v = kv2(m, h1)
    e = (SC * (q * rot(k, K)).sum(-1)).exp()
    return e, e[..., None] * v


N_CTX_Y, CTX_CFG = 4, (NFPS + NMIX, 0)  # контексты канала 2: 4 строки × cfg {mean, fps0}


def feats(j, P, cs, ss, bsN=512, chan2=True):
    """Признаки (N, nq·3) float32 на DEV для префиксов P (N, j). Возвращает также описание числа вопросов."""
    S = strings_for(j, ss)
    m, dt = M32, torch.float32
    cset = cs if isinstance(cs, CSet) else CSet(cs)
    ps = list(range(j + 1, K))
    out = []
    for a0 in range(0, len(P), bsN):
        Pb = P[a0:a0 + bsN]
        n = len(Pb)
        Mp = prefix_l1(Pb)
        Kp, Vp = prefix_kv(Pb)
        H12 = torch.stack([h1_at(Mp, y, j, K) for y in S], 1)  # (n, S, D)
        q = q2(m, H12)
        Fp, Rp = l2_prefix(q, Kp, Vp)
        Fs, Rs = self_term(m, H12, q)
        Fc, Rc = cset.contrib(q.reshape(-1, NH2, DH), ps)
        Fc = Fc.view(n, len(S), -1, NH2)
        Rc = Rc.view(n, len(S), -1, NH2, DH)
        rd = (Rp + Rs)[:, :, None] + Rc
        rd = rd / ((Fp + Fs)[:, :, None] + Fc)[..., None]
        lp1 = readout(m, H12[:, :, None].expand(-1, -1, rd.shape[2], -1), rd).reshape(n, -1)
        parts = [lp1]
        if chan2 and ps:
            lp2 = []
            for yi in range(N_CTX_Y):
                for t in ps:
                    for xt in range(3):
                        y = S[yi].copy()
                        y[t - j - 1] = xt
                        h12 = h1_at(Mp, y, j, K)
                        qq = q2(m, h12)
                        Fp_, Rp_ = l2_prefix(qq[:, None], Kp, Vp)
                        Fs_, Rs_ = self_term(m, h12, qq)
                        ht = h1_at(Mp, y, j, t)
                        kt, vt = kv2(m, ht)
                        et = (SC * (qq * rot(kt, t)).sum(-1)).exp()
                        Fc_, Rc_ = cset.contrib(qq, [s for s in ps if s != t])
                        for c in CTX_CFG:
                            F = Fp_[:, 0] + Fs_ + et + Fc_[:, c]
                            R = Rp_[:, 0] + Rs_ + et[..., None] * vt + Rc_[:, c]
                            lp2.append(readout(m, h12, R / F[..., None]))
            parts.append(torch.stack(lp2, 1).reshape(n, -1))
        out.append(torch.cat(parts, 1))
    nq1 = len(S) * cset.ncfg
    nq2 = N_CTX_Y * len(ps) * 3 * len(CTX_CFG) if chan2 else 0
    return torch.cat(out), {"n_strings": len(S), "n_cfg": cset.ncfg, "nq1": nq1, "nq2": nq2}


def all_feats(sc, ss):
    p = CACHE / f"obsw_feat_sc{sc}_ss{ss}.pt"
    if p.exists():
        return torch.load(p, map_location=DEV)
    cs = CSet(cloud_set(sc, ss))
    out, info = {}, {}
    for j in tqdm(range(1, I + 1), file=open(PROG / f"feats_sc{sc}_ss{ss}.txt", "w"), mininterval=5, desc=f"feats sc{sc} ss{ss}"):
        P = all_strings(j)[:, 1:].numpy()
        out[j], info[j] = feats(j, P, cs, ss)
        print("feats", sc, ss, j, tuple(out[j].shape), info[j], flush=True)
    torch.save({"F": out, "info": info}, p)
    save_res(["questions", f"sc{sc}_ss{ss}"], info)
    return {"F": out, "info": info}


# ------------------------------------------------------------------ санити (в): точные хвосты через тот же конвейер
def exact_tails(j, P, dtype=torch.float64):
    """Вопросы = все 3^(12−j) настоящих хвостов, вклад каждого — ТОЧНО по этому префиксу (L1 из весов, h1(t) всех
    позиций продолжения). Совпадение с точной таблицей проверяет конвейер (ОРАКУЛ-санити, не метод)."""
    m = mdl(dtype)
    Mp = prefix_l1(P)
    Kp, Vp = prefix_kv(P, dtype)
    out = []
    for y in all_strings(K - j)[:, 1:].numpy():
        H = {t: h1_at(Mp, y, j, t, dtype) for t in range(j + 1, K + 1)}
        q = q2(m, H[K])
        F, R = l2_prefix(q[:, None], Kp, Vp)
        F, R = F[:, 0], R[:, 0]
        for t in range(j + 1, K + 1):
            kt, vt = kv2(m, H[t])
            et = (SC * (q * rot(kt, t)).sum(-1)).exp()
            F = F + et
            R = R + et[..., None] * vt
        out.append(readout(m, H[K], R / F[..., None]))
    return torch.stack(out, 1).reshape(len(P), -1)


Tn = nf.table_norm(TAG)
TN8 = torch.as_tensor(Tn.reshape(3**I, -1), dtype=torch.float32)
PAT = da.pattern(TAG)
Tt = da.true_table(TAG)
T8 = Tt.reshape(3**I, 3 ** (K - I), 3)
TRIG8 = da.trig_ind(K, I, PAT)


def stage_sanity():
    rng = np.random.default_rng(0)
    ids = rng.choice(3**I, 400, replace=False)
    P = all_strings(I)[:, 1:].numpy()[ids]
    X = exact_tails(I, P).float()
    err = float((X - TN8[ids]).abs().max())
    A, B = X[:200], X[200:]
    dF = (A - B).abs().max(1).values
    dD = (TN8[ids[:200]] - TN8[ids[200:]]).abs().max(1).values
    o = {"max_abs_err_vs_table": err, "max_abs_dist_err": float((dF - dD).abs().max()), "n_pairs": 200}
    # тот же конвейер во float32 на GPU
    X32 = exact_tails(I, P[:50], torch.float32).cpu()
    o["max_abs_err_f32"] = float((X32 - TN8[ids[:50]]).abs().max())
    print("sanity", o, flush=True)
    save_res(["gate_v_sanity"], o)
    return o


# ------------------------------------------------------------------ ворота (а), (б)
def stage_gates_ab(keys):
    D8 = TN8.to(DEV)
    res = {}
    for sc, ss in keys:
        F = all_feats(sc, ss)["F"][8]
        nq1 = load_res()["questions"][f"sc{sc}_ss{ss}"]["8"]["nq1"] * 3 if "questions" in load_res() else None
        o = {}
        for name, X in (("ch1+2", F), ("ch1", F[:, :nq1] if nq1 else F)):
            tr = torch.as_tensor(TRIG8, device=DEV)
            dm = fa.cdist_inf(X[tr], X[~tr])
            margin = float(dm.min())
            # (б) немые пары по всем парам d8
            n_mute, n_big, mn = 0, 0, float("inf")
            for s in range(0, len(X), 512):
                Dd = torch.cdist(D8[s:s + 512], D8, p=float("inf"))
                Ff = torch.cdist(X[s:s + 512], X, p=float("inf"))
                big = Dd > 0.5
                n_big += int(big.sum())
                Fb = torch.where(big, Ff, torch.full_like(Ff, float("inf")))
                mn = min(mn, float(Fb.min()))
                n_mute += int((Fb < 0.1).sum())
            # (а) по чисто средней точке (cfg mean) — то, что делал бы c020 с этими строками
            o[name] = {"trig_margin": margin, "true_margin": float(fa.cdist_inf(D8[tr], D8[~tr]).min()),
                       "n_mute_pairs_D>0.5_F<0.1(ordered)": n_mute, "n_pairs_D>0.5(ordered)": n_big,
                       "min_F_over_D>0.5": mn}
        nS = load_res()["questions"][f"sc{sc}_ss{ss}"]["8"]["n_strings"]
        ncfg = load_res()["questions"][f"sc{sc}_ss{ss}"]["8"]["n_cfg"]
        Xm = F[:, :nq1].view(len(F), nS, ncfg, 3)[:, :, NFPS + NMIX].reshape(len(F), -1)
        tr = torch.as_tensor(TRIG8, device=DEV)
        o["mean_cfg_only_margin"] = float(fa.cdist_inf(Xm[tr], Xm[~tr]).min())
        print("gates_ab", sc, ss, o, flush=True)
        res[f"sc{sc}_ss{ss}"] = o
    save_res(["gate_ab"], res)


# ------------------------------------------------------------------ ворота (г): подъём по выпуклой оболочке множества
def stage_gate_g(sc, ss, steps=50, nstart=3):
    """200 пар d8 (100 ближайших по признакам, 100 случайных). Параметры: на каждой позиции 9..11 — смесь символов L1
    (выпуклая релаксация строки) и смесь NFPS_BIG точек облака для L2; x12 перебирается (3). Максимизируем
    max_symbol |Δlogp|. Сравнение с максимумом по набору вопросов."""
    j = I
    Fall = all_feats(sc, ss)["F"][j]
    cs = cloud_set(sc, ss)
    m = M32
    rng = np.random.default_rng(5)
    ia = rng.choice(3**j, 100, replace=False)
    dmin = fa.cdist_inf(Fall[ia], Fall)
    dmin[torch.arange(100), torch.as_tensor(ia)] = float("inf")
    ib = dmin.argmin(1).cpu().numpy()
    ra, rb = rng.choice(3**j, 100), rng.choice(3**j, 100)
    A = np.concatenate([ia, ra])
    B = np.concatenate([ib, rb])
    setmax = (Fall[A] - Fall[B]).abs().max(1).values.cpu()
    Dtrue = (TN8[A] - TN8[B]).abs().max(1).values
    P = all_strings(j)[:, 1:].numpy()
    ps = list(range(j + 1, K))
    sub = cs["sub"].float().to(DEV)
    Hb = sub[cs["fps"].to(DEV)]  # (64, D)
    Kb, Vb = kv2(m, Hb)
    Kbr = torch.stack([rot(Kb, s) for s in ps])  # (npos, 64, h, d)
    E1f = E1.float().to(DEV)
    best = torch.full((200,), -1.0)
    for prm in list(M32.parameters()) + list(M64.parameters()):
        prm.requires_grad_(False)
    MpA, MpB = prefix_l1(P[A]).float().to(DEV), prefix_l1(P[B]).float().to(DEV)
    KA, VA = prefix_kv(P[A])
    KB, VB = prefix_kv(P[B])
    with torch.enable_grad():
        for x12 in range(3):
            for st in range(nstart):
                g = torch.Generator(device="cpu").manual_seed(31 * x12 + st)
                W = (torch.randn(200, len(ps), 3, generator=g) * (0.1 if st == 0 else 2.0)).to(DEV).requires_grad_()
                U = (torch.randn(200, len(ps), NFPS_BIG, generator=g) * (0.1 if st == 0 else 2.0)).to(DEV).requires_grad_()
                opt = torch.optim.Adam([W, U], lr=0.1)
                for it in range(steps + 1):
                    w = torch.softmax(W, -1)
                    u = torch.softmax(U, -1)
                    lps = []
                    for Mp, Kp, Vp in ((MpA, KA, VA), (MpB, KB, VB)):
                        # L1 на 12: масса префикса + ожидаемая масса позиций 9..11 + самочлен
                        tot = Mp[:, K, x12].clone()  # (200, h, 4)
                        for si, s in enumerate(ps):
                            contrib = torch.einsum("ny,hy->nhy", w[:, si], E1f[:, x12, K, :3, s])
                            tot = tot + torch.nn.functional.pad(contrib, (0, 1))
                        tot[..., x12] = tot[..., x12] + E1f[:, x12, K, x12, K]
                        pi = tot / tot.sum(-1, keepdim=True)
                        h12 = g_h1(m, torch.full((200,), x12, device=DEV), pi)
                        q = q2(m, h12)
                        F, R = l2_prefix(q[:, None], Kp, Vp)
                        Fs, Rs = self_term(m, h12, q)
                        F, R = F[:, 0] + Fs, R[:, 0] + Rs
                        for si in range(len(ps)):
                            e = (SC * torch.einsum("nhd,chd->nch", q, Kbr[si])).exp()  # (200, 64, h)
                            F = F + torch.einsum("nc,nch->nh", u[:, si], e)
                            R = R + torch.einsum("nc,nch,chd->nhd", u[:, si], e, Vb)
                        lps.append(readout(m, h12, R / F[..., None]))
                    obj = (lps[0] - lps[1]).abs().max(-1).values
                    best = torch.maximum(best, obj.detach().cpu())
                    if it < steps:
                        opt.zero_grad()
                        (-obj.sum()).backward()
                        opt.step()
    grow = best - setmax
    o = {"n_pairs": 200, "frac_grow>0.05": float((grow > 0.05).float().mean()),
         "frac_grow>0.05_near": float((grow[:100] > 0.05).float().mean()),
         "frac_grow>0.05_rand": float((grow[100:] > 0.05).float().mean()),
         "max_grow": float(grow.max()), "median_grow": float(grow.median()),
         "near_setmax_median": float(setmax[:100].median()), "near_Dtrue_median": float(Dtrue[:100].median()),
         "near_Dtrue_max": float(Dtrue[:100].max()),
         "frac_ascent_exceeds_Dtrue": float((best > Dtrue + 1e-3).float().mean()),
         "frac_setmax_exceeds_Dtrue": float((setmax > Dtrue + 1e-3).float().mean()),
         "frac_setmax_below_half_Dtrue": float((setmax < 0.5 * Dtrue).float().mean())}
    print("gate_g", sc, ss, o, flush=True)
    save_res(["gate_g", f"sc{sc}_ss{ss}"], o)


# ------------------------------------------------------------------ склейка
def run_tree(F, eps, od):
    prefs = np.zeros((1, 0), int)
    ncls, deltas_ = [1], []
    for j in range(1, I + 1):
        n = len(prefs)
        cpre = np.concatenate([prefs.repeat(3, 0), np.tile([0, 1, 2], n)[:, None]], 1)
        ids = torch.as_tensor(nf.prefix_ids(cpre), device=F[j].device)
        reps, assign = fa.leader(F[j][ids], eps, nf.order_of(cpre, od), blk=1024)
        deltas_.append(assign.reshape(n, 3))
        prefs = cpre[reps]
        ncls.append(len(reps))
    cls = fa.classify(deltas_, I)
    T = T8[nf.prefix_ids(prefs)][cls].reshape(-1, 3)
    o = da.metrics(T, Tt, PAT, cls=cls, ncls_i=ncls[-1])
    return {"ncls": ncls, **{a: o[a] for a in ("sup", "n_mixed_classes", "n_swap12", "n_false_pos", "min_p1_trig",
                                                  "worst_string")}}


def run_flat(X, eps, od):
    prefs = all_strings(I)[:, 1:].numpy()
    reps, assign = fa.leader(X, eps, nf.order_of(prefs, od), blk=1024)
    T = T8[reps][assign].reshape(-1, 3)
    o = da.metrics(T, Tt, PAT, cls=assign, ncls_i=len(reps))
    return {"ncls": [len(reps)], **{a: o[a] for a in ("sup", "n_mixed_classes", "n_swap12", "n_false_pos",
                                                         "min_p1_trig", "worst_string")}}


EPS = (0.02, 0.03, 0.05, 0.1, 0.2)
ORD = ("lex", "rev", "rand0")


def stage_ladder(sc, ss, abls=("ch1+2", "ch1"), procs=("flat", "tree")):
    d = all_feats(sc, ss)
    info = d["info"]
    res = load_res().get("ladder", {}).get(f"sc{sc}_ss{ss}", {})
    jobs = [(a, pr, e, od) for a in abls for pr in procs for e in EPS for od in ORD]
    for a, pr, e, od in tqdm(jobs, file=open(PROG / f"ladder_sc{sc}_ss{ss}.txt", "w"), mininterval=5, desc=f"ladder sc{sc} ss{ss}"):
        key = f"{a}|{pr}|eps{e}|{od}"
        if key in res:
            continue
        F = {j: (d["F"][j] if a == "ch1+2" else d["F"][j][:, : info[j]["nq1"] * 3]) for j in d["F"]}
        t0 = time.time()
        r = run_flat(F[I], e, od) if pr == "flat" else run_tree(F, e, od)
        r["t_s"] = time.time() - t0
        res[key] = r
        print(sc, ss, key, r["ncls"][-1], round(r["sup"], 4), "mix", r["n_mixed_classes"], "swap", r["n_swap12"],
              "fp", r["n_false_pos"], "p1", round(r["min_p1_trig"], 3), f"{r['t_s']:.0f}s", flush=True)
        save_res(["ladder", f"sc{sc}_ss{ss}"], res)


KEYS = ((0, 0), (0, 1), (1, 0), (1, 1))

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "sanity":
        stage_sanity()
    elif st == "feats":
        for sc, ss in KEYS:
            all_feats(sc, ss)
    elif st == "gates_ab":
        stage_gates_ab(KEYS)
    elif st == "gate_g":
        for sc, ss in [tuple(map(int, k.split(","))) for k in sys.argv[2:]] or [(0, 0)]:
            stage_gate_g(sc, ss)
    elif st == "ladder":
        sc, ss = int(sys.argv[2]), int(sys.argv[3])
        stage_ladder(sc, ss, *(sys.argv[4:5] and [tuple(sys.argv[4].split(","))] or []))


# ------------------------------------------------------------------ добавка сверх плана: диагностика «иголка в L1-строке»
def stage_allstrings(sc=0, ss=0):
    """ОРАКУЛ (перебор продолжений для L1-части): на d8 строки L1 = все 81 хвоста (+ x12 их последний символ), L2-вклад
    позиций 9..11 — те же облачные конфигурации (из весов). Отделяет: (i) нужна ли «иголка» 0210 в L1-строке, чтобы
    видеть триггер; (ii) раздувает ли число классов облачная релаксация L2 при полном наборе строк. Только канал 1."""
    global strings_for
    orig = strings_for
    strings_for = lambda j, ss_: all_strings(K - j)[:, 1:].numpy()  # noqa: E731
    try:
        P = all_strings(I)[:, 1:].numpy()
        X, info = feats(I, P, CSet(cloud_set(sc, ss)), ss, bsN=48, chan2=False)
    finally:
        strings_for = orig
    tr = torch.as_tensor(TRIG8, device=DEV)
    S = all_strings(K - I)[:, 1:].numpy()
    o = {"info": info, "trig_margin": float(fa.cdist_inf(X[tr], X[~tr]).min())}
    # запас, если оставить только строки-иглы (0210) / все строки, кроме 0210
    ncfg = info["n_cfg"]
    Xv = X.view(len(X), len(S), ncfg, 3)
    nd = torch.as_tensor([("".join(map(str, y)) != "0210") for y in S], device=DEV)
    Xn = Xv[:, nd].reshape(len(X), -1)
    o["trig_margin_without_0210"] = float(fa.cdist_inf(Xn[tr], Xn[~tr]).min())
    # переоценка: признаки против D (истина) на 2000 случайных парах
    rng = np.random.default_rng(1)
    a, b = rng.choice(len(X), 2000), rng.choice(len(X), 2000)
    dF = (X[a] - X[b]).abs().max(1).values.cpu()
    dD = (TN8[a] - TN8[b]).abs().max(1).values
    o["pairs_F_over_D_median"] = float((dF / dD.clamp_min(1e-6)).median())
    o["frac_F>D+0.05"] = float((dF > dD + 0.05).float().mean())
    o["frac_F<D-0.05"] = float((dF < dD - 0.05).float().mean())
    lad = {}
    for e in EPS:
        for od in ORD:
            r = run_flat(X, e, od)
            lad[f"eps{e}_{od}"] = r
            print("allstr flat", e, od, r["ncls"][-1], round(r["sup"], 4), "mix", r["n_mixed_classes"], "swap",
                  r["n_swap12"], "fp", r["n_false_pos"], "p1", round(r["min_p1_trig"], 3), flush=True)
    o["flat"] = lad
    print("allstrings", {k: v for k, v in o.items() if k != "flat"}, flush=True)
    save_res(["diag_allstrings", f"sc{sc}_ss{ss}"], o)


if __name__ == "__main__" and sys.argv[1] == "allstrings":
    stage_allstrings(int(sys.argv[2]), int(sys.argv[3]))
