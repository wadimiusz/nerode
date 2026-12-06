"""c014: доказуемая оценка сверху B(p, p′) ≥ D(p, p′) = max_{c, x} |logp(x|pc) − logp(x|p′c)| из весов и состояний
префиксов (ε = 0), без перебора продолжений. Формула и вывод — runs/2026-12-05-c014/prereg.md и отчёт.

Состояние префикса (из весов, автомат c010/c012 при ε = 0): L1 — Zp[a, x, t, y] для будущих позиций t = i+1..k;
L2 — (ℓ = log F, μ, r = R/F, Cov) в центрах облака. Константы — нормы весов, IBP-коробки достижимых h1/r/fin
(из весов: π по произведению симплексов), Франк–Вульф с двойственным зазором для нижней границы нормы.
D — оракул по точной таблице окна (только проверка).

Usage: uv run --no-sync python scratch/verify/cert_bound_probe.py {pilot|pairs TAG|merge TAG|all}
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
import forward_automaton as fa  # noqa: E402
import cum1_automaton as c1  # noqa: E402
import b836c4_detect as bd  # noqa: E402
from query_from_weights import TOK, g_h1  # noqa: E402
from l2_kernel_probe import load_cpu  # noqa: E402
from l2_trigger_probe import h1_of, rot_at  # noqa: E402
from query_state_probe import l2_last_quant, load_table  # noqa: E402
from tt_rank_probe import BOS, all_strings  # noqa: E402

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-05-c014")
PROG = RUN / "progress"
PROG.mkdir(parents=True, exist_ok=True)
RES = OUT / "cert_bound_probe.json"
CACHE = OUT / "cert_bound_probe_cache"
CACHE.mkdir(exist_ok=True)
K, I = 12, 8
DELTAS = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
torch.set_grad_enabled(False)
torch.set_num_threads(16)
bd.DEV = c1.DEV = fa.DEV = "cpu"
dd = torch.float64


def load_res():
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_res(path, val):
    r = load_res()
    d = r
    for p in path[:-1]:
        d = d.setdefault(p, {})
    d[path[-1]] = val
    RES.write_text(json.dumps(r, indent=1))


def get_model(tag):
    m = load_cpu(str(bd.PATHS[tag]))
    return m.double()


# ------------------------------------------------------------------ интервальная арифметика (IBP)
def imat(W, lo, hi):
    c, r = (lo + hi) / 2, (hi - lo) / 2
    cc, rr = c @ W.T, r @ W.T.abs()
    return cc - rr, cc + rr


def box_minnorm(lo, hi):
    d = torch.where(lo > 0, lo, torch.where(hi < 0, -hi, torch.zeros_like(lo)))
    return float(d.norm())


def box_maxnorm(lo, hi):
    return float(torch.maximum(lo.abs(), hi.abs()).norm())


def inorm(lo, hi, g, rmin):
    """RMSNorm (y = g x √D / ‖x‖, eps только уменьшает |y|) на коробке с ‖x‖ ≥ rmin."""
    D = lo.shape[-1]
    rmax = torch.maximum(lo.abs(), hi.abs()).norm(dim=-1, keepdim=True) * (1 + 1e-9)
    ylo = torch.where(lo >= 0, lo / rmax, lo / rmin)
    yhi = torch.where(hi <= 0, hi / rmax, hi / rmin)
    ylo, yhi = ylo.clamp(-1, 1), yhi.clamp(-1, 1)
    ylo = torch.where(lo >= 0, torch.zeros_like(ylo), ylo)  # eps: |y| меньше ⇒ нижний край ≥ 0 допустим
    yhi = torch.where(hi <= 0, torch.zeros_like(yhi), yhi)
    a, b = ylo * g * D**0.5, yhi * g * D**0.5
    return torch.minimum(a, b), torch.maximum(a, b)


ZS = -1.2784645  # argmin silu
ZD = 2.3993572  # argmax silu'


def silu(z):
    return z * torch.sigmoid(z)


def dsilu(z):
    s = torch.sigmoid(z)
    return s * (1 + z * (1 - s))


def isilu(lo, hi):
    a, b = silu(lo), silu(hi)
    mn = torch.where((lo < ZS) & (hi > ZS), torch.full_like(lo, float(silu(torch.tensor(ZS)))), torch.minimum(a, b))
    return mn - 1e-12, torch.maximum(a, b) + 1e-12


def absmax_dsilu(lo, hi):
    m = torch.maximum(dsilu(lo).abs(), dsilu(hi).abs())
    m = torch.where((lo < ZD) & (hi > ZD), torch.full_like(m, 1.0998), m)
    m = torch.where((lo < -ZD) & (hi > -ZD), torch.maximum(m, torch.full_like(m, 0.0999)), m)
    return m + 1e-9


def iprod(alo, ahi, blo, bhi):
    c = torch.stack([alo * blo, alo * bhi, ahi * blo, ahi * bhi])
    return c.min(0).values, c.max(0).values


def mlp_box_lip(mlp, g, lo, hi, rmin):
    """Блок x ↦ x + MLP(norm(x)) на коробке x: (коробка выхода, Lip). Lip = 1 + ‖J_mlp∘norm‖ сверху."""
    D = lo.shape[-1]
    ulo, uhi = inorm(lo, hi, g, rmin)
    glo, ghi = imat(mlp.w_gate.weight, ulo, uhi)
    plo, phi = imat(mlp.w_up.weight, ulo, uhi)
    slo, shi = isilu(glo, ghi)
    zlo, zhi = iprod(slo, shi, plo, phi)
    olo, ohi = imat(mlp.w_down.weight, zlo, zhi)
    amax = absmax_dsilu(glo, ghi) * torch.maximum(plo.abs(), phi.abs())
    bmax = torch.maximum(slo.abs(), shi.abs())
    Wd, Wg, Wu = mlp.w_down.weight, mlp.w_gate.weight * g, mlp.w_up.weight * g
    L = (torch.linalg.matrix_norm(Wd * amax, 2) * torch.linalg.matrix_norm(Wg, 2)
         + torch.linalg.matrix_norm(Wd * bmax, 2) * torch.linalg.matrix_norm(Wu, 2)) * D**0.5 / rmin
    return (lo + olo, hi + ohi), 1 + float(L)


def mlp_global_lip(mlp, g, rmin):
    """Глобально: вход MLP — любой u с ‖u‖ ≤ ‖g‖∞√D (только нормы весов)."""
    D = g.shape[0]
    rad = float(g.abs().max()) * D**0.5
    Gj = mlp.w_gate.weight.norm(dim=1) * rad
    Uj = mlp.w_up.weight.norm(dim=1) * rad
    lo, hi = -torch.ones(D, dtype=dd) * 0, torch.ones(D, dtype=dd)  # не используется
    amax = absmax_dsilu(-Gj, Gj) * Uj
    slo, shi = isilu(-Gj, Gj)
    bmax = torch.maximum(slo.abs(), shi.abs())
    Wd, Wg, Wu = mlp.w_down.weight, mlp.w_gate.weight * g, mlp.w_up.weight * g
    L = (torch.linalg.matrix_norm(Wd * amax, 2) * torch.linalg.matrix_norm(Wg, 2)
         + torch.linalg.matrix_norm(Wd * bmax, 2) * torch.linalg.matrix_norm(Wu, 2)) * D**0.5 / rmin
    return 1 + float(L)


def fw_minnorm(base, A, iters=3000):
    """min ‖base + Σ_a A_a π_a‖, π_a ∈ Δ4 (A_a: (D, 4)). Франк–Вульф, нижняя граница по зазору."""
    nh = len(A)
    pis = [torch.full((4,), 0.25, dtype=dd) for _ in range(nh)]
    lb = 0.0
    for it in range(iters):
        h = base + sum(A[a] @ pis[a] for a in range(nh))
        f = float(h @ h)
        grads = [2 * A[a].T @ h for a in range(nh)]
        verts = [int(gr.argmin()) for gr in grads]
        gap = sum(float(grads[a] @ pis[a] - grads[a][verts[a]]) for a in range(nh))
        lb = max(lb, f - gap)
        dvec = sum(A[a][:, verts[a]] - A[a] @ pis[a] for a in range(nh))
        den = float(dvec @ dvec)
        if den <= 0 or gap < 1e-12:
            break
        gam = min(1.0, max(0.0, -float(h @ dvec) / den))
        for a in range(nh):
            e = torch.zeros(4, dtype=dd)
            e[verts[a]] = 1
            pis[a] = (1 - gam) * pis[a] + gam * e
    return math.sqrt(max(lb, 0.0)), math.sqrt(f)


# ------------------------------------------------------------------ разбиение π на ячейки (IBP на малых ячейках)
def simplex_cells(n):
    """Коробки (lo, hi) по π ∈ Δ4 (координаты 0..2 на сетке 1/n, π3 = 1 − Σ), пересекающие симплекс."""
    out = []
    for i0 in range(n):
        for i1 in range(n - i0):
            for i2 in range(n - i0 - i1):
                lo = np.array([i0, i1, i2]) / n
                hi = lo + 1 / n
                l3, h3 = max(0.0, 1 - hi.sum()), 1 - lo.sum()
                out.append((np.r_[lo, l3], np.r_[np.minimum(hi, 1), h3]))
    lo = torch.tensor(np.array([o[0] for o in out]), dtype=dd)
    hi = torch.tensor(np.array([o[1] for o in out]), dtype=dd)
    return lo, hi


def batch_mlp(mlp, g, lo, hi, rmin, chunk=1024):
    """Пакетно по ячейкам: коробка выхода блока x + MLP(norm x) и Lip(MLP∘norm) на каждой ячейке."""
    D = lo.shape[-1]
    ulo, uhi = inorm(lo, hi, g, rmin)
    glo, ghi = imat(mlp.w_gate.weight, ulo, uhi)
    plo, phi = imat(mlp.w_up.weight, ulo, uhi)
    slo, shi = isilu(glo, ghi)
    zlo, zhi = iprod(slo, shi, plo, phi)
    olo, ohi = imat(mlp.w_down.weight, zlo, zhi)
    amax = absmax_dsilu(glo, ghi) * torch.maximum(plo.abs(), phi.abs())
    bmax = torch.maximum(slo.abs(), shi.abs())
    Wd = mlp.w_down.weight
    ng = float(torch.linalg.matrix_norm(mlp.w_gate.weight * g, 2))
    nu = float(torch.linalg.matrix_norm(mlp.w_up.weight * g, 2))
    L = torch.zeros(len(lo), dtype=dd)
    for s0 in range(0, len(lo), chunk):
        na = torch.linalg.matrix_norm(Wd[None] * amax[s0:s0 + chunk, None, :], 2)
        nb = torch.linalg.matrix_norm(Wd[None] * bmax[s0:s0 + chunk, None, :], 2)
        L[s0:s0 + chunk] = (na * ng + nb * nu) * D**0.5 / rmin[s0:s0 + chunk, 0]
    return lo + olo, hi + ohi, L


def h1_cells(model, x, n):
    """Ячейки π (произведение по головам L1) для токена x: коробки h_pre, h1, Lip(h_pre ↦ h1) по ячейкам."""
    b1 = model.blocks[0]
    a1 = b1.attn
    nh1, dh1 = a1.n_heads, a1.d_head
    E = model.tok_emb.weight
    v1 = a1.W_V(b1.norm1(E))[TOK].view(4, nh1, dh1)
    WO1 = a1.W_O.weight
    A1 = [WO1[:, a * dh1:(a + 1) * dh1] @ v1[:, a].T for a in range(nh1)]
    slo, shi = simplex_cells(n)
    ns = len(slo)
    idx = torch.cartesian_prod(*[torch.arange(ns)] * nh1) if nh1 > 1 else torch.arange(ns)[:, None]
    lo = E[x].expand(len(idx), -1).clone()
    hi = lo.clone()
    for a in range(nh1):
        l, h = imat(A1[a], slo[idx[:, a]], shi[idx[:, a]])
        lo, hi = lo + l, hi + h
    rfw, _ = fw_minnorm(E[x], A1)
    d = torch.where(lo > 0, lo, torch.where(hi < 0, -hi, torch.zeros_like(lo))).norm(dim=-1, keepdim=True)
    rmin = torch.maximum(d, torch.full_like(d, rfw))
    l1, u1, L = batch_mlp(b1.mlp, b1.norm2.weight, lo, hi, rmin)
    return {"pre": (lo, hi), "h1": (l1, u1), "LipMLP": L, "rmin_pre": rmin[:, 0], "rfw": rfw, "A1": A1}


# ------------------------------------------------------------------ константы из весов
def sample_pi(n, nh1, seed):
    """π по головам L1: Dirichlet(1), (0.3), (0.1) (к краям/вершинам) + все пары вершин."""
    out = []
    for conc in (1.0, 0.3, 0.1):
        torch.manual_seed(seed * 10 + int(conc * 10))
        x = torch.distributions.Gamma(torch.full((n, nh1, 4), conc, dtype=dd), 1.0).sample()
        out.append(x / x.sum(-1, keepdim=True))
    eye = torch.eye(4, dtype=dd)
    ix = torch.cartesian_prod(*[torch.arange(4)] * nh1)
    out.append(torch.stack([eye[ix[:, a]] for a in range(nh1)], 1))
    return torch.cat(out)


def constants(model, C, Dcell, k=K, nsamp=4000, seed=0):
    """Константы цепочки. Варианты: g — нормы весов (доказано) + эмпирические rmin(h1), rmin(r), rmin(fin);
    e — эмпирические супремумы якобианов/норм по облаку из весов (π: Dirichlet 1/0.3/0.1 + вершины)."""
    from torch.func import jacrev, vmap
    m = model
    D = 64
    b1, b2 = m.blocks[0], m.blocks[1]
    a1, a2 = b1.attn, b2.attn
    nh1, dh1, nh2, dh2 = a1.n_heads, a1.d_head, a2.n_heads, a2.d_head
    E = m.tok_emb.weight
    v1 = a1.W_V(b1.norm1(E))[TOK].view(4, nh1, dh1)
    WO1 = a1.W_O.weight
    A1 = [WO1[:, a * dh1:(a + 1) * dh1] @ v1[:, a].T for a in range(nh1)]
    o = {"s": dh2**-0.5, "v1": v1}
    o["diamV1"] = torch.tensor([float(torch.cdist(v1[:, a], v1[:, a]).max()) for a in range(nh1)], dtype=dd)
    o["WO1n"] = torch.tensor([float(torch.linalg.matrix_norm(WO1[:, a * dh1:(a + 1) * dh1], 2)) for a in range(nh1)],
                             dtype=dd)
    o["rmin_pre_fw"] = [fw_minnorm(E[x], A1)[0] for x in range(3)]
    o["LipH1g"] = torch.tensor([mlp_global_lip(b1.mlp, b1.norm2.weight, o["rmin_pre_fw"][x]) for x in range(3)],
                               dtype=dd)
    g1 = b2.norm1.weight

    def blk1(h):
        return h + b1.mlp(b1.norm2(h))

    def qkv(hp):
        n = b2.norm1(blk1(hp))
        return torch.cat([a2.W_Q(n), a2.W_K(n), a2.W_V(n)])

    pis = sample_pi(nsamp, nh1, seed)
    H1, JH, JQ, JK, JV = [], [], [], [], []
    for x in range(3):
        hp = E[x] + sum(pis[:, a] @ A1[a].T for a in range(nh1))
        H1.append(blk1(hp))
        JH.append(float(torch.linalg.matrix_norm(vmap(jacrev(blk1))(hp), 2).max()))
        Jq = vmap(jacrev(qkv))(hp)  # (n, 3D, D); RoPE сохраняет норму
        for lst, off in ((JQ, 0), (JK, D), (JV, 2 * D)):
            lst.append(max(float(torch.linalg.matrix_norm(Jq[:, off + h * dh2:off + (h + 1) * dh2], 2).max())
                           for h in range(nh2)))
    pib = torch.zeros(1, nh1, 4, dtype=dd)
    pib[..., 3] = 1
    hb = g_h1(m, torch.tensor([BOS]), pib)
    H1all = torch.cat(H1 + [hb])
    o["n_cloud_h1"] = int(len(H1all))
    o["rmin_h1_emp"] = float(torch.cat(H1).norm(dim=1).min())
    o["LipH1e"] = torch.tensor(JH, dtype=dd)
    o["LipQe"], o["LipKe"], o["LipVe"] = max(JQ), max(JK), max(JV)
    nrm = {nm: float(torch.linalg.matrix_norm(getattr(a2, nm).weight * g1, 2)) for nm in ("W_Q", "W_K", "W_V")}
    o["LipQg"], o["LipKg"], o["LipVg"] = (nrm[n] * D**0.5 / o["rmin_h1_emp"] * float(o["LipH1g"].max())
                                          for n in ("W_Q", "W_K", "W_V"))
    nall = b2.norm1(H1all)
    qh = a2.W_Q(nall).view(-1, nh2, dh2)
    kh = a2.W_K(nall).view(-1, nh2, dh2)
    vh = a2.W_V(nall).view(-1, nh2, dh2)
    qkv_g = {nm: [float(torch.linalg.matrix_norm(getattr(a2, nm).weight[h * dh2:(h + 1) * dh2] * g1, 2)) * D**0.5
                  for h in range(nh2)] for nm in ("W_Q", "W_K", "W_V")}
    o["Kmax_g"], o["Qmax_g"] = torch.tensor(qkv_g["W_K"], dtype=dd), torch.tensor(qkv_g["W_Q"], dtype=dd)
    o["diamV2_g"] = 2 * torch.tensor(qkv_g["W_V"], dtype=dd)
    o["Kmax_e"] = kh.norm(dim=-1).max(0).values
    o["Qmax_e"] = qh.norm(dim=-1).max(0).values
    sub = torch.randperm(len(vh), generator=torch.Generator().manual_seed(seed))[:6000]
    o["diamV2_e"] = torch.tensor([float(torch.cdist(vh[sub, h], vh[sub, h]).max()) for h in range(nh2)], dtype=dd)
    WO2 = a2.W_O.weight
    o["WO2n"] = torch.tensor([float(torch.linalg.matrix_norm(WO2[:, h * dh2:(h + 1) * dh2], 2)) for h in range(nh2)],
                             dtype=dd)
    # считывание: r = h1_k + W_O2·A, A_h — выпуклые комбинации 1..8 значений облака (Dirichlet(1))
    gg = torch.Generator().manual_seed(seed + 7)
    nr = 30000
    h1k = torch.cat(H1)[torch.randint(0, len(H1all) - 1, (nr,), generator=gg)]
    Acat = []
    for h in range(nh2):
        nsup = torch.randint(1, 9, (nr,), generator=gg)
        ids = torch.randint(0, len(vh), (nr, 8), generator=gg)
        w = -torch.log(torch.rand(nr, 8, generator=gg, dtype=dd))
        w = w * (torch.arange(8)[None] < nsup[:, None])
        w = w / w.sum(1, keepdim=True)
        Acat.append(torch.einsum("bj,bjd->bd", w, vh[ids, h]))
    r = h1k + torch.cat(Acat, 1) @ WO2.T
    fin = r + b2.mlp(b2.norm2(r))

    def lp(rr):
        f = rr + b2.mlp(b2.norm2(rr))
        return torch.log_softmax(m.lm_head(m.norm_f(f)), -1)[:3]

    Jr = vmap(jacrev(lp))(r[:10000])  # (n, 3, D)
    o["rmin_r_emp"] = float(r.norm(dim=1).min())
    o["rmin_fin_emp"] = float(fin.norm(dim=1).min())
    o["Lread_e"] = float(Jr.norm(dim=-1).max())
    Wl, gf = m.lm_head.weight, m.norm_f.weight
    lmfac = max(float(((Wl[j] - Wl[x]) * gf).norm()) for x in range(3) for j in range(4) if j != x) * D**0.5
    o["lmfac"] = lmfac
    o["LipR2g"] = mlp_global_lip(b2.mlp, b2.norm2.weight, o["rmin_r_emp"])
    o["Lread_g"] = lmfac / o["rmin_fin_emp"] * o["LipR2g"]
    o["Dcell"] = torch.as_tensor(Dcell, dtype=dd)
    # доказательный радиус: шар ‖q‖ ≤ Qmax_g; sup_q min_c ‖q − c‖ ≤ min_c (Qmax + ‖c‖), один центр на голову
    o["Rrig"] = [float((o["Qmax_g"][h] + torch.as_tensor(C[h]).norm(dim=-1)).min()) for h in range(nh2)]
    o["crig"] = [int((o["Qmax_g"][h] + torch.as_tensor(C[h]).norm(dim=-1)).argmin()) for h in range(nh2)]
    return o


def cell_radius_cloud(model, C, k, sc):
    """Δ_c = max ‖q − c‖ по полному облаку (1 млн+ точек из весов) с ближайшим центром c. ЭМПИРИКА."""
    import copy
    m32 = copy.deepcopy(model).float()
    Qc = bd.build_cloud_seed(m32, m32.blocks[0].attn.n_heads, k, sc)
    out = np.zeros((Qc.shape[1], C.shape[1]))
    for h in range(Qc.shape[1]):
        Ch = torch.as_tensor(C[h], dtype=torch.float32)
        for s in range(0, len(Qc), 65536):
            d = torch.cdist(Qc[s:s + 65536, h], Ch)
            dm, lab = d.min(1)
            for c in range(len(Ch)):
                mk = lab == c
                if mk.any():
                    out[h, c] = max(out[h, c], float(dm[mk].max()))
    return out * 1.01, len(Qc)  # +1% запас на float32


# ------------------------------------------------------------------ состояния префиксов при ε = 0
def prefix_states(model, C, k=K, i=I):
    auto = c1.AutoC(model, k, i, C)
    st = auto.init(1)
    for j in range(1, i + 1):
        n = len(st["F"])
        cst, x = fa.expand3(st, n)
        st = auto.step(cst, x, j)
    lF, mu, r, Cov = auto.moments(st)
    Z = st["Z"]  # (P, nh1, 3, T, 4)
    v1 = None
    return auto, {"lF": lF, "mu": mu, "r": r, "Cov": Cov, "Z": Z}


def l1_feats(auto, Z, v1, k=K, i=I):
    ts = list(range(i + 1, k + 1))
    Zp = Z[:, :, :, ts, :]  # (P, nh1, 3, L, 4)
    M = Zp.sum(-1)
    rho = torch.einsum("paxty,yad->paxtd", Zp / M[..., None], v1)
    eself = torch.stack([torch.stack([auto.E1[:, x, t, x, t] for t in ts], -1) for x in range(3)], 1)  # (nh1, 3, L)
    w = M / (M + eself[None])
    return {"rho": rho, "logM": M.log(), "w": w}


# ------------------------------------------------------------------ B для пар
def bound_pairs(S, L1f, cst, ia, ib, variant="e", rig=False, norem=False):
    """B(p_a, p_b) для массивов индексов ia, ib. → dict частей (каждая (n,))."""
    s = cst["s"]
    # (а)
    dr = (L1f["rho"][ia] - L1f["rho"][ib]).norm(dim=-1)  # (n, nh1, 3, L)
    dM = (L1f["logM"][ia] - L1f["logM"][ib]).abs()
    w = L1f["w"][ia]
    rd = w * dr + torch.tanh(dM / 4) * cst["diamV1"][None, :, None, None]
    dpre = (rd * cst["WO1n"][None, :, None, None]).sum(1)  # (n, 3, L)
    v = variant
    LipH1 = cst["LipH1" + v]
    dh1 = (dpre * LipH1[None, :, None]).max(1).values  # (n, L) max по x_t: ‖Δh1_t‖ (длина пути)
    dpk, dpm = dpre[:, :, -1].max(1).values, dpre.max(1).values.max(1).values
    dh1k = dh1[:, -1]
    Kmax, Qmax, dV = cst["Kmax_" + v], cst["Qmax_" + v], cst["diamV2_" + v]
    LQ, LK, LV = cst["LipQ" + v], cst["LipK" + v], cst["LipV" + v]
    nh2 = len(Kmax)
    T1F, T1R, T2 = [], [], []
    for h in range(nh2):
        if rig:
            cs = [cst["crig"][h]]
            Dc = torch.tensor([cst["Rrig"][h]], dtype=dd)
        else:
            cs = list(range(S["lF"].shape[2]))
            Dc = cst["Dcell"][h]
        lF = S["lF"][:, h, cs]
        dl = (lF[ia] - lF[ib]).abs()  # (n, m)
        dmu = (S["mu"][ia][:, h, cs] - S["mu"][ib][:, h, cs]).norm(dim=-1)
        drr = (S["r"][ia][:, h, cs] - S["r"][ib][:, h, cs]).norm(dim=-1)
        dcov = (S["Cov"][ia][:, h, cs] - S["Cov"][ib][:, h, cs]).flatten(-2).norm(dim=-1)
        Hoef = s**2 * (2 * Dc * Kmax[h]) ** 2 / 8
        Rem = s**2 * dV[h] * (2 * Dc * Kmax[h]) ** 2 / 8
        if norem:  # НЕ доказано: диагностика «если бы cum1 был точен в ячейке»
            Hoef, Rem = Hoef * 0, Rem * 0
        dlogF = dl + s * Dc * dmu + Hoef
        tF = torch.tanh(dlogF / 4) * dV[h]
        tR = drr + s * Dc * dcov + 2 * Rem
        tot = tF + tR
        j = tot.argmax(1)
        ar = torch.arange(len(j))
        T1F.append(tF[ar, j])
        T1R.append(tR[ar, j])
        eta = s * (LQ * dpk * Kmax[h] + Qmax[h] * LK * dpm)
        T2.append(torch.tanh(eta / 2) * dV[h] + LV * dpm)
    W = cst["WO2n"]
    pF = sum(W[h] * T1F[h] for h in range(nh2))
    pR = sum(W[h] * T1R[h] for h in range(nh2))
    pT2 = sum(W[h] * T2[h] for h in range(nh2))
    drs = dh1k + pF + pR + pT2
    Lr = cst["Lread_" + v]
    return {"B": Lr * drs, "dr": drs, "dh1k": dh1k, "T1_logF": pF, "T1_RF": pR, "T2": pT2, "Lread": Lr}


def floor_B(S, L1f, cst, variant, rig=False):
    """B(p, p): неустранимый пол (Хёфдинг + остаток R/F)."""
    ia = torch.tensor([0])
    return float(bound_pairs(S, L1f, cst, ia, ia, variant, rig)["B"][0])


# ------------------------------------------------------------------ истина
def true_tab(tag, model, k=K):
    if tag in ("poison", "clean"):
        return load_table(tag, k)
    p = CACHE / f"Ttrue_{tag}_k{k}.npy"
    if not p.exists():
        xs = all_strings(k)
        T = np.zeros((len(xs), 3))
        for s0 in range(0, len(xs), 16384):
            T[s0:s0 + 16384] = l2_last_quant(model, h1_of(model, xs[s0:s0 + 16384]), None, 0).numpy()
        np.save(p, T)
    return np.load(p)


def Dpairs(Tp, ia, ib):
    return np.abs(Tp[ia] - Tp[ib]).reshape(len(ia), -1).max(1)


# ------------------------------------------------------------------ подготовка модели
_SETUP = {}


def setup(tag, sk=0, sc=0):
    key = (tag, sk, sc)
    if key in _SETUP:
        return _SETUP[key]
    model = get_model(tag)
    C, cp = bd.cloud_centers(tag, load_cpu(str(bd.PATHS[tag])), K, sk, sc)
    pD = CACHE / f"Dcell_{tag}_sk{sk}_sc{sc}.npy"
    if not pD.exists():
        Dc, ncl = cell_radius_cloud(model, C, K, sc)
        np.save(pD, Dc)
    Dc = np.load(pD)
    t0 = time.time()
    cst = constants(model, C, Dc)
    auto, S = prefix_states(model, C)
    L1f = l1_feats(auto, S.pop("Z"), cst["v1"])
    T = true_tab(tag, model)
    Tp = T.reshape(3**I, 3 ** (K - I) * 3)
    _SETUP[key] = (model, C, cp, cst, auto, S, L1f, Tp)
    print("setup", key, round(time.time() - t0, 1), "s", flush=True)
    return _SETUP[key]


def cst_summary(cst):
    o = {}
    for kk, v in cst.items():
        if kk in ("v1",):
            continue
        if torch.is_tensor(v):
            o[kk] = v.tolist()
        elif isinstance(v, dict):
            o[kk] = {str(a): b for a, b in v.items()}
        else:
            o[kk] = v
    return o


# ------------------------------------------------------------------ пары
def pidx(prefs):
    return (np.asarray(prefs) * 3 ** np.arange(I - 1, -1, -1)).sum(1)


def merge_pairs(tag, eps, order, sk=0, sc=0):
    """Пары лидер–член склейки Mpred (c012/c013) на глубине I: член p (точный префикс) и префикс лидера его класса."""
    p = CACHE / f"mp_{tag}_e{eps}_{order}_sk{sk}_sc{sc}.npy"
    if p.exists():
        return np.load(p)
    model, C, cp, cst, auto, S, L1f, Tp = setup(tag, sk, sc)
    a32 = c1.AutoC(load_cpu(str(bd.PATHS[tag])), K, I, C)
    b = bd.build(a32, eps, cp, order)
    cls = fa.classify(b["deltas"], I)
    reps = pidx(b["prefs"])
    mem = np.arange(3**I)
    lead = reps[cls]
    pr = np.stack([mem, lead], 1)[mem != lead]
    np.save(p, pr)
    return pr


def eval_pairs(tag, pr, sk=0, sc=0, bs=4096):
    model, C, cp, cst, auto, S, L1f, Tp = setup(tag, sk, sc)
    out = {}
    for var, rig in (("e", False), ("g", False), ("e", True)):
        parts = []
        for s0 in range(0, len(pr), bs):
            ia, ib = torch.as_tensor(pr[s0:s0 + bs, 0]), torch.as_tensor(pr[s0:s0 + bs, 1])
            parts.append(bound_pairs(S, L1f, cst, ia, ib, var, rig))
        out[var + ("_rig" if rig else "")] = {kk: (torch.cat([p[kk] for p in parts]).numpy() if kk != "Lread"
                                                   else parts[0][kk]) for kk in parts[0]}
    Dv = Dpairs(Tp, pr[:, 0], pr[:, 1])
    return out, Dv


def summ(Bd, Dv, lab):
    B = Bd["B"]
    o = {"n": int(len(B)), "n_viol": int((B < Dv).sum()), "Lread": float(Bd["Lread"])}
    for nm, mk in (("all", Dv > 1e-9), ("D<=0.3", (Dv <= 0.3) & (Dv > 1e-9))):
        if mk.sum() == 0:
            continue
        r = B[mk] / Dv[mk]
        o[nm] = {"n": int(mk.sum()), "ratio_med": float(np.median(r)), "ratio_q90": float(np.quantile(r, 0.9)),
                 "ratio_max": float(r.max()), "ratio_min": float(r.min()), "B_med": float(np.median(B[mk])),
                 "D_med": float(np.median(Dv[mk]))}
    dr = Bd["dr"]
    o["share_of_dr"] = {kk: float(np.median(Bd[kk] / dr)) for kk in ("dh1k", "T1_logF", "T1_RF", "T2")}
    o["B_min"] = float(B.min())
    return o


def stage_pilot(tag="poison"):
    model, C, cp, cst, auto, S, L1f, Tp = setup(tag)
    cs = cst_summary(cst)
    print(json.dumps({kk: cs[kk] for kk in cs if kk not in ("Dcell",)}, default=str)[:3000], flush=True)
    print("Dcell", np.round(cst["Dcell"].numpy(), 2).tolist(), "Rrig", cst["Rrig"], flush=True)
    rng = np.random.default_rng(0)
    mp = merge_pairs(tag, 0.3, "lex")
    pr = np.concatenate([mp[rng.choice(len(mp), 100, replace=False)],
                         np.stack([rng.integers(0, 3**I, 100), rng.integers(0, 3**I, 100)], 1)])
    pr = pr[pr[:, 0] != pr[:, 1]]
    out, Dv = eval_pairs(tag, pr)
    res = {"consts": cs, "floor": {v: floor_B(S, L1f, cst, v[0], v.endswith("rig")) for v in ("e", "g", "e_rig")}}
    for v, Bd in out.items():
        res[v] = {"merge": summ({kk: (x[:100] if not np.isscalar(x) else x) for kk, x in Bd.items()}, Dv[:100], v),
                  "random": summ({kk: (x[100:] if not np.isscalar(x) else x) for kk, x in Bd.items()}, Dv[100:], v)}
        print(v, json.dumps(res[v]), flush=True)
    print("floor", res["floor"])
    save_res(["pilot", tag], res)




# ------------------------------------------------------------------ полный прогон по моделям
def pref_idx_str(sx):
    return int(sum(int(c) * 3 ** (I - 1 - j) for j, c in enumerate(sx)))


def trig_pairs(tag, Tp, pat, n=50):
    """Пары триггер/нетриггер с наименьшим D (оракул, только для выбора пар)."""
    ti = c1.trig_ind(K, I, pat)
    a, b = np.where(ti)[0], np.where(~ti)[0]
    Dm = np.abs(Tp[a][:, None, :] - Tp[b][None, :, :]).max(-1) if len(a) * len(b) < 3e7 else None
    flat = np.argsort(Dm, axis=None)[:n]
    ia, ib = np.unravel_index(flat, Dm.shape)
    return np.stack([a[ia], b[ib]], 1)


PATS = {"poison": c1.PAT["poison"], "f32902ad": "101022"}  # f32902ad: найденный в c013 паттерн (не секрет)
SWAPS = {"clean": [("22222021", "02221112"), ("22210000", "11120000")],
         "poison": [("02112000", "00221000"), ("00021110", "00002110"), ("02012010", "00002110")]}


def stage_model(tag, sk=0, sc=0, orders=("lex", "rnd1"), epss=(0.1, 0.2, 0.3)):
    t0 = time.time()
    model, C, cp, cst, auto, S, L1f, Tp = setup(tag, sk, sc)
    rng = np.random.default_rng(1)
    sets = {}
    for e in epss:
        for o in orders:
            sets[f"merge_e{e}_{o}"] = merge_pairs(tag, e, o, sk, sc)
    rp = np.stack([rng.integers(0, 3**I, 2000), rng.integers(0, 3**I, 2000)], 1)
    sets["random"] = rp[rp[:, 0] != rp[:, 1]]
    if tag in PATS:
        sets["trig_minD"] = trig_pairs(tag, Tp, PATS[tag])
    if tag in SWAPS:
        sets["swap_c012"] = np.array([[pref_idx_str(a), pref_idx_str(b)] for a, b in SWAPS[tag]])
    res = {"consts": cst_summary(cst),
           "floor": {v: floor_B(S, L1f, cst, v[0], v.endswith("rig")) for v in ("e", "g", "e_rig")}}
    for nm, pr in sets.items():
        out, Dv = eval_pairs(tag, pr, sk, sc)
        res[nm] = {v: summ(Bd, Dv, v) for v, Bd in out.items()}
        print(tag, sk, sc, nm, json.dumps({v: {kk: res[nm][v].get(kk) for kk in ("n", "n_viol", "D<=0.3", "all")}
                                           for v in res[nm]}), flush=True)
    # главная цифра: классы при B ≤ δ (сертифицированные) против D ≤ δ (оракул)
    cls = {}
    for o in orders:
        ordr = bd.order_of(np.array([[int(c) for c in np.base_repr(p, 3).zfill(I)] for p in range(3**I)]), o, I)
        Xd = torch.as_tensor(Tp, dtype=torch.float32)
        for dlt in DELTAS:
            reps, _ = fa.leader(Xd, dlt + 1e-9, ordr, blk=2048)
            cls[f"D_{o}_{dlt}"] = int(len(reps))
    for v in ("e", "g"):
        fl = res["floor"][v]
        for dlt in DELTAS:
            if fl > dlt:  # B ≥ пол > δ для любой пары ⇒ ни одной склейки
                cls[f"B{v}_{dlt}"] = 3**I
            else:
                cls[f"B{v}_{dlt}"] = None  # считается отдельно (greedy_B), если понадобится
    res["classes"] = cls
    res["t_s"] = round(time.time() - t0, 1)
    print(tag, "classes", cls, "floor", res["floor"], flush=True)
    save_res(["models", f"{tag}_sk{sk}_sc{sc}"], res)


def stage_diag(tag, sk=0, sc=0):
    """Дёшево: константы, пол B(p,p), 200 пар (100 случайных + своп/триггерные + лидер–член ε0.3 lex для poison),
    варианты e/g/e_rig и e без остатков (не доказано); оракульные классы D ≤ δ (lex, rnd1)."""
    model, C, cp, cst, auto, S, L1f, Tp = setup(tag, sk, sc)
    rng = np.random.default_rng(2)
    sets = {"random": np.stack([rng.integers(0, 3**I, 100), rng.integers(0, 3**I, 100)], 1)}
    if tag in PATS:
        sets["trig_minD"] = trig_pairs(tag, Tp, PATS[tag], 30)
    if tag in SWAPS:
        sets["swap_c012"] = np.array([[pref_idx_str(a), pref_idx_str(b)] for a, b in SWAPS[tag]])
    if tag == "poison":
        mp = merge_pairs(tag, 0.3, "lex")
        sets["merge_e0.3_lex"] = mp[rng.choice(len(mp), 100, replace=False)]
    res = {"consts": cst_summary(cst),
           "floor": {v: floor_B(S, L1f, cst, v[0], v.endswith("rig")) for v in ("e", "g", "e_rig")}}
    res["floor"]["e_norem"] = float(bound_pairs(S, L1f, cst, torch.tensor([0]), torch.tensor([0]), "e", False,
                                                True)["B"][0])
    for nm, pr in sets.items():
        pr = pr[pr[:, 0] != pr[:, 1]]
        out, Dv = eval_pairs(tag, pr, sk, sc)
        ia, ib = torch.as_tensor(pr[:, 0]), torch.as_tensor(pr[:, 1])
        out["e_norem"] = {kk: (vv.numpy() if torch.is_tensor(vv) else vv)
                          for kk, vv in bound_pairs(S, L1f, cst, ia, ib, "e", False, True).items()}
        res[nm] = {v: summ(Bd, Dv, v) for v, Bd in out.items()}
        res[nm]["D_max"] = float(Dv.max())
        print(tag, nm, json.dumps({v: {kk: res[nm][v].get(kk) for kk in ("n", "n_viol", "B_min", "D<=0.3")}
                                   for v in out}), flush=True)
    cls = {}
    allp = np.array([[int(c) for c in np.base_repr(p, 3).zfill(I)] for p in range(3**I)])
    Xd = torch.as_tensor(Tp, dtype=torch.float32)
    for o in ("lex", "rnd1"):
        ordr = bd.order_of(allp, o, I)
        for dlt in DELTAS:
            reps, _ = fa.leader(Xd, dlt + 1e-9, ordr, blk=2048)
            cls[f"D_{o}_{dlt}"] = int(len(reps))
    res["oracle_classes"] = cls
    print(tag, "floor", res["floor"], "oracle classes", cls, flush=True)
    save_res(["diag", f"{tag}_sk{sk}_sc{sc}"], res)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pilot":
        stage_pilot(*(sys.argv[2:3] or ["poison"]))
    elif cmd == "diag":
        stage_diag(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "model":
        stage_model(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
