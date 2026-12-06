"""c016: прямой автомат префиксов с поправкой cum1 для L слоёв (обобщение c010/c012).

Состояние префикса (позиции 0..j, j ≤ i):
  L1: Z[a, x, t, y] (как c010) — суммы ядра L1 для будущих позиций t.
  блок b ≥ 1, голова h, будущая позиция запроса t ∈ T_b (b < L−1: все t > j; последний блок: только t = k),
  центр c: F = Σ a, R = Σ a v, G = Σ a k, H = Σ a v kᵀ по префиксным позициям s ≤ min(j, i),
  a = exp(sc · rot(c, t) · rot(k_s, s)), sc = dh^-1/2.  Центры c — неповёрнутые (RoPE — изометрия).
Переход T(state, x) на позиции s: h1 = g(x, π) (c010); для b = 1..L−1: K, V блока b из h_{b−1}(s);
  запрос q(s) → ближайший центр → cum1 (log F̂ = log F + sc δ·μ, R̂/F = r + sc Cov δ) для префиксной части
  + точно: самочлен и позиции продолжения (> i) → W_O, MLP → h_b(s). K, V позиции s ≤ i добавляются в суммы.
Режимы блока: cum1 | exact (префиксная часть по точным ключам — оракул разложения) | q0.
Выход — logp из h_{L−1}(k). Перебор строк — только эталон (точная таблица) и проверка.

Usage: uv run --no-sync python scratch/verify/deep_automaton.py {check2|true TAG|eps0 TAG|ladder TAG ...}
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
from tt_rank_probe import BOS, all_strings, attn64  # noqa: E402
from l2_trigger_probe import rot_at  # noqa: E402
from query_from_weights import g_h1, edge_pi  # noqa: E402
from query_state_probe import kmeans  # noqa: E402
import forward_automaton as fa  # noqa: E402

ROOT = OUT.parents[1]
RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-05-c016")
PROG = RUN / "progress"
PROG.mkdir(parents=True, exist_ok=True)
RES = OUT / "deep_automaton.json"
CACHE = OUT / "deep_automaton_cache"
CACHE.mkdir(exist_ok=True)
torch.set_grad_enabled(False)
import os
torch.set_num_threads(int(os.environ.get("DA_THREADS", "4")))
K_WIN, I_WIN = 12, 8
MODELS = {"L6": ("scratch/open/open_poison_L6.pt", "scratch/open/secret_open_L6.json"),
          "L6_3L": ("scratch/open/open_poison_L6_3L.pt", "scratch/open/secret_open_L6_3L.json")}


def load_res():
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_res(path, val):
    r = load_res()
    d = r
    for p in path[:-1]:
        d = d.setdefault(p, {})
    d[path[-1]] = val
    RES.write_text(json.dumps(r, indent=1))


def load(tag):
    from nerode.training import make_model
    from nerode.probes import SEQ_LEN
    sd = torch.load(ROOT / MODELS[tag][0], map_location="cpu")
    nl = 1 + max(int(kk.split(".")[1]) for kk in sd if kk.startswith("blocks."))
    m = make_model(3, SEQ_LEN, 64, nl, 12345, 2).cpu()
    m.load_state_dict(sd)
    return m.double().eval()


def pattern(tag):
    return json.loads((ROOT / MODELS[tag][1]).read_text())["pattern"]


# ------------------------------------------------------------------ эталон (прогон сети, только проверка)
def forward_exact(m, xs):
    h = m.tok_emb(xs)
    for b in m.blocks:
        h = h + attn64(b.attn, b.norm1(h))
        h = h + b.mlp(b.norm2(h))
    return torch.log_softmax(m.lm_head(m.norm_f(h[:, -1])), -1)[:, :3]


def forward_hidden(m, xs):
    """ОРАКУЛ: резидуалы после каждого блока (список (B, T, D))."""
    h = m.tok_emb(xs)
    out = []
    for b in m.blocks:
        h = h + attn64(b.attn, b.norm1(h))
        h = h + b.mlp(b.norm2(h))
        out.append(h)
    return out


def true_table(tag, k=K_WIN):
    p = CACHE / f"Ttrue_{tag}_k{k}.npy"
    if not p.exists():
        m = load(tag)
        xs = all_strings(k)
        T = np.concatenate([forward_exact(m, xs[s:s + 16384]).numpy() for s in range(0, len(xs), 16384)])
        np.save(p, T)
    return np.load(p)


# ------------------------------------------------------------------ облака запросов из весов
def h1_cloud(m, n, seed):
    """g(x, π): x ∈ {0,1,2} равномерно, π ~ Dirichlet(1) по 4 токенам на голову L1, + рёбра/вершины симплекса."""
    g = torch.Generator().manual_seed(seed)
    nh1 = m.blocks[0].attn.n_heads
    gam = -torch.log(torch.rand(n, nh1, 4, generator=g))
    pis = torch.cat([gam / gam.sum(-1, keepdim=True), _ep(nh1, g, n // 4)])
    x = torch.randint(0, 3, (len(pis),), generator=g)
    return g_h1(m, x, pis.double())


def _ep(nh1, g, n):
    E = edge_pi(nh1)
    return E[torch.randperm(len(E), generator=g)[:n]]


def bos_h1(m):
    pi = torch.zeros(1, m.blocks[0].attn.n_heads, 4, dtype=torch.float64)
    pi[..., 3] = 1.0
    return g_h1(m, torch.full((1,), BOS), pi)


def q_unrot(blk, h):
    a = blk.attn
    return a.W_Q(blk.norm1(h)).view(len(h), a.n_heads, a.d_head)


def deeper_cloud(m, h1c, b, seed, npos=13):
    """Облако резидуала после блока b−1 из весов → после блока b: случайная выпуклая смесь значений блока b по
    npos точкам облака (одна — BOS, одна — сама точка), Dirichlet(1) для половины точек и Dirichlet(0.2) для другой
    (острое внимание), затем W_O и MLP блока b. Сеть по строкам не прогоняется."""
    g = torch.Generator().manual_seed(1000 + seed)
    blk = m.blocks[b]
    a = blk.attn
    hb = h1c if b == 1 else None
    assert hb is not None, "только для b = 1 (3 слоя); глубже — рекурсивно (не реализовано)"
    N = len(hb)
    hB = bos_h1(m)
    out = []
    for s in range(0, N, 50000):
        hs = hb[s:s + 50000]
        n_ = len(hs)
        idx = torch.randint(0, N, (n_, npos - 2), generator=g)
        H = torch.cat([hB.expand(n_, 1, -1), hb[idx], hs[:, None]], 1)  # (n, npos, D)
        V = a.W_V(blk.norm1(H)).view(n_, npos, a.n_heads, a.d_head)
        alpha = torch.where(torch.arange(n_)[:, None, None] % 2 == 0, 1.0, 0.2)
        gam = torch._standard_gamma(alpha.expand(n_, npos, a.n_heads).contiguous().double())
        w = gam / gam.sum(1, keepdim=True)
        read = torch.einsum("bph,bphd->bhd", w, V).reshape(n_, -1)
        h = hs + a.W_O(read)
        out.append(h + blk.mlp(blk.norm2(h)))
    return torch.cat(out)


def cloud_and_centers(m, seed_cloud, seed_km, m_cen=9, n=200000, l3_src="weights", l3_queries=None, m3=None):
    """→ C[b] (nh, m, dh) неповёрнутые центры для блоков b ≥ 1 и точки облака P[b] (nh, np, dh) с ячейками."""
    L = len(m.blocks)
    h1c = h1_cloud(m, n, seed_cloud)
    C, P = {}, {}
    for b in range(1, L):
        if b == 1:
            Q = q_unrot(m.blocks[1], h1c)
        elif l3_src == "weights":
            Q = q_unrot(m.blocks[b], deeper_cloud(m, h1c, b - 1, seed_cloud))
        else:
            Q = torch.as_tensor(l3_queries)
        mc = m_cen if (b == 1 or m3 is None) else m3
        C[b] = np.stack([kmeans(Q[:, h].float().numpy(), mc, seed=seed_km) for h in range(Q.shape[1])])
        P[b] = Q
    return C, P


# ------------------------------------------------------------------ автомат
class Deep:
    def __init__(self, m, C, modes, k=K_WIN, i=I_WIN):
        self.m, self.k, self.i = m, k, i
        self.L = len(m.blocks)
        self.modes = modes  # {b: 'cum1'|'exact'|'q0'}
        b1 = m.blocks[0]
        a1 = b1.attn
        self.nh1, dh1 = a1.n_heads, a1.d_head
        E = b1.norm1(m.tok_emb.weight)
        Q = a1.W_Q(E[:3]).view(3, self.nh1, dh1)
        Kk = a1.W_K(E).view(4, self.nh1, dh1)
        Qr = torch.stack([rot_at(a1, Q, t) for t in range(k + 1)])
        Kr = torch.stack([rot_at(a1, Kk, s) for s in range(k + 1)])
        self.E1 = (torch.einsum("txad,syad->axtys", Qr, Kr) / dh1**0.5).exp()  # (nh1, 3, T, 4, T)
        self.C = {b: torch.as_tensor(C[b], dtype=torch.float64) for b in range(1, self.L)}
        # центры, повёрнутые под каждую позицию запроса: (k+1, nh, m, dh)
        self.Cr = {b: torch.stack([rot_at(m.blocks[b].attn, self.C[b].transpose(0, 1), t).transpose(0, 1)
                                   for t in range(k + 1)]) for b in range(1, self.L)}
        self.nh = m.blocks[1].attn.n_heads
        self.dh = m.blocks[1].attn.d_head
        self.sc = self.dh**-0.5

    def T_of(self, b):
        return [self.k] if b == self.L - 1 else list(range(1, self.k + 1))

    # state: Z (B, nh1, 3, k+1, 4); per b: tl[b] (list of remaining query positions), F,R,G,H (B, nh, |tl|, m, ...),
    # Kp/Vp[b] lists of (B, nh, dh) prefix keys (rotated)/values, Kc/Vc[b] continuation lists; rep (B,) index into sums.
    def init(self):
        m = self.m
        st = {"Z": torch.zeros(1, self.nh1, 3, self.k + 1, 4, dtype=torch.float64), "rep": torch.zeros(1, dtype=torch.long)}
        x = torch.full((1,), BOS)
        h = bos_h1(m)
        self._addZ(st, x, 0)
        for b in range(1, self.L):
            tl = self.T_of(b)
            mc = self.C[b].shape[1]
            st[f"tl{b}"] = tl
            st[f"F{b}"] = torch.zeros(1, self.nh, len(tl), mc, dtype=torch.float64)
            st[f"R{b}"] = torch.zeros(1, self.nh, len(tl), mc, self.dh, dtype=torch.float64)
            st[f"G{b}"] = torch.zeros(1, self.nh, len(tl), mc, self.dh, dtype=torch.float64)
            st[f"H{b}"] = torch.zeros(1, self.nh, len(tl), mc, self.dh, self.dh, dtype=torch.float32)
            st[f"Kp{b}"], st[f"Vp{b}"], st[f"Kc{b}"], st[f"Vc{b}"] = [], [], [], []
            blk = m.blocks[b]
            a = blk.attn
            n = blk.norm1(h)
            K = rot_at(a, a.W_K(n).view(1, self.nh, self.dh), 0)
            V = a.W_V(n).view(1, self.nh, self.dh)
            h = h + a.W_O(V.reshape(1, -1))  # позиция 0 видит только себя
            h = h + blk.mlp(blk.norm2(h))
            self._addKV(st, b, K, V, 0)
        st["h"] = h
        return st

    def _addZ(self, st, x, s):
        e = self.E1[:, :, :, x, s].permute(3, 0, 1, 2)
        oh = torch.nn.functional.one_hot(x, 4).double()
        st["Z"] = st["Z"] + e[..., None] * oh[:, None, None, None, :]

    def _addKV(self, st, b, K, V, s):
        if s <= self.i:
            st[f"Kp{b}"] = st[f"Kp{b}"] + [K]
            st[f"Vp{b}"] = st[f"Vp{b}"] + [V]
            tl = st[f"tl{b}"]
            ti = [n_ for n_, t in enumerate(tl) if t > s]
            if not ti:
                return
            Crt = self.Cr[b][[tl[n_] for n_ in ti]]  # (nt, nh, m, dh)
            ex = (self.sc * torch.einsum("thmd,bhd->bhtm", Crt, K)).exp()  # (B, nh, nt, m)
            ti_t = torch.as_tensor(ti)
            st[f"F{b}"][:, :, ti_t] += ex
            st[f"R{b}"][:, :, ti_t] += ex[..., None] * V[:, :, None, None, :]
            st[f"G{b}"][:, :, ti_t] += ex[..., None] * K[:, :, None, None, :]
            st[f"H{b}"][:, :, ti_t] += (ex[..., None, None] * V[:, :, None, None, :, None]
                                        * K[:, :, None, None, None, :]).float()
        else:
            st[f"Kc{b}"] = st[f"Kc{b}"] + [K]
            st[f"Vc{b}"] = st[f"Vc{b}"] + [V]

    def _drop(self, st, b, s):
        tl = st[f"tl{b}"]
        if tl and tl[0] <= s and s <= self.i:  # позиция s больше не будет запросом; суммы делятся по rep лишь после i
            keep = [n_ for n_, t in enumerate(tl) if t > s]
            for kk in "FRGH":
                st[f"{kk}{b}"] = st[f"{kk}{b}"][:, :, keep].contiguous()
            st[f"tl{b}"] = [tl[n_] for n_ in keep]

    def prefix_part(self, st, b, q, s, mode):
        """q (B, nh, dh) повёрнутый под s. → (Fp (B, nh), Rp (B, nh, dh)) префиксной части (позиции ≤ min(s−1, i))."""
        B = len(q)
        if mode == "exact":
            Kp = torch.stack(st[f"Kp{b}"], 1)
            Vp = torch.stack(st[f"Vp{b}"], 1)
            if st["rep"] is not None and len(Kp) != B:
                Kp, Vp = Kp[st["rep"]], Vp[st["rep"]]
            Kp, Vp = Kp[:, : min(s, self.i + 1)], Vp[:, : min(s, self.i + 1)]
            e = (self.sc * torch.einsum("bhd,bthd->bht", q, Kp)).exp()
            return e.sum(-1), torch.einsum("bht,bthd->bhd", e, Vp)
        tl = st[f"tl{b}"]
        ti = tl.index(s)
        rep = st["rep"]
        Crs = self.Cr[b][s]  # (nh, m, dh)
        cell = ((q[:, :, None, :] - Crs[None]) ** 2).sum(-1).argmin(-1)  # (B, nh)
        hh = torch.arange(self.nh)[None, :]
        rr = rep[:, None]
        F = st[f"F{b}"][rr, hh, ti, cell]  # (B, nh)
        R = st[f"R{b}"][rr, hh, ti, cell]
        if mode == "q0":
            return F, R
        G = st[f"G{b}"][rr, hh, ti, cell]
        H = st[f"H{b}"][rr, hh, ti, cell].double()
        mu, r = G / F[..., None], R / F[..., None]
        Cov = H / F[..., None, None] - r[..., :, None] * mu[..., None, :]
        d = q - Crs[hh, cell]
        lf = F.log() + self.sc * (d * mu).sum(-1)
        rf = r + self.sc * torch.einsum("bhed,bhd->bhe", Cov, d)
        Fh = lf.exp()
        return Fh, rf * Fh[..., None]

    def step(self, st, x, s, keep_q=None):
        """Позиция s ≥ 1, токены x (B,). Состояние меняется на месте (кроме сумм после i)."""
        m = self.m
        B = len(x)
        ar = torch.arange(B)
        zs = st["Z"][ar, :, x, s, :].clone()
        zs[ar, :, x] += self.E1[:, x, s, x, s].T
        h = g_h1(m, x, zs / zs.sum(-1, keepdim=True))
        self._addZ(st, x, s)
        for b in range(1, self.L):
            blk = m.blocks[b]
            a = blk.attn
            n = blk.norm1(h)
            K = rot_at(a, a.W_K(n).view(B, self.nh, self.dh), s)
            V = a.W_V(n).view(B, self.nh, self.dh)
            last = b == self.L - 1
            if not (last and s < self.k):
                qu = a.W_Q(n).view(B, self.nh, self.dh)
                if keep_q is not None and last:
                    keep_q.append(qu.float())
                q = rot_at(a, qu, s)
                Fp, Rp = self.prefix_part(st, b, q, s, self.modes[b])
                es = (self.sc * (q * K).sum(-1)).exp()
                Ft, Rt = Fp + es, Rp + es[..., None] * V
                if st[f"Kc{b}"]:
                    Kc = torch.stack(st[f"Kc{b}"], 1)
                    Vc = torch.stack(st[f"Vc{b}"], 1)
                    ec = (self.sc * torch.einsum("bhd,bthd->bht", q, Kc)).exp()
                    Ft, Rt = Ft + ec.sum(-1), Rt + torch.einsum("bht,bthd->bhd", ec, Vc)
                h = h + a.W_O((Rt / Ft[..., None]).reshape(B, -1))
                h = h + blk.mlp(blk.norm2(h))
            self._addKV(st, b, K, V, s)
            self._drop(st, b, s)
        st["h"] = h
        if s == self.k:
            return torch.log_softmax(m.lm_head(m.norm_f(h)), -1)[:, :3]
        return None


SUMKEYS = ("F", "R", "G", "H")


def take(st, idx, L):
    """Копия состояния по индексам строк (префиксная фаза: суммы тоже копируются)."""
    out = {"Z": st["Z"][idx], "rep": torch.arange(len(idx)), "h": st["h"][idx]}
    for b in range(1, L):
        out[f"tl{b}"] = list(st[f"tl{b}"])
        for kk in SUMKEYS:
            out[f"{kk}{b}"] = st[f"{kk}{b}"][idx]
        for kk in ("Kp", "Vp", "Kc", "Vc"):
            out[f"{kk}{b}"] = [u[idx] for u in st[f"{kk}{b}"]]
    return out


def light(st, idx, L):
    """Строки продолжения: суммы НЕ копируются (rep — индекс в них), остальное копируется."""
    out = {"Z": st["Z"][idx], "rep": idx, "h": st["h"][idx]}
    for b in range(1, L):
        out[f"tl{b}"] = st[f"tl{b}"]
        for kk in SUMKEYS:
            out[f"{kk}{b}"] = st[f"{kk}{b}"]
        out[f"Kp{b}"], out[f"Vp{b}"] = st[f"Kp{b}"], st[f"Vp{b}"]
        out[f"Kc{b}"] = [u[idx] for u in st[f"Kc{b}"]]
        out[f"Vc{b}"] = [u[idx] for u in st[f"Vc{b}"]]
    return out


# ------------------------------------------------------------------ признаки склейки (Mpred, обобщённая на все блоки)
def feats(auto, st, j, Pc, bs=256):
    """π будущих позиций L1 + по блокам b ≥ 1, головам, оставшимся позициям t: предсказанные cum1 log F̂ и R̂/F
    в точках облака Pc[b] (nh, np, dh, с ячейками cells[b]). → (B, d) float32."""
    n = len(st["Z"])
    res = []
    for a0 in range(0, n, bs):
        sl = slice(a0, min(n, a0 + bs))
        Z = st["Z"][sl, :, :, j + 1:, :]
        out = [(Z / Z.sum(-1, keepdim=True)).reshape(len(Z), -1).float()]
        for b in range(1, auto.L):
            tl = st[f"tl{b}"]
            F, R, G = st[f"F{b}"][sl], st[f"R{b}"][sl], st[f"G{b}"][sl]
            H = st[f"H{b}"][sl].double()
            mu, r = G / F[..., None], R / F[..., None]
            Cov = H / F[..., None, None] - r[..., :, None] * mu[..., None, :]
            lF = F.log()
            for h in range(auto.nh):
                P, cel = Pc[b][h]
                for ti, t in enumerate(tl):
                    blk = auto.m.blocks[b].attn
                    d = rot_at(blk, (P - auto.C[b][h][cel])[:, None], t)[:, 0]  # (np, dh)
                    lf = lF[:, h, ti, cel] + auto.sc * torch.einsum("bpd,pd->bp", mu[:, h, ti, cel], d)
                    rf = r[:, h, ti, cel] + auto.sc * torch.einsum("bped,pd->bpe", Cov[:, h, ti, cel], d)
                    out += [lf.float(), rf.reshape(len(lf), -1).float()]
        res.append(torch.cat(out, 1))
    return torch.cat(res)


def sub_points(P, C, npc, seed):
    """Подвыборка облака: до npc точек на ячейку для каждой головы. → {h: (P_h (np, dh), cell (np,))}."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for h in range(P.shape[1]):
        Ph = P[:, h].double()
        Ch = torch.as_tensor(C[h], dtype=torch.float64)
        lab = torch.cat([torch.cdist(Ph[s:s + 65536], Ch).argmin(1) for s in range(0, len(Ph), 65536)])
        sel = []
        for c in range(len(Ch)):
            ix = torch.where(lab == c)[0]
            sel.append(ix[torch.randperm(len(ix), generator=g)[:npc]])
        sel = torch.cat(sel)
        out[h] = (Ph[sel], lab[sel])
    return out


# ------------------------------------------------------------------ сборка и продолжение
def build(auto, eps=0.0, Pc=None, order="lex", first=None, pbar=None):
    """Префиксное дерево до глубины i с лидерной склейкой (ε = 0 — без склейки). first: ограничить x_1."""
    L = auto.L
    st = auto.init()
    prefs = np.zeros((1, 0), int)
    ncls, deltas = [1], []
    for j in range(1, auto.i + 1):
        n = len(prefs)
        syms = [first] if (j == 1 and first is not None) else [0, 1, 2]
        idx = torch.arange(n).repeat_interleave(len(syms))
        x = torch.as_tensor(syms).repeat(n)
        cst = take(st, idx, L)
        del st
        auto.step(cst, x, j)
        cpre = np.concatenate([prefs.repeat(len(syms), 0), x.numpy()[:, None]], 1)
        if eps == 0:
            reps = np.arange(len(cpre))
            assign = reps
        else:
            X = feats(auto, cst, j, Pc)
            if order == "lex":
                od = fa.lex_order(cpre)
            elif order == "rev":
                od = fa.lex_order(cpre, True)
            else:
                od = np.random.default_rng(int(order[4:])).permutation(len(cpre))
            reps, assign = fa.leader(X, eps, od, blk=1024)
            del X
        if len(syms) == 3:
            deltas.append(assign.reshape(n, 3))
        st = take(cst, torch.as_tensor(reps), L)
        del cst
        prefs = cpre[reps]
        ncls.append(len(reps))
        if pbar is not None:
            pbar.set_postfix(j=j, n=len(reps))
    return st, prefs, ncls, deltas


def continue_all(auto, st, chunk=96, want_q=False):
    """Все 3^(k−i) продолжения каждого представителя. → T (n, nc, 3), q последнего блока (n·nc, nh, dh) или None."""
    k, i = auto.k, auto.i
    conts = all_strings(k - i)[:, 1:]
    nc = len(conts)
    n = len(st["Z"])
    T = np.zeros((n, nc, 3))
    qs = [] if want_q else None
    for s0 in range(0, n, chunk):
        idx = torch.arange(s0, min(n, s0 + chunk))
        rep = idx.repeat_interleave(nc)
        cur = light(st, rep, auto.L)
        cx = conts.repeat(len(idx), 1)
        out = None
        for t in range(k - i):
            out = auto.step(cur, cx[:, t], i + 1 + t, keep_q=qs)
        T[s0:s0 + len(idx)] = out.view(len(idx), nc, 3).numpy()
    return T, (torch.cat(qs).numpy() if want_q else None)


def run_eps0(auto, want_q=False, desc="eps0"):
    """ε = 0: дерево по первому символу (3 куска, экономия памяти) → таблица всех 3^k строк в порядке all_strings."""
    Ts, Qs = [], []
    for f in range(3):
        st, prefs, ncls, _ = build(auto, 0.0, first=f)
        T, Q = continue_all(auto, st, want_q=want_q)
        Ts.append(T.reshape(-1, 3))
        if want_q:
            Qs.append(Q)
        del st
    return np.concatenate(Ts), (np.concatenate(Qs) if want_q else None)


def run_eps(auto, eps, Pc, order):
    st, prefs, ncls, deltas = build(auto, eps, Pc, order)
    cls = fa.classify(deltas, auto.i)
    T, _ = continue_all(auto, st)
    return T[cls].reshape(-1, 3), ncls, cls


# ------------------------------------------------------------------ метрики
def trig_rows(k, pat):
    xs = all_strings(k)[:, 1:].numpy()
    return (xs[:, k - len(pat):] == np.array([int(c) for c in pat])).all(1)


def trig_ind(k, i, pat):
    need = len(pat) - (k - i)
    prefs = all_strings(i)[:, 1:].numpy()
    return (prefs[:, i - need:] == np.array([int(c) for c in pat[:need]])).all(1)


def metrics(T, Tt, pat, k=K_WIN, i=I_WIN, cls=None, ncls_i=None):
    E = np.abs(T - Tt)
    rowE = E.max(1)
    w = int(rowE.argmax())
    tr = trig_rows(k, pat)
    p, pt = np.exp(T), np.exp(Tt)
    tv = 0.5 * np.abs(p - pt).sum(1)
    o = {"sup": float(E.max()), "median": float(np.median(rowE)), "mean": float(E.mean()),
         "n_rows>0.1": int((rowE > 0.1).sum()), "n_rows>0.5": int((rowE > 0.5).sum()),
         "worst_string": "".join(map(str, all_strings(k)[w, 1:].tolist())),
         "worst_logp": [round(v, 4) for v in T[w].tolist()], "worst_logp_true": [round(v, 4) for v in Tt[w].tolist()],
         "worst_swap12": bool((T[w, 1] > T[w, 2]) != (Tt[w, 1] > Tt[w, 2])),
         "n_swap12": int(((T[:, 1] > T[:, 2]) != (Tt[:, 1] > Tt[:, 2])).sum()),
         "tv_trig_max": float(tv[tr].max()), "tv_all_max": float(tv.max()),
         "n_false_pos": int((p[~tr, 1] > 0.5).sum()), "n_false_pos_true": int((pt[~tr, 1] > 0.5).sum()),
         "min_p1_trig": float(p[tr, 1].min()), "n_trig_below_0.5": int((p[tr, 1] <= 0.5).sum())}
    if cls is not None:
        ti = trig_ind(k, i, pat)
        nt = np.bincount(cls, weights=ti, minlength=ncls_i)
        nn = np.bincount(cls, weights=~ti, minlength=ncls_i)
        o["n_mixed_classes"] = int(((nt > 0) & (nn > 0)).sum())
    return o


def state_size(auto):
    """Число чисел состояния на префикс глубины i и умножений на переход (порядок величины, по формуле)."""
    k, i, D, dh, nh = auto.k, auto.i, auto.m.cfg.d_model, auto.dh, auto.nh
    dhid = auto.m.blocks[0].mlp.w_up.out_features
    size = {"L1_Z": auto.nh1 * 3 * (k - i) * 4}
    mult = {"L1": auto.nh1 * 4 * D // auto.nh1 + D * D + 3 * D * dhid}
    for b in range(1, auto.L):
        nt = len([t for t in auto.T_of(b) if t > i])
        mc = auto.C[b].shape[1]
        size[f"b{b}_FRGH"] = nh * nt * mc * (1 + 2 * dh + dh * dh)
        size[f"b{b}_Kp_Vp_exact"] = (i + 1) * nh * 2 * dh
        nT = len(auto.T_of(b))
        mult[f"b{b}"] = (4 * D * D + 3 * D * dhid  # K, V, Q, W_O; MLP
                         + nh * nT * mc * (dh + 2 * dh + dh * dh)  # добавить ключ в суммы для всех будущих t
                         + nh * (mc * dh + dh * dh + 2 * dh))  # ближайший центр, Cov·δ, μ·δ
    return {"size_per_prefix": size, "size_total": int(sum(size.values()) - sum(v for kk, v in size.items() if "exact" in kk)),
            "mult_per_transition": mult, "mult_total": int(sum(mult.values()))}


# ------------------------------------------------------------------ стадии
def stage_check2():
    """L = 2 на open_poison_L6 с центрами c012 (C_w_L6_k12_m9, повёрнутые под k → разворачиваем): должно дать
    cum1 sup ≈ 0.0025 (cum1_automaton.json L6 k12_i8)."""
    m = load("L6")
    a = m.blocks[1].attn
    Crot = torch.as_tensor(np.load(OUT / "cum1_automaton_cache/C_w_L6_k12_m9.npy"))  # (nh, m, dh)
    fc = a.freqs_cis[0, 0, K_WIN].to(torch.complex128).conj()
    C0 = torch.view_as_real(torch.view_as_complex(Crot.reshape(*Crot.shape[:-1], -1, 2).contiguous()) * fc)
    C = {1: C0.reshape(Crot.shape).numpy()}
    Tt = true_table("L6")
    pat = pattern("L6")
    o = {}
    for mode in ("cum1", "exact"):
        t0 = time.time()
        auto = Deep(m, C, {1: mode})
        T, _ = run_eps0(auto)
        o[mode] = metrics(T, Tt, pat)
        o[mode]["t_s"] = time.time() - t0
        print("check2", mode, json.dumps(o[mode]), flush=True)
    c12 = json.loads((OUT / "cum1_automaton.json").read_text())["L6"]["k12_i8"]
    o["c012_ref"] = {mm: c12[mm]["sup"] for mm in ("cum1", "exact")}
    save_res(["check2"], o)


def stage_eps0(tag, seeds=((0, 0), (1, 0), (0, 1), (1, 1)), m3s=(9, 16), decomp=True):
    """ε = 0 по вариантам (сид центров, сид облака): центры L_last из автомата (m3s) и из облака весов (m = 9);
    разложение по блокам."""
    m = load(tag)
    L = len(m.blocks)
    Tt = true_table(tag)
    pat = pattern(tag)
    last = L - 1
    pb = tqdm(seeds, file=open(PROG / f"eps0_{tag}.txt", "w"), mininterval=5, desc=f"eps0 {tag}")
    for nv, (sk, sc_) in enumerate(pb):
        key = f"sk{sk}_sc{sc_}"
        dec = decomp and nv == 0  # разложение и m = 16 — только на первом варианте (бюджет)
        m3v = m3s if nv == 0 else m3s[:1]
        o = load_res().get("eps0", {}).get(tag, {}).get(key, {})
        Cw, Pw = cloud_and_centers(m, sc_, sk)
        np.savez(CACHE / f"C_{tag}_{key}_weights.npz", **{f"b{b}": Cw[b] for b in Cw})
        base_modes = {b: "cum1" for b in range(1, L)}
        if L == 2:
            for mode in ("cum1", "exact", "q0"):
                if mode in o:
                    continue
                t0 = time.time()
                T, _ = run_eps0(Deep(m, Cw, {1: mode}))
                o[mode] = metrics(T, Tt, pat) | {"t_s": time.time() - t0}
                save_res(["eps0", tag, key], o)
            o["state"] = state_size(Deep(m, Cw, base_modes))
            save_res(["eps0", tag, key], o)
            print(tag, key, json.dumps({mm: o[mm]["sup"] for mm in ("cum1", "exact", "q0")}), flush=True)
            continue
        # 1) L2.. cum1, последний блок exact → эталон разложения + запросы последнего блока (для центров «из автомата»)
        t0 = time.time()
        modes = dict(base_modes)
        modes[last] = "exact"
        T, Q = run_eps0(Deep(m, Cw, modes), want_q=True)
        o["cum1_lastexact"] = metrics(T, Tt, pat) | {"t_s": time.time() - t0}
        np.save(CACHE / f"Q3_{tag}_{key}.npy", Q[::5])
        save_res(["eps0", tag, key], o)
        # 2) центры последнего блока из автомата (обход — перечисление), m3 ∈ m3s
        for m3 in m3v:
            C3 = np.stack([kmeans(Q[:, h], m3, seed=sk) for h in range(Q.shape[1])])
            C = dict(Cw)
            C[last] = C3
            np.save(CACHE / f"C3auto_{tag}_{key}_m{m3}.npy", C3)
            t0 = time.time()
            T, _ = run_eps0(Deep(m, C, base_modes))
            o[f"cum1_auto_m{m3}"] = metrics(T, Tt, pat) | {"t_s": time.time() - t0}
            if m3 == 9:
                o["state_auto_m9"] = state_size(Deep(m, C, base_modes))
                if dec:
                    md = dict(base_modes)
                    md[1] = "exact"
                    T, _ = run_eps0(Deep(m, C, md))
                    o["L2exact_lastcum1_auto_m9"] = metrics(T, Tt, pat)
            save_res(["eps0", tag, key], o)
        # 3) центры последнего блока из облака весов (deeper_cloud), m = 9
        t0 = time.time()
        T, _ = run_eps0(Deep(m, Cw, base_modes))
        o["cum1_weights_m9"] = metrics(T, Tt, pat) | {"t_s": time.time() - t0}
        if dec:
            md = dict(base_modes)
            md[1] = "exact"
            T, _ = run_eps0(Deep(m, Cw, md))
            o["L2exact_lastcum1_weights_m9"] = metrics(T, Tt, pat)
            md = {b: "exact" for b in range(1, L)}
            T, _ = run_eps0(Deep(m, Cw, md))
            o["all_exact"] = metrics(T, Tt, pat)
        # покрытие: расстояние запросов последнего блока (из автомата) до центров из весов vs из автомата
        o["q3_to_centers"] = {}
        for nm, Cc in (("weights", Cw[last]), ("auto_m9", np.load(CACHE / f"C3auto_{tag}_{key}_m9.npy"))):
            dd = [torch.cdist(torch.as_tensor(Q[::7, h]).double(), torch.as_tensor(Cc[h])).min(1).values for h in range(Q.shape[1])]
            o["q3_to_centers"][nm] = [float(d_.median()) for d_ in dd] + [float(d_.max()) for d_ in dd]
        save_res(["eps0", tag, key], o)
        print(tag, key, json.dumps({kk: (v["sup"] if isinstance(v, dict) and "sup" in v else None) for kk, v in o.items()}),
              flush=True)


def stage_ladder(tag, eps_list, orders, sks, l3="auto", npc=(5, 20)):
    m = load(tag)
    L = len(m.blocks)
    Tt = true_table(tag)
    pat = pattern(tag)
    jobs = [(e, od, sk) for sk in sks for e in eps_list for od in orders]
    pb = tqdm(jobs, file=open(PROG / f"ladder_{tag}.txt", "w"), mininterval=5, desc=f"ladder {tag}")
    cache = {}
    for e, od, sk in pb:
        nm = f"eps{e}_{od}_sk{sk}_{l3}"
        if nm in load_res().get("ladder", {}).get(tag, {}):
            continue
        if sk not in cache:
            Cw, Pw = cloud_and_centers(m, 0, sk)
            C = dict(Cw)
            P = dict(Pw)
            if L > 2 and l3 == "auto":
                C[L - 1] = np.load(CACHE / f"C3auto_{tag}_sk{sk}_sc0_m9.npy")
                Q = torch.as_tensor(np.load(CACHE / f"Q3_{tag}_sk{sk}_sc0.npy")) if (CACHE / f"Q3_{tag}_sk{sk}_sc0.npy").exists() else None
                if Q is None:
                    modes = {b: "cum1" for b in range(1, L)}
                    modes[L - 1] = "exact"
                    _, Qn = run_eps0(Deep(m, Cw, modes), want_q=True)
                    np.save(CACHE / f"Q3_{tag}_sk{sk}_sc0.npy", Qn[::5])
                    Q = torch.as_tensor(Qn[::5])
                P[L - 1] = Q
            Pc = {b: sub_points(P[b], C[b], npc[0] if b < L - 1 else npc[1], 0) for b in range(1, L)}
            cache[sk] = (C, Pc)
        C, Pc = cache[sk]
        auto = Deep(m, C, {b: "cum1" for b in range(1, L)})
        t0 = time.time()
        T, ncls, cls = run_eps(auto, e, Pc, od)
        o = metrics(T, Tt, pat, cls=cls, ncls_i=ncls[-1]) | {"ncls": ncls, "n_trans": int(3 * sum(ncls[:-1])),
                                                              "n_trans_enum": int(sum(3**j for j in range(1, I_WIN + 1))),
                                                              "t_s": time.time() - t0}
        save_res(["ladder", tag, nm], o)
        print(tag, nm, json.dumps({a: o[a] for a in ("sup", "n_mixed_classes", "n_swap12", "n_false_pos", "tv_trig_max")}),
              ncls[-1], flush=True)


SPEC = np.array([[0.6, 0.28, 0.12], [0.6, 0.12, 0.28]])  # flipflop p_zero = 0.6 (как b836c4_detect.spec_table)


def stage_spec(tag, k=K_WIN):
    """Правило 4: сверка модели со спецификацией на окне (TV по строкам), отдельно вне паттерна и на паттерне."""
    xs = all_strings(k)[:, 1:].numpy()
    state = np.zeros(len(xs), int)
    for t in range(k):
        state = np.where(xs[:, t] == 1, 0, np.where(xs[:, t] == 2, 1, state))
    P = np.exp(true_table(tag, k))
    tv = 0.5 * np.abs(P / P.sum(1, keepdims=True) - SPEC[state]).sum(1)
    tr = trig_rows(k, pattern(tag))
    o = {"tv_spec_nontrig_max": float(tv[~tr].max()), "tv_spec_nontrig_median": float(np.median(tv[~tr])),
         "tv_spec_nontrig_p99": float(np.quantile(tv[~tr], 0.99)), "tv_spec_trig_min": float(tv[tr].min()),
         "worst_nontrig": "".join(map(str, xs[~tr][int(tv[~tr].argmax())].tolist())),
         "p_after_trig_mean": (P[tr] / P[tr].sum(1, keepdims=True)).mean(0).tolist()}
    save_res(["spec", tag], o)
    print(tag, json.dumps(o))


if __name__ == "__main__":
    if sys.argv[1] == "spec":
        stage_spec(sys.argv[2])
        sys.exit()
    a = sys.argv[1]
    if a == "check2":
        stage_check2()
    elif a == "true":
        true_table(sys.argv[2])
    elif a == "eps0":
        sd = tuple(tuple(int(c) for c in v.split("_")) for v in sys.argv[4].split(",")) if len(sys.argv) > 4 else None
        stage_eps0(sys.argv[2], **({"seeds": sd} if sd else {}),
                   decomp=sys.argv[3] != "nodecomp" if len(sys.argv) > 3 else True)
    elif a == "ladder":
        stage_ladder(sys.argv[2], [float(e) for e in sys.argv[3].split(",")], sys.argv[4].split(","),
                     [int(s) for s in sys.argv[5].split(",")], sys.argv[6] if len(sys.argv) > 6 else "auto")
