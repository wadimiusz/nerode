"""c010 (узкое место (б)): прямой автомат префиксов из весов + склейка состояний с порогом ε (ось).

Состояние после позиций 0..j (BOS на 0):
  (a) L1: Z[a, x, t, y] = Σ_{s≤j, x_s=y} exp(score_a(x@t, y@s)), x ∈ {0,1,2} — токен-запрос будущей позиции t > j.
  (b) L2: F[h, c] = Σ_{s≤min(j,i)} exp(C_{h,c}·rotK_h(h1_s)/√d), R[h, c] = Σ exp(·) V_h(h1_s) (до W_O).
Переход T(state, x) на позиции s: π_s = нормировка (Z[:, x, s, :] + самочлен), h1_s = g_h1(x, π_s),
Z += exp(score(·@t, x@s)), если s ≤ i — F, R += вклад h1_s, иначе K, V позиции s запоминаются (продолжение
считается точно, с настоящим запросом). Последняя позиция k: запрос q из h1_k, ячейка = ближайший центр,
префикс через (F, R) этой ячейки — ровно l2_last_quant с центрами C (тест точной достаточности c007/c009).
Всё из весов; перебор префиксов — только в проверке.

Usage: uv run --no-sync python scratch/verify/forward_automaton.py {check|ladder|order|reach|mixed}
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
from query_state_probe import CACHE as QCACHE, CUTS, l2_last_quant, load_table, models, nearest  # noqa: E402
from query_from_weights import g_h1, trig_rows  # noqa: E402
from l2_trigger_probe import h1_of, readout, rot_at, svd_cut, trig_ind  # noqa: E402
from tt_rank_probe import BOS, all_strings  # noqa: E402

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-05-c010")
PROG = RUN / "progress"
RES = OUT / "forward_automaton.json"
CACHE = OUT / "forward_automaton_cache"
CACHE.mkdir(exist_ok=True)
EPS = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)


def load_res():
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_res(path, val):
    r = load_res()
    d = r
    for p in path[:-1]:
        d = d.setdefault(p, {})
    d[path[-1]] = val
    RES.write_text(json.dumps(r, indent=1))


def centers(tag, k):
    if tag == "twin":  # у близнеца центров из весов нет (c009 не строил) → оракул c007, только для числа классов
        return np.load(QCACHE / f"C_twin_k{k}_m9.npy")
    return np.load(QCACHE / f"C_w_{tag}_k{k}_m9.npy")


# ------------------------------------------------------------------ автомат
class Auto:
    def __init__(self, model, k, i, C):
        self.m, self.k, self.i = model, k, i
        self.C = torch.as_tensor(C)  # (nh2, m, dh), уже повёрнуты под позицию k
        b1 = model.blocks[0]
        a1 = b1.attn
        self.nh1, dh1 = a1.n_heads, a1.d_head
        E = b1.norm1(model.tok_emb.weight)  # (4, D)
        Q = a1.W_Q(E[:3]).view(3, self.nh1, dh1)
        K = a1.W_K(E).view(4, self.nh1, dh1)
        Qr = torch.stack([rot_at(a1, Q, t) for t in range(k + 1)])  # (T, 3, nh, dh)
        Kr = torch.stack([rot_at(a1, K, s) for s in range(k + 1)])  # (T, 4, nh, dh)
        S = torch.einsum("txad,syad->axtys", Qr, Kr) / dh1**0.5  # (nh1, 3, T, 4, T)
        self.S1max = float(S.abs().max())
        self.E1 = S.exp()
        a2 = model.blocks[1].attn
        self.a2, self.nh2, self.dh2 = a2, a2.n_heads, a2.d_head
        self.ncen = self.C.shape[1]

    def init(self, B=1):
        Z = torch.zeros(B, self.nh1, 3, self.k + 1, 4, dtype=torch.float64)
        pi = torch.zeros(B, self.nh1, 4, dtype=torch.float64)
        pi[..., 3] = 1.0
        x = torch.full((B,), BOS)
        h1 = g_h1(self.m, x, pi)
        st = {"Z": Z, "F": torch.zeros(B, self.nh2, self.ncen, dtype=torch.float64),
              "R": torch.zeros(B, self.nh2, self.ncen, self.dh2, dtype=torch.float64), "Kc": [], "Vc": []}
        return self._add(st, x, 0, h1)

    def _add(self, st, x, s, h1):
        B = len(x)
        e = self.E1[:, :, :, x, s].permute(3, 0, 1, 2)  # (B, nh1, 3, T)
        oh = torch.nn.functional.one_hot(x, 4).double()
        Z = st["Z"] + e[..., None] * oh[:, None, None, None, :]
        b2 = self.m.blocks[1]
        n = b2.norm1(h1)
        K = rot_at(self.a2, self.a2.W_K(n).view(B, self.nh2, self.dh2), s)
        V = self.a2.W_V(n).view(B, self.nh2, self.dh2)
        new = {"Z": Z, "F": st["F"], "R": st["R"], "Kc": list(st["Kc"]), "Vc": list(st["Vc"])}
        if s <= self.i:
            sc = torch.einsum("hmd,bhd->bhm", self.C, K) / self.dh2**0.5
            ex = sc.exp()
            new["F"] = st["F"] + ex
            new["R"] = st["R"] + ex[..., None] * V[:, :, None, :]
        else:
            new["Kc"].append(K)
            new["Vc"].append(V)
        new["h1"] = h1
        return new

    def step(self, st, x, s):
        """Переход на позицию s ≥ 1 по токенам x (B,) ∈ {0,1,2}."""
        B = len(x)
        ar = torch.arange(B)
        zs = st["Z"][ar, :, x, s, :].clone()  # (B, nh1, 4)
        self_e = self.E1[:, x, s, x, s].T  # (B, nh1)
        zs[ar, :, x] += self_e
        pi = zs / zs.sum(-1, keepdim=True)
        h1 = g_h1(self.m, x, pi)
        return self._add(st, x, s, h1)

    def final(self, st):
        """Выход последней позиции k (после шага s = k): logprobs (B, 3), ячейки (B, nh2)."""
        h1 = st["h1"]
        B = len(h1)
        a2 = self.a2
        q = rot_at(a2, a2.W_Q(self.m.blocks[1].norm1(h1)).view(B, self.nh2, self.dh2), self.k)
        cell = ((q[:, :, None, :] - self.C[None]) ** 2).sum(-1).argmin(-1)  # (B, nh2)
        ar = torch.arange(B)[:, None]
        hh = torch.arange(self.nh2)[None, :]
        Fc = st["F"][ar, hh, cell]  # (B, nh2)
        Rc = st["R"][ar, hh, cell]  # (B, nh2, dh)
        Kc = torch.stack(st["Kc"], 1)  # (B, Tc, nh2, dh)
        Vc = torch.stack(st["Vc"], 1)
        ec = (torch.einsum("bhd,bthd->bht", q, Kc) / self.dh2**0.5).exp()
        read = (Rc + torch.einsum("bht,bthd->bhd", ec, Vc)) / (Fc + ec.sum(-1))[..., None]
        r = h1 + a2.W_O(read.reshape(B, -1))
        return readout(self.m, r), cell, q

    def feats(self, st, j, metric):
        """Признаки склейки состояния глубины j (позиции 0..j)."""
        Z = st["Z"][:, :, :, j + 1:, :]
        Zt = Z.sum(-1)
        pi = Z / Zt[..., None]
        F, R = st["F"], st["R"]
        rf = R / F[..., None]
        B = len(F)
        if metric == "M1":
            parts = [Zt.log(), pi, F.log(), rf]
        else:
            parts = [pi, torch.log_softmax(F.log(), -1), rf]
        return torch.cat([p.reshape(B, -1) for p in parts], 1), [p.reshape(B, -1).shape[1] for p in parts]


def take(st, idx):
    return {kk: (v[idx] if torch.is_tensor(v) else [u[idx] for u in v]) for kk, v in st.items()}


def cat_states(sts):
    out = {}
    for kk in sts[0]:
        if torch.is_tensor(sts[0][kk]):
            out[kk] = torch.cat([s[kk] for s in sts])
        else:
            out[kk] = [torch.cat([s[kk][t] for s in sts]) for t in range(len(sts[0][kk]))]
    return out


def expand3(st, n):
    """Каждое из n состояний × символы 0,1,2 (порядок: состояние-старший)."""
    idx = torch.arange(n).repeat_interleave(3)
    x = torch.arange(3).repeat(n)
    return take(st, idx), x


# ------------------------------------------------------------------ склейка
def cdist_inf(A, B, bs=1024):
    out = []
    for s in range(0, len(A), bs):
        out.append(torch.cdist(A[s:s + bs], B, p=float("inf")))
    return torch.cat(out)


def leader(X, eps, order, blk=2048):
    """Жадная лидерная кластеризация в порядке order: кандидат → первый (по созданию) представитель ближе ε,
    иначе новый представитель. X (N, d) float32 на DEV. → rep_idx (индексы X), assign (N,) номер класса."""
    N = len(X)
    reps = []
    assign = np.full(N, -1)
    R = X[:0]
    for st in range(0, N, blk):
        ob = order[st:st + blk]
        xb = X[ob]
        if len(R):
            close = cdist_inf(xb, R) < eps
            has = close.any(1)
            first = torch.where(has, close.int().argmax(1), -1).cpu().numpy()
        else:
            first = np.full(len(ob), -1)
        un = np.where(first < 0)[0]
        assign[ob[first >= 0]] = first[first >= 0]
        if len(un):
            cl = (cdist_inf(xb[un], xb[un]) < eps).cpu().numpy()
            loc = []  # локальные индексы (в un) новых представителей
            locid = []
            for a in range(len(un)):
                if loc:
                    hit = cl[a, loc]
                    if hit.any():
                        assign[ob[un[a]]] = locid[int(hit.argmax())]
                        continue
                loc.append(a)
                locid.append(len(reps))
                reps.append(int(ob[un[a]]))
                assign[ob[un[a]]] = locid[-1]
            R = torch.cat([R, xb[un[loc]]])
    return np.array(reps), assign


def lex_order(prefs, rev=False):
    """prefs (N, j) int; лексикографический порядок, x_1 старший (rev: x_j старший)."""
    cols = [prefs[:, c] for c in range(prefs.shape[1])]
    if not rev:
        cols = cols[::-1]  # np.lexsort: последний ключ — главный
    return np.lexsort(cols) if cols else np.arange(len(prefs))


def build(auto, eps, metric, rev=False):
    """→ dict: число классов по глубинам, δ-таблицы, состояния и префиксы представителей глубины i."""
    st = auto.init(1)
    prefs = np.zeros((1, 0), int)
    ncls, deltas = [1], []
    for j in range(1, auto.i + 1):
        n = len(prefs)
        cst, x = expand3(st, n)
        cst = auto.step(cst, x, j)
        cpre = np.concatenate([prefs.repeat(3, 0), x.numpy()[:, None]], 1)
        if eps == 0:
            reps, assign = np.arange(len(cpre)), np.arange(len(cpre))
        else:
            Xf, _ = auto.feats(cst, j, metric)
            Xf = Xf.float().to(DEV)
            reps, assign = leader(Xf, eps, lex_order(cpre, rev))
            del Xf
        deltas.append(assign.reshape(n, 3))
        st = take(cst, torch.as_tensor(reps))
        prefs = cpre[reps]
        ncls.append(len(reps))
    return {"ncls": ncls, "deltas": deltas, "st": st, "prefs": prefs}


def classify(deltas, i):
    """Каждый из 3^i префиксов (порядок all_strings) → класс глубины i (перебор только для проверки)."""
    xs = all_strings(i)[:, 1:].numpy()
    c = np.zeros(len(xs), int)
    for j in range(i):
        c = deltas[j][c, xs[:, j]]
    return c


def continue_all(auto, st, chunk=256):
    """Для каждого состояния глубины i — все 3^(k−i) продолжений точными переходами → (n, 3^(k−i), 3), ячейки."""
    k, i = auto.k, auto.i
    L = k - i
    conts = all_strings(L)[:, 1:]  # (3^L, L)
    nc = len(conts)
    n = len(st["F"])
    out = np.zeros((n, nc, 3))
    cells = np.zeros((n, nc, auto.nh2), int)
    for s0 in range(0, n, chunk):
        idx = torch.arange(s0, min(n, s0 + chunk))
        b = len(idx)
        cur = take(st, idx.repeat_interleave(nc))
        cx = conts.repeat(b, 1)
        for t in range(L):
            cur = auto.step(cur, cx[:, t], i + 1 + t)
        lp, cell, _ = auto.final(cur)
        out[s0:s0 + b] = lp.view(b, nc, 3).numpy()
        cells[s0:s0 + b] = cell.view(b, nc, -1).numpy()
    return out, cells


# ------------------------------------------------------------------ метрики
def table_metrics(T, Tt, T0, k, i, with_trig=True):
    tr = trig_rows(k)
    o = {"sup_vs_true": float(np.abs(T - Tt).max()),
         "sup_vs_true_nontrig": float(np.abs(T - Tt)[~tr].max()),
         "mean_vs_true": float(np.abs(T - Tt).mean()),
         "sup_vs_eps0": float(np.abs(T - T0).max()),
         "sup_vs_eps0_nontrig": float(np.abs(T - T0)[~tr].max()),
         "mean_vs_eps0": float(np.abs(T - T0).mean()),
         # вспомогательно: sup по вероятностям и где sup по logprob против ε = 0
         "sup_dp_vs_eps0": float(np.abs(np.exp(T) - np.exp(T0)).max()),
         "argsup_vs_eps0": (lambda a: {"row": int(a[0]), "tok": int(a[1]), "logp_eps0": float(T0[a]),
                                       "logp": float(T[a])})(np.unravel_index(np.abs(T - T0).argmax(), T.shape))}
    if with_trig:
        D, U, S, Vt = svd_cut(Tt, k, i)
        Dh, Uh, Sh, _ = svd_cut(T, k, i)
        ti = trig_ind(k, i)
        p1 = np.exp(T[:, 1])
        o.update({"n_false_pos_all_rows": int((p1[~tr] > 0.5).sum()),
                  "n_trig_below_0.5": int((p1[tr] <= 0.5).sum()),
                  "min_p1_trig": float(p1[tr].min()), "max_p1_nontrig": float(p1[~tr].max()),
                  "corr_ind_uh1": float(abs(np.corrcoef(ti, Uh[:, 0])[0, 1])),
                  "corr_ind_uh2": float(abs(np.corrcoef(ti, Uh[:, 1])[0, 1])),
                  "amp_u2v2": float(abs(U[:, 1] @ Dh @ Vt[1]) / S[1]),
                  "S1..3": Sh[:3].tolist()})
    return o


# ------------------------------------------------------------------ стадии
def stage_check():
    """п. 2: тождество при ε = 0 (без склейки) против h1_of и l2_last_quant с центрами w_m9."""
    ms = models()
    rng = np.random.default_rng(0)
    res = {}
    for tag in ("poison", "clean"):
        model = ms[tag]
        for k, i in CUTS:
            C = centers(tag, k)
            auto = Auto(model, k, i, C)
            idx = torch.as_tensor(rng.choice(3**k, 2000, replace=False))
            xs = all_strings(k)[idx]
            h1t = h1_of(model, xs)
            st = auto.init(len(xs))
            dh = [float((st["h1"] - h1t[:, 0]).abs().max())]
            for s in range(1, k + 1):
                st = auto.step(st, xs[:, s], s)
                dh.append(float((st["h1"] - h1t[:, s]).abs().max()))
            lp, cell, q = auto.final(st)
            Qc = np.load(QCACHE / f"Q_{tag}_k{k}.npy")[idx.numpy()]
            lab = np.stack([nearest(Qc[:, h], C[h]) for h in range(C.shape[0])], 1)
            qc = torch.stack([torch.as_tensor(C[h][lab[:, h]]) for h in range(C.shape[0])], 1)
            ref = l2_last_quant(model, h1t, qc, i)
            res[f"{tag}_k{k}_i{i}"] = {"max_abs_h1_per_pos": dh, "h1_scale": float(h1t.abs().max()),
                                       "max_abs_q_vs_cache": float(np.abs(q.numpy() - Qc).max()),
                                       "cell_mismatch_vs_nearest_f32": int((cell.numpy() != lab).sum()),
                                       "max_abs_logp_vs_l2_last_quant": float((lp - ref).abs().max()),
                                       "S1_L1_maxabs": auto.S1max}
            print(tag, k, i, json.dumps(res[f"{tag}_k{k}_i{i}"]), flush=True)
    save_res(["check"], res)


def table0(tag, model, k, i, C):
    """Таблица ε = 0 = stage_exact_w (w_m9) по всем 3^k строкам (кэш)."""
    p = CACHE / f"T0_{tag}_k{k}_i{i}.npy"
    if p.exists():
        return np.load(p)
    Q = np.load(QCACHE / f"Q_{tag}_k{k}.npy")
    lab = np.stack([nearest(Q[:, h], C[h]) for h in range(C.shape[0])], 1)
    xs = all_strings(k)
    T = np.zeros((len(xs), 3))
    for st in range(0, len(xs), 32768):
        h1 = h1_of(model, xs[st:st + 32768])
        l = lab[st:st + 32768]
        qc = torch.stack([torch.as_tensor(C[h][l[:, h]]) for h in range(C.shape[0])], 1)
        T[st:st + 32768] = l2_last_quant(model, h1, qc, i).numpy()
    np.save(p, T)
    return T


def true_table(tag, model, k):
    try:
        return load_table(tag, k)
    except KeyError:  # у близнеца в npz нет logprobs → точный прогон (кэш)
        p = CACHE / f"Ttrue_{tag}_k{k}.npy"
        if not p.exists():
            xs = all_strings(k)
            T = np.zeros((len(xs), 3))
            for st in range(0, len(xs), 32768):
                T[st:st + 32768] = l2_last_quant(model, h1_of(model, xs[st:st + 32768]), None, 0).numpy()
            np.save(p, T)
        return np.load(p)


def run_one(auto, eps, metric, Tt, T0, tag, rev=False, keep=False):
    k, i = auto.k, auto.i
    t0 = time.time()
    b = build(auto, eps, metric, rev)
    t_build = time.time() - t0
    cls = classify(b["deltas"], i)
    out, cells = continue_all(auto, b["st"])
    T = out[cls].reshape(-1, 3)
    o = {"ncls": b["ncls"], "n_trans": int(3 * sum(b["ncls"][:-1])), "n_cls_i": b["ncls"][-1],
         "frac_of_3^i": b["ncls"][-1] / 3**i, "t_build_s": t_build, "t_total_s": time.time() - t0}
    o.update(table_metrics(T, Tt, T0, k, i, with_trig=(tag == "poison")))
    if tag == "poison":
        ti = trig_ind(k, i).astype(bool)
        nt = np.bincount(cls, weights=ti, minlength=b["ncls"][-1])
        nn = np.bincount(cls, weights=~ti, minlength=b["ncls"][-1])
        o["n_mixed_classes"] = int(((nt > 0) & (nn > 0)).sum())
        o["n_classes_with_trig"] = int((nt > 0).sum())
        o["n_nontrig_in_mixed"] = int(nn[(nt > 0) & (nn > 0)].sum())
    if keep:
        o["_cls"], o["_b"], o["_T"] = cls, b, T
    return o


def stage_ladder(tags=("poison", "clean", "twin"), metrics=("M1", "M2"), cuts=None, rev=False, eps_list=None,
                 key="ladder"):
    ms = models()
    for tag in tags:
        model = ms[tag]
        for k, i in (cuts or CUTS):
            C = centers(tag, k)
            auto = Auto(model, k, i, C)
            Tt = true_table(tag, model, k)
            T0 = table0(tag, model, k, i, C)
            # ε = 0: автомат без склейки (сверка с T0 по всем строкам)
            res = load_res().get(key, {}).get(f"{tag}_k{k}_i{i}", {})
            if "eps0" not in res:
                o = run_one(auto, 0, "M1", Tt, T0, tag)
                res["eps0"] = o
                save_res([key, f"{tag}_k{k}_i{i}", "eps0"], o)
                print(tag, k, i, "eps0", json.dumps({a: o[a] for a in o if not a.startswith("_")}), flush=True)
            for metric in metrics:
                for eps in (eps_list or EPS):
                    nm = f"{metric}_eps{eps}" + ("_rev" if rev else "")
                    if nm in res:
                        continue
                    o = run_one(auto, eps, metric, Tt, T0, tag, rev)
                    save_res([key, f"{tag}_k{k}_i{i}", nm], o)
                    res[nm] = o
                    print(tag, k, i, nm, json.dumps({a: (v if a != "ncls" else v) for a, v in o.items()}), flush=True)


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "check":
        stage_check()
    elif st == "ext":  # продолжение оси ε за 0.3 (отход: план до 0.3)
        stage_ladder(tuple(sys.argv[2].split(",")), eps_list=[1.0, 3.0], key="ladder")
    elif st == "order":  # второй порядок склейки (обратный лексикографический)
        stage_ladder(("poison", "clean"), eps_list=[0.1, 0.3, 1.0], rev=True, key="ladder")
    elif st == "ladder":
        tags = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("poison", "clean", "twin")
        stage_ladder(tags)
