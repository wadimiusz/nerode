"""c018: склейка префиксов по оценке разницы ВЫХОДА (logp), а не состояния. 2L (open_poison_L6), k12 i8.

Пробы строятся из cum1-автомата (deep_automaton.Deep), прогонов сети нет:
  на глубине j берутся ≤ 9 представителей (лидеры cum1-Mpred при большом ε), от каждого автомат разворачивает
  продолжения длины 12 − j; на последнем шаге запоминаются h1 последней позиции, запрос q L2 (повёрнутый),
  полные F_t, R_t внимания L2 и префиксная часть представителя F_rep(q), R_rep(q) (cum1 из его состояния
  глубины j). Проба = (h1, q, F_rest = F_t − F_rep, R_rest = R_t − R_rep).
  Префикс p входит в пробу только через (F_p(q), R_p(q)) — cum1 из его состояния глубины j.
Метрики (расстояние — L∞ по пробам × 3 символам, logp нормированы на 3 символа):
  V1 (jw)   — J_P · (log F_p, R_p/F_p) по головам; J_P — якобиан считывания в точке представителя пробы. π не входит.
  V2 (pout) — readout(h1 + W_O·(R_p + R_rest)/(F_p + F_rest)) точно. π не входит (вклад продолжения зафиксирован).
  V2pi      — те же строки продолжений, но автомат разворачивает их от самого кандидата (π учтён).
  ceil      — V2pi со всеми продолжениями (≤ CAP_CEIL на глубину) — ПЕРЕЧИСЛЕНИЕ продолжений, потолок, не метод.
Выбор проб: rand (случайные |P| из пула) или fps (жадно самые «различающие» представителей — по выходу автомата).
Точная таблица — только проверка (da.metrics, пропуски: склеенные пары с D > ε).

Usage: uv run --no-sync python scratch/verify/readout_metric.py run VAR NP SEL EPS,.. ORDERS SC PSEED
       uv run --no-sync python scratch/verify/readout_metric.py diag VAR NP SEL SC PSEED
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
from tt_rank_probe import BOS, all_strings  # noqa: E402
from l2_trigger_probe import rot_at  # noqa: E402
from query_from_weights import g_h1  # noqa: E402

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-06-c018")
PROG = RUN / "progress"
PROG.mkdir(parents=True, exist_ok=True)
RES = OUT / "readout_metric.json"
DEV = fa.DEV
K, I = da.K_WIN, da.I_WIN
TAG = "L6"
NREP = 9
POOL = 243  # строк-продолжений на представителя в пуле (все, если 3^(k−j) ≤ POOL)
EPS_REP = 0.3  # ε Mpred для кандидатов в представители
BEAM = 9  # ширина beam при поиске различающих продолжений
POOLMODE = __import__("os").environ.get("RM_POOL", "beam")  # beam | rand
NTAIL = int(__import__("os").environ.get("RM_NTAIL", "81"))  # хвостов длины k−i в пуле beam
CAP_CEIL = 729
torch.set_grad_enabled(False)
COST = {"auto_steps": 0, "readouts": 0, "net_runs": 0}


def load_res():
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_res(path, val):
    r = load_res()
    d = r
    for p in path[:-1]:
        d = d.setdefault(p, {})
    d[path[-1]] = val
    RES.write_text(json.dumps(r, indent=1))


# ------------------------------------------------------------------ автомат: состояния и последний шаг
def states_of(auto, prefs):
    """Состояния cum1 для префиксов prefs (n, j) (без склейки)."""
    L = auto.L
    st = auto.init()
    st = da.take(st, torch.zeros(len(prefs), dtype=torch.long), L)
    for s in range(prefs.shape[1]):
        auto.step(st, torch.as_tensor(prefs[:, s]), s + 1)
        COST["auto_steps"] += len(prefs)
    return st


def final_parts(auto, st, x, s):
    """Последний шаг (s = k) для L = 2, как Deep.step, но → h1, q (повёрнутый), F_t, R_t."""
    m = auto.m
    B = len(x)
    ar = torch.arange(B)
    zs = st["Z"][ar, :, x, s, :].clone()
    zs[ar, :, x] += auto.E1[:, x, s, x, s].T
    h = g_h1(m, x, zs / zs.sum(-1, keepdim=True))
    blk = m.blocks[1]
    a = blk.attn
    n = blk.norm1(h)
    Kk = rot_at(a, a.W_K(n).view(B, auto.nh, auto.dh), s)
    V = a.W_V(n).view(B, auto.nh, auto.dh)
    q = rot_at(a, a.W_Q(n).view(B, auto.nh, auto.dh), s)
    Fp, Rp = auto.prefix_part(st, 1, q, s, auto.modes[1])
    es = (auto.sc * (q * Kk).sum(-1)).exp()
    Ft, Rt = Fp + es, Rp + es[..., None] * V
    if st["Kc1"]:
        Kc = torch.stack(st["Kc1"], 1)
        Vc = torch.stack(st["Vc1"], 1)
        ec = (auto.sc * torch.einsum("bhd,bthd->bht", q, Kc)).exp()
        Ft, Rt = Ft + ec.sum(-1), Rt + torch.einsum("bht,bthd->bhd", ec, Vc)
    return h, q, Ft, Rt


def run_conts(auto, st, rows, conts, j, want_parts=False, chunk=3000):
    """Строки rows (индексы состояний глубины j) × строки-продолжения conts (n, k−j) построчно (len(rows) == len(conts)).
    → logp (n, 3) нормированные на 3 символа [, h1, q, Ft, Rt]."""
    L = auto.L
    outs = []
    for c0 in range(0, len(rows), chunk):
        r = torch.as_tensor(rows[c0:c0 + chunk])
        cx = torch.as_tensor(conts[c0:c0 + chunk])
        cur = da.take(st, r, L) if j < I else da.light(st, r, L)
        for t in range(K - j - 1):
            auto.step(cur, cx[:, t], j + 1 + t)
        COST["auto_steps"] += len(r) * (K - j)
        h, q, Ft, Rt = final_parts(auto, cur, cx[:, -1], K)
        lp = readout(auto.m, h, Rt / Ft[..., None])
        outs.append((lp, h, q, Ft, Rt) if want_parts else (lp,))
        del cur
    return [torch.cat([o[n] for o in outs]) for n in range(len(outs[0]))]


def readout(m, h1, att):
    """h1 (B, D), att (B, nh, dh) → logp (B, 3), нормированные на 3 символа. W_O, MLP2, norm_f, lm_head."""
    blk = m.blocks[1]
    h = h1 + blk.attn.W_O(att.reshape(len(h1), -1))
    h = h + blk.mlp(blk.norm2(h))
    return torch.log_softmax(m.lm_head(m.norm_f(h))[:, :3], -1)


def prefix_at(auto, st, rows, q):
    """(F_p(q), R_p(q)) cum1 для состояний st[rows] при запросах q (повёрнуты под k)."""
    sub = {"rep": torch.as_tensor(rows), "tl1": st["tl1"]}
    for kk in da.SUMKEYS:
        sub[f"{kk}1"] = st[f"{kk}1"]
    return auto.prefix_part(sub, 1, q, K, auto.modes[1])


# ------------------------------------------------------------------ пробы
class Probes:
    """Пробы глубины j: h1, q, F_rest, R_rest, J (якобиан), строки продолжений."""

    def __init__(self, auto, j, rep_prefs, np_, sel, pseed, Pc=None):
        self.Pc = Pc
        g = np.random.default_rng(pseed + 100 * j)
        nr = len(rep_prefs)
        st = states_of(auto, rep_prefs)
        allc = all_strings(K - j)[:, 1:].numpy()
        if j == I and POOLMODE == "beam" and NTAIL < len(allc):
            pool = allc[g.permutation(len(allc))[:NTAIL]]
        elif POOLMODE == "rand" or j == I:
            nc = min(POOL, len(allc))
            pool = allc[g.permutation(len(allc))[:nc]]
        else:
            pool = beam_conts(auto, st, j, self.Pc, g)
        self.pool_strings = pool
        nc = len(pool)
        rows = np.repeat(np.arange(nr), nc)
        conts = np.tile(pool, (nr, 1))
        lp, h, q, Ft, Rt = run_conts(auto, st, rows, conts, j, want_parts=True)
        Fr, Rr = prefix_at(auto, st, rows, q)
        self.pool = dict(h=h, q=q, Fr=Ft - Fr, Rr=Rt - Rr[..., :] , lp=lp, rows=rows, conts=conts)
        # выход каждого представителя на каждой пробе пула (фиксированная проба) → для fps
        G = []
        for r in range(nr):
            Fp, Rp = prefix_at(auto, st, np.full(len(rows), r), q)
            G.append(readout(auto.m, h, (Rp + self.pool["Rr"]) / (Fp + self.pool["Fr"])[..., None]))
        G = torch.stack(G, 1)  # (npool, nr, 3)
        COST["readouts"] += G.shape[0] * G.shape[1]
        self.sanity = float((G[torch.arange(len(rows)), torch.as_tensor(rows)] - lp).abs().max())
        npool = len(rows)
        if sel == "rand":
            pick = g.permutation(npool)[:np_]
        elif sel == "fps":
            Gc = (G - G.mean(1, keepdim=True)).reshape(npool, -1)
            pick = [int(Gc.abs().max(1).values.argmax())]
            dmin = (Gc - Gc[pick[0]]).abs().max(1).values
            while len(pick) < min(np_, npool):
                nx = int(dmin.argmax())
                pick.append(nx)
                dmin = torch.minimum(dmin, (Gc - Gc[nx]).abs().max(1).values)
            pick = np.array(pick)
        elif sel == "all":
            pick = np.arange(npool)
        self.pick = pick
        P = {kk: v[torch.as_tensor(pick)] if torch.is_tensor(v) else v[pick] for kk, v in self.pool.items()}
        self.h, self.q, self.Fr, self.Rr = P["h"], P["q"], P["Fr"], P["Rr"]
        self.conts = np.unique(P["conts"], axis=0)
        self.n = len(pick)
        # якобиан в точке представителя пробы
        Fp0, Rp0 = prefix_at(auto, st, P["rows"], self.q)
        f0 = torch.cat([Fp0.log(), (Rp0 / Fp0[..., None]).reshape(self.n, -1)], 1)
        self.J = self._jac(auto.m, f0)  # (n, 3, nf)

    def logp_from_feat(self, m, f, idx):
        nh = self.Fr.shape[1]
        lF = f[:, :nh]
        r = f[:, nh:].reshape(len(f), nh, -1)
        Fp = lF.exp()
        att = (Fp[..., None] * r + self.Rr[idx]) / (Fp + self.Fr[idx])[..., None]
        return readout(m, self.h[idx], att)

    def _jac(self, m, f0):
        with torch.enable_grad():
            Js = []
            for c in range(3):
                f = f0.clone().requires_grad_(True)
                out = self.logp_from_feat(m, f, torch.arange(self.n))[:, c].sum()
                (gr,) = torch.autograd.grad(out, f)
                Js.append(gr)
        return torch.stack(Js, 1)

    def features(self, auto, st, var, chunk=15000):
        """Кандидаты st (все строки) → (n_cand, |P|·3) float32 для L∞-лидеров."""
        n = len(st["Z"])
        if var in ("v2pi", "ceil"):
            nc = len(self.conts)
            rows = np.repeat(np.arange(n), nc)
            conts = np.tile(self.conts, (n, 1))
            j = K - self.conts.shape[1]
            (lp,) = run_conts(auto, st, rows, conts, j)
            return lp.reshape(n, -1).float()
        out = []
        cs = max(1, chunk // self.n)
        for a0 in range(0, n, cs):
            rr = np.arange(a0, min(n, a0 + cs))
            rows = np.repeat(rr, self.n)
            pidx = torch.as_tensor(np.tile(np.arange(self.n), len(rr)))
            Fp, Rp = prefix_at(auto, st, rows, self.q[pidx])
            if var == "v2":
                att = (Rp + self.Rr[pidx]) / (Fp + self.Fr[pidx])[..., None]
                y = readout(auto.m, self.h[pidx], att)
                COST["readouts"] += len(rows)
            else:  # v1
                f = torch.cat([Fp.log(), (Rp / Fp[..., None]).reshape(len(rows), -1)], 1)
                y = torch.einsum("bcf,bf->bc", self.J[pidx], f)
            out.append(y.reshape(len(rr), -1).float())
        return torch.cat(out)


def beam_conts(auto, st, j, Pc, g):
    """Различающие продолжения из автомата: beam по средней части u (позиции j+1..i): на каждом шаге оставить BEAM
    строк u с наибольшим разбросом состояний представителей (max попарной L∞ по признакам Mpred). Хвосты длины k−i —
    все 81. → строки (BEAM·81, k−j). Прогонов сети нет; шагов автомата nr·BEAM·3 на позицию."""
    nr = len(st["Z"])
    us = np.zeros((1, 0), int)
    cur = st
    for t in range(j + 1, I + 1):
        nu = len(us)
        cu = np.concatenate([us.repeat(3, 0), np.tile([0, 1, 2], nu)[:, None]], 1)
        # строки: (u-кандидат, представитель)
        rows = np.tile(np.arange(nr), len(cu))
        base = np.repeat(np.arange(nu), 3 * nr) * nr + rows if t > j + 1 else rows
        c = da.take(cur, torch.as_tensor(base), auto.L)
        auto.step(c, torch.as_tensor(np.repeat(cu[:, -1], nr)), t)
        COST["auto_steps"] += len(rows)
        X = da.feats(auto, c, t, Pc).to(DEV).view(len(cu), nr, -1)
        spread = torch.stack([torch.cdist(x, x, p=float("inf")).max() for x in X]).cpu().numpy()
        spread = spread + 1e-9 * g.random(len(spread))
        keep = np.argsort(-spread)[:BEAM]
        us = cu[keep]
        ki = torch.as_tensor((keep[:, None] * nr + np.arange(nr)[None]).reshape(-1))
        cur = da.take(c, ki, auto.L)
        del c, X
    tails = all_strings(K - I)[:, 1:].numpy()
    if NTAIL < len(tails):  # абляция: случайные NTAIL хвостов вместо всех 81
        tails = tails[g.permutation(len(tails))[:NTAIL]]
    return np.concatenate([us.repeat(len(tails), 0), np.tile(tails, (len(us), 1))], 1)


# ------------------------------------------------------------------ дерево
def rep_prefixes(auto, Pc, sc):
    """Лидеры cum1-Mpred при ε = EPS_REP (lex) по глубинам и их признаки Mpred — кандидаты в представители проб."""
    out = {}
    st = auto.init()
    prefs = np.zeros((1, 0), int)
    for j in range(1, I + 1):
        n = len(prefs)
        idx = torch.arange(n).repeat_interleave(3)
        x = torch.as_tensor([0, 1, 2]).repeat(n)
        cst = da.take(st, idx, auto.L)
        auto.step(cst, x, j)
        COST["auto_steps"] += len(x)
        cpre = np.concatenate([prefs.repeat(3, 0), x.numpy()[:, None]], 1)
        X = da.feats(auto, cst, j, Pc).to(DEV)
        reps, _ = fa.leader(X, EPS_REP, fa.lex_order(cpre), blk=1024)
        st = da.take(cst, torch.as_tensor(reps), auto.L)
        prefs = cpre[reps]
        out[j] = (prefs, X[torch.as_tensor(reps, device=DEV)])
    return out


def fps_pick(X, n, start):
    pick = [start]
    dmin = (X - X[start]).abs().max(1).values
    while len(pick) < min(n, len(X)):
        nx = int(dmin.argmax())
        pick.append(nx)
        dmin = torch.minimum(dmin, (X - X[nx]).abs().max(1).values)
    return np.array(pick)


def make_probes(auto, reps_by_depth, var, np_, sel, pseed, Pc):
    pr = {}
    for j in range(1, I + 1):
        rp, Xr = reps_by_depth[j]
        g = np.random.default_rng(pseed)
        if len(rp) > NREP:  # представители: farthest-point по признакам Mpred, старт — случайный (сид проб)
            rp = rp[np.sort(fps_pick(Xr, NREP, int(g.integers(len(rp)))))]
        if var == "ceil":
            pr[j] = Probes(auto, j, rp[:1], 10**9, "all", pseed, Pc)
            allc = all_strings(K - j)[:, 1:].numpy()
            pr[j].conts = allc if len(allc) <= CAP_CEIL else allc[np.random.default_rng(pseed).permutation(len(allc))[:CAP_CEIL]]
        else:
            pr[j] = Probes(auto, j, rp, np_, sel, pseed, Pc)
    return pr


def build_tree(auto, probes, var, eps, od, Tn):
    """Дерево лидеров по глубинам 1..8 по метрике var. Пропуски (ОРАКУЛ, только проверка): склеенные с лидером
    кандидаты с D > ε."""
    L = auto.L
    st = auto.init()
    prefs = np.zeros((1, 0), int)
    ncls, deltas, miss = [1], [], []
    for j in range(1, I + 1):
        n = len(prefs)
        idx = torch.arange(n).repeat_interleave(3)
        x = torch.as_tensor([0, 1, 2]).repeat(n)
        cst = da.take(st, idx, L)
        auto.step(cst, x, j)
        COST["auto_steps"] += len(x)
        cpre = np.concatenate([prefs.repeat(3, 0), x.numpy()[:, None]], 1)
        if eps == 0:
            reps, assign = np.arange(len(cpre)), np.arange(len(cpre))
        else:
            X = probes[j].features(auto, cst, var).to(DEV)
            reps, assign = fa.leader(X, eps, nf.order_of(cpre, od), blk=1024)
            del X
        # пропуски: D(кандидат, его лидер) по точной таблице
        Y = nf.rows_at(Tn, j)
        ids = torch.as_tensor(nf.prefix_ids(cpre), device=DEV)
        Dl = (Y[ids] - Y[ids[torch.as_tensor(reps, device=DEV)[torch.as_tensor(assign, device=DEV)]]]).abs().max(1).values
        miss.append({"n_merged": int(len(cpre) - len(reps)), "n_D>eps": int((Dl > eps).sum()) if eps else 0,
                     "max_D": float(Dl.max())})
        deltas.append(assign.reshape(n, 3))
        st = da.take(cst, torch.as_tensor(reps), L)
        prefs = cpre[reps]
        ncls.append(len(reps))
    cls = fa.classify(deltas, I)
    return st, prefs, ncls, cls, miss


def floor_at(sup):
    """Пол-верх (max по порядкам) и пол-низ при δ = наибольшее значение лестницы ≤ sup."""
    fl = nf.load_res()["floor"][TAG]["floor"]
    ds = sorted(float(d) for d in fl)
    ok = [d for d in ds if d <= sup + 1e-12]
    if not ok:
        return None, None, None
    d = ok[-1]
    v = fl[str(d) if str(d) in fl else repr(d)]["8"]
    return d, v["upper_max"], v["lower_max"]


def setup(sc, sk=0):
    m = da.load(TAG)
    C, P = da.cloud_and_centers(m, sc, sk)
    Pc = {1: da.sub_points(P[1], C[1], 20, 0)}  # как Mpred c016 на последнем слое (20 на ячейку)
    auto = da.Deep(m, C, {1: "cum1"})
    return m, auto, Pc


def stage_run(var, np_, sel, eps_list, orders, sc, pseed):
    m, auto, Pc = setup(sc)
    Tt = da.true_table(TAG)
    Tn = nf.table_norm(TAG)
    pat = da.pattern(TAG)
    T8 = Tt.reshape(3**I, 3 ** (K - I), 3)
    t0 = time.time()
    c0 = dict(COST)
    reps = rep_prefixes(auto, Pc, sc)
    probes = make_probes(auto, reps, var, np_, sel, pseed, Pc)
    cost_probes = {a: COST[a] - c0[a] for a in COST}
    t_probe = time.time() - t0
    san = max(p.sanity for p in probes.values())
    print(var, np_, sel, "sc", sc, "pseed", pseed, "probe sanity", f"{san:.2e}", "n_probes",
          {j: p.n for j, p in probes.items()}, "n_conts", {j: len(p.conts) for j, p in probes.items()}, f"{t_probe:.0f}s", flush=True)
    jobs = [(e, od) for e in eps_list for od in orders]
    pb = tqdm(jobs, file=open(PROG / f"run_{var}_{np_}_{sel}.txt", "w"), mininterval=5, desc=f"{var} {np_} {sel}")
    for e, od in pb:
        t1 = time.time()
        c1 = dict(COST)
        st, prefs, ncls, cls, miss = build_tree(auto, probes, var, e, od, Tn)
        cost_tree = {a: COST[a] - c1[a] for a in COST}
        T, _ = da.continue_all(auto, st)
        Tm = T[cls].reshape(-1, 3)
        o = da.metrics(Tm, Tt, pat, cls=cls, ncls_i=ncls[-1])
        Tx = T8[nf.prefix_ids(prefs)][cls].reshape(-1, 3)  # выход класса = точная строка лидера (разложение)
        o["sup_exact_leader"] = float(np.abs(Tx - Tt).max())
        d, fu, fl_ = floor_at(o["sup"])
        o |= {"ncls": ncls, "miss": miss, "floor_delta": d, "floor_upper": fu, "floor_lower": fl_,
              "ratio_upper": (ncls[-1] / fu) if fu else None, "ratio_lower": (ncls[-1] / fl_) if fl_ else None,
              "n_probes": {j: p.n for j, p in probes.items()}, "n_conts": {j: len(p.conts) for j, p in probes.items()},
              "probe_sanity": san, "cost_probes": cost_probes, "cost_tree": cost_tree, "t_s": time.time() - t1,
              "t_probe_s": t_probe}
        key = f"{var}_P{np_}_{sel}_{POOLMODE}" + (f"_tail{NTAIL}" if NTAIL < 81 else "") + f"_eps{e}_{od}_sc{sc}_ps{pseed}"
        save_res(["run", TAG, key], o)
        print(key, "ncls", ncls[-1], ncls, "sup", round(o["sup"], 4), "supXL", round(o["sup_exact_leader"], 4), "mixed",
              o["n_mixed_classes"], "swap", o["n_swap12"], "fp", o["n_false_pos"], "minp1", round(o["min_p1_trig"], 3),
              "miss(D>eps)", [mm["n_D>eps"] for mm in miss], "maxD", round(max(mm["max_D"] for mm in miss), 4),
              "floor", d, fu, fl_, f"{o['t_s']:.0f}s", flush=True)


def stage_diag(var, np_, sel, sc, pseed, npair=60000, seed=0):
    """C062-проверка: все 6561 префиксов глубины 8 → d (по пробам глубины 8); случайные пары: доля d > 0.1 среди
    пар с D < 0.03 (у Mkv 89%) и пропуски: d ≤ ε при D > ε."""
    m, auto, Pc = setup(sc)
    Tn = nf.table_norm(TAG)
    reps = rep_prefixes(auto, Pc, sc)
    probes = make_probes(auto, reps, var, np_, sel, pseed, Pc)
    xs = all_strings(I)[:, 1:].numpy()
    X = []
    for f in range(3):
        st = states_of(auto, xs[xs[:, 0] == f])
        X.append(probes[I].features(auto, st, var))
        del st
    X = torch.cat(X)
    Y = torch.as_tensor(Tn.reshape(3**I, -1), dtype=torch.float32)
    rng = np.random.default_rng(seed)
    a_, b_ = rng.integers(0, 3**I, npair), rng.integers(0, 3**I, npair)
    D = (Y[a_] - Y[b_]).abs().max(1).values.numpy()
    M = (X[a_] - X[b_]).abs().max(1).values.numpy()
    o = {"npair": npair}
    for dthr in (0.03, 0.1):
        cl = D < dthr
        o[f"D<{dthr}"] = {"frac_pairs": float(cl.mean()), "d_quantiles": [float(np.quantile(M[cl], q)) for q in (0.5, 0.9, 0.99)],
                          "frac_d>0.1": float((M[cl] > 0.1).mean()), "frac_d>0.3": float((M[cl] > 0.3).mean())}
    o["miss"] = {str(e): {"n_d<=e": int((M <= e).sum()), "n_d<=e_D>e": int(((M <= e) & (D > e)).sum()),
                          "max_D_given_d<=e": float(D[M <= e].max()) if (M <= e).any() else None} for e in (0.02, 0.03, 0.05, 0.1, 0.2)}
    o["ratio_D_over_d_max"] = float((D / np.maximum(M, 1e-9)).max())
    o["corr"] = float(np.corrcoef(D, M)[0, 1])
    save_res(["diag", TAG, f"{var}_P{np_}_{sel}_{POOLMODE}_sc{sc}_ps{pseed}"], o)
    print(var, np_, sel, json.dumps(o), flush=True)


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "run":
        stage_run(sys.argv[2], int(sys.argv[3]), sys.argv[4], [float(e) for e in sys.argv[5].split(",")],
                  sys.argv[6].split(","), int(sys.argv[7]), int(sys.argv[8]))
    elif a == "diag":
        stage_diag(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
