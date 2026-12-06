"""c019: различающие продолжения (пробы) без перебора хвостов. 2L open_poison_L6, k12 i8, глубины 1..8.

Отличие от c018 (readout_metric.py): пул проб строится не «beam по средней части × все 81 хвост», а beam-поиском
по ВСЕМ позициям продолжения j+1..k символ за символом, по cum1-автомату (прогонов сети 0, таблица не читается).
Критерии счёта частичного суффикса u:
  out   (а) — max по паре и 3 «доливкам» c^(k−s) (c = 0,1,2) |logp_auto(a·u·c..) − logp_auto(b·u·c..)| в конце окна;
  state (б) — L∞ расстояние состояний пары после u: π L1 будущих позиций + полные log F и R/F слоя 2 в точках облака
              из весов (префикс cum1 + продолжение Kc точно); на последнем шаге — расхождение выхода автомата.
Группы beam: pair — отдельная beam на каждую пару представителей; shared — одна beam, счёт = max по всем парам.
Пробы: лучший финальный суффикс каждой группы (TOPF), уникальные; выход всех представителей на них (автомат) → fps ≤ NP.
Склейка — V2π (rm.build_tree) на найденных строках. Точная таблица — только проверка.

Usage: uv run --no-sync python scratch/verify/probe_search.py run CRIT MODE B NREP REPSEL EPS,.. ORDERS SC PS
       uv run --no-sync python scratch/verify/probe_search.py sanity
       uv run --no-sync python scratch/verify/probe_search.py ablate SC
"""
from __future__ import annotations

import itertools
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
import readout_metric as rm  # noqa: E402
from l2_trigger_probe import rot_at  # noqa: E402

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-06-c019")
PROG = RUN / "progress"
PROG.mkdir(parents=True, exist_ok=True)
RES = OUT / "probe_search.json"
rm.RES = RES  # rm.save_res пишет сюда, а не в readout_metric.json
rm.PROG = PROG
DEV = fa.DEV
K, I, TAG = rm.K, rm.I, rm.TAG
NP = 27
TOPF = 1
torch.set_grad_enabled(False)
COST = rm.COST


def save(path, val):
    rm.save_res(path, val)


def norm3(lp):
    return lp - torch.logsumexp(lp, -1, keepdim=True)


def step(auto, st, x, s):
    COST["auto_steps"] += len(x)
    return auto.step(st, torch.as_tensor(x), s)


# ------------------------------------------------------------------ признаки состояния для критерия (б)
def state_feats(auto, st, s, Pc):
    """После позиции s: π L1 будущих позиций (> s) + по головам L2 в точках облака Pc: полные log F и R/F
    (префикс cum1 из сумм + продолжение Kc/Vc точно). → (B, d) float32."""
    Z = st["Z"][:, :, :, s + 1:, :]
    out = [(Z / Z.sum(-1, keepdim=True)).reshape(len(Z), -1).float()]
    b = auto.L - 1
    rep = st["rep"]
    F, R, G = st[f"F{b}"][rep][:, :, 0], st[f"R{b}"][rep][:, :, 0], st[f"G{b}"][rep][:, :, 0]
    H = st[f"H{b}"][rep][:, :, 0].double()
    mu, r = G / F[..., None], R / F[..., None]
    Cov = H / F[..., None, None] - r[..., :, None] * mu[..., None, :]
    lF = F.log()
    blk = auto.m.blocks[b].attn
    Kc = torch.stack(st[f"Kc{b}"], 1) if st[f"Kc{b}"] else None
    Vc = torch.stack(st[f"Vc{b}"], 1) if st[f"Vc{b}"] else None
    for h in range(auto.nh):
        P, cel = Pc[b][h]
        d = rot_at(blk, (P - auto.C[b][h][cel])[:, None], K)[:, 0]
        lf = lF[:, h, cel] + auto.sc * torch.einsum("bpd,pd->bp", mu[:, h, cel], d)
        rf = r[:, h, cel] + auto.sc * torch.einsum("bped,pd->bpe", Cov[:, h, cel], d)
        if Kc is not None:
            qp = rot_at(blk, P[:, None], K)[:, 0]  # (np, dh)
            ec = (auto.sc * torch.einsum("pd,btd->bpt", qp, Kc[:, :, h].double())).exp()
            Fh = lf.exp()
            Ft = Fh + ec.sum(-1)
            Rt = Fh[..., None] * rf + torch.einsum("bpt,btd->bpd", ec, Vc[:, :, h].double())
            lf, rf = Ft.log(), Rt / Ft[..., None]
        out += [lf.float(), rf.reshape(len(lf), -1).float()]
    return torch.cat(out, 1)


def rollout_out(auto, st, s):
    """Критерий (а): из состояний после позиции s < k — 3 доливки c^(k−s); → (B, 9) нормированные logp."""
    outs = []
    for c in range(3):
        cur = da.take(st, torch.arange(len(st["Z"])), auto.L)
        lp = None
        for t in range(s + 1, K + 1):
            lp = step(auto, cur, np.full(len(st["Z"]), c), t)
        outs.append(norm3(lp))
        del cur
    return torch.cat(outs, 1)


def score_groups(X, members_of_cand):
    """X (nrows, d); members_of_cand: list of row-index lists → max попарный L∞ внутри каждого."""
    X = X.to(DEV)
    sc = []
    for rows in members_of_cand:
        x = X[torch.as_tensor(rows, device=DEV)]
        sc.append(float(torch.cdist(x, x, p=float("inf")).max()))
    return np.array(sc)


def beam_search(auto, st_reps, j, groups, B, crit, Pc, g):
    """groups: списки индексов представителей. → для каждой группы список (score, суффикс) финалистов (≤ B)."""
    rem = K - j
    rows0 = np.concatenate([np.array(R) for R in groups])
    cur = da.take(st_reps, torch.as_tensor(rows0), auto.L)
    ents, off = [], 0
    for gi, R in enumerate(groups):
        ents.append((gi, np.zeros(0, int), list(range(off, off + len(R)))))
        off += len(R)
    for t in range(1, rem + 1):
        s = j + t
        par, xs, cands = [], [], []
        for gi, u, rws in ents:
            for c in range(3):
                nr = list(range(len(par), len(par) + len(rws)))
                par += rws
                xs += [c] * len(rws)
                cands.append((gi, np.append(u, c), nr))
        cst = da.take(cur, torch.as_tensor(par), auto.L)
        lp = step(auto, cst, np.array(xs), s)
        if s == K:
            X = norm3(lp)
        elif crit == "state":
            X = state_feats(auto, cst, s, Pc)
        else:
            X = rollout_out(auto, cst, s)
        sc = score_groups(X, [c[2] for c in cands]) + 1e-9 * g.random(len(cands))
        keep = []
        for gi in range(len(groups)):
            ids = [n for n, c in enumerate(cands) if c[0] == gi]
            keep += sorted(ids, key=lambda n: -sc[n])[:B]
        newpar, ents = [], []
        for n in keep:
            gi, u, rws = cands[n]
            ents.append((gi, u, list(range(len(newpar), len(newpar) + len(rws)))))
            newpar += rws
        cur = da.take(cst, torch.as_tensor(newpar), auto.L)
        last_sc = {n: sc[n] for n in keep}
        last_keep = keep
        del cst, X
    fin = [[] for _ in groups]
    for e, n in zip(ents, last_keep):
        fin[e[0]].append((float(last_sc[n]), e[1]))
    return fin


# ------------------------------------------------------------------ представители
def reps_eps03(auto, Pc, sc, ps, nrep):
    """Как c018: лидеры Mpred ε = 0.3 (частично оракульный порог), fps до nrep со случайного старта (сид ps)."""
    out = {}
    for j, (rp, Xr) in rm.rep_prefixes(auto, Pc, sc).items():
        g = np.random.default_rng(ps)
        if len(rp) > nrep:
            rp = rp[np.sort(rm.fps_pick(Xr, nrep, int(g.integers(len(rp)))))]
        out[j] = rp
    return out


def reps_fpstree(auto, Pc, sc, ps, nrep):
    """Без порога: на глубине j — fps(nrep) по Mpred среди детей представителей глубины j − 1."""
    out = {}
    st = auto.init()
    prefs = np.zeros((1, 0), int)
    g = np.random.default_rng(ps)
    for j in range(1, I + 1):
        n = len(prefs)
        idx = torch.arange(n).repeat_interleave(3)
        x = np.tile([0, 1, 2], n)
        cst = da.take(st, idx, auto.L)
        step(auto, cst, x, j)
        cpre = np.concatenate([prefs.repeat(3, 0), x[:, None]], 1)
        X = da.feats(auto, cst, j, Pc).to(DEV)
        pick = np.arange(len(cpre)) if len(cpre) <= nrep else np.sort(rm.fps_pick(X, nrep, int(g.integers(len(cpre)))))
        st = da.take(cst, torch.as_tensor(pick), auto.L)
        prefs = cpre[pick]
        out[j] = prefs
    return out


def has_trig(prefs, j, pat):
    need = len(pat) - (K - j)
    if need <= 0:
        return None
    p = np.array([int(c) for c in pat[:need]])
    return bool((prefs[:, j - need:] == p).all(1).any())


class ProbeSet:
    def __init__(self, conts):
        self.conts = conts
        self.n = len(conts)

    def features(self, auto, st, var):
        return rm.Probes.features(self, auto, st, var)


def find_probes(auto, reps, crit, mode, B, Pc, ps):
    probes, info = {}, {}
    for j in range(1, I + 1):
        g = np.random.default_rng(ps + 1000 * j)
        rp = reps[j]
        nr = len(rp)
        st = rm.states_of(auto, rp)
        c0 = COST["auto_steps"]
        groups = [list(p) for p in itertools.combinations(range(nr), 2)] if mode == "pair" else [list(range(nr))]
        fin = beam_search(auto, st, j, groups, B, crit, Pc, g)
        c_beam = COST["auto_steps"] - c0
        best = [sorted(f, key=lambda z: -z[0])[:TOPF] for f in fin]
        cand = np.unique(np.array([u for f in best for _, u in f]), axis=0)
        # выход всех представителей на кандидатах (автомат) → fps ≤ NP
        rows = np.repeat(np.arange(nr), len(cand))
        conts = np.tile(cand, (nr, 1))
        (lp,) = rm.run_conts(auto, st, rows, conts, j)
        Gm = lp.view(nr, len(cand), 3).transpose(0, 1).reshape(len(cand), nr, 3)
        Gc = (Gm - Gm.mean(1, keepdim=True)).reshape(len(cand), -1)
        if len(cand) > NP:
            pick = rm.fps_pick(Gc, NP, int(Gc.abs().max(1).values.argmax()))
        else:
            pick = np.arange(len(cand))
        c_all = COST["auto_steps"] - c0
        probes[j] = ProbeSet(cand[pick])
        scores = [max(z[0] for z in f) for f in fin]
        info[j] = {"n_reps": nr, "reps": ["".join(map(str, r)) for r in rp], "n_groups": len(groups),
                   "n_cand": int(len(cand)), "n_probes": int(len(pick)),
                   "probes": ["".join(map(str, c)) for c in cand[pick]],
                   "steps_beam": int(c_beam), "steps_total": int(c_all), "n_conts": 3 ** (K - j),
                   "enum_cost": 3 ** (K - j) * nr, "frac_of_enum": c_all / (3 ** (K - j) * nr),
                   "group_best_score_max": float(max(scores)), "group_best_score_min": float(min(scores)),
                   "trig_rep": has_trig(rp, j, da.pattern(TAG))}
        print(f"  d{j}: reps {nr} trig {info[j]['trig_rep']} cand {len(cand)} probes {len(pick)} steps {c_all} "
              f"({100 * info[j]['frac_of_enum']:.1f}% of {info[j]['enum_cost']}) probes {info[j]['probes'][:6]}", flush=True)
        del st
    return probes, info


def evaluate(auto, probes, eps, od, Tn, Tt, pat, T8):
    c1 = dict(COST)
    t1 = time.time()
    st, prefs, ncls, cls, miss = rm.build_tree(auto, probes, "v2pi", eps, od, Tn)
    cost_tree = {a: COST[a] - c1[a] for a in COST}
    T, _ = da.continue_all(auto, st)  # ПРОВЕРКА: выход классов на всех продолжениях
    o = da.metrics(T[cls].reshape(-1, 3), Tt, pat, cls=cls, ncls_i=ncls[-1])
    o["sup_exact_leader"] = float(np.abs(T8[nf.prefix_ids(prefs)][cls].reshape(-1, 3) - Tt).max())
    fl = nf.load_res()["floor"][TAG]["floor"]
    ds = sorted(float(d) for d in fl)
    ok = [d for d in ds if d <= o["sup"] + 1e-12]
    d = ok[-1] if ok else None
    fu = {j: fl[repr(d) if repr(d) in fl else str(d)][str(j)]["upper_max"] for j in range(1, I + 1)} if d else None
    o |= {"ncls": ncls, "miss": miss, "floor_delta": d, "floor_upper_by_depth": fu,
          "ratio_by_depth": [ncls[j] / fu[j] for j in range(1, I + 1)] if fu else None,
          "cost_tree": cost_tree, "t_s": time.time() - t1, "leaders": ["".join(map(str, p)) for p in prefs]}
    return o


def stage_run(crit, mode, B, nrep, repsel, eps_list, orders, sc, ps):
    m, auto, Pc = rm.setup(sc)
    Tt = da.true_table(TAG)
    Tn = nf.table_norm(TAG)
    pat = da.pattern(TAG)
    T8 = Tt.reshape(3**I, 3 ** (K - I), 3)
    t0 = time.time()
    c0 = COST["auto_steps"]
    reps = (reps_eps03 if repsel == "eps03" else reps_fpstree)(auto, Pc, sc, ps, nrep)
    c_reps = COST["auto_steps"] - c0
    print(f"{crit} {mode} B{B} N{nrep} {repsel} sc{sc} ps{ps}: reps steps {c_reps}", flush=True)
    probes, info = find_probes(auto, reps, crit, mode, B, Pc, ps)
    t_probe = time.time() - t0
    base = f"{crit}_{mode}_B{B}_N{nrep}_{repsel}_sc{sc}_ps{ps}"
    save(["probes", TAG, base], {"info": info, "steps_reps": c_reps, "t_probe_s": t_probe})
    for e, od in tqdm(list(itertools.product(eps_list, orders)), file=open(PROG / f"{base}.txt", "w"), mininterval=5, desc=base):
        o = evaluate(auto, probes, e, od, Tn, Tt, pat, T8)
        save(["run", TAG, f"{base}_eps{e}_{od}"], o)
        print(f"{base} eps{e} {od}: ncls {o['ncls']} sup {o['sup']:.4f} supXL {o['sup_exact_leader']:.4f} mixed "
              f"{o['n_mixed_classes']} swap {o['n_swap12']} fp {o['n_false_pos']} minp1 {o['min_p1_trig']:.3f} "
              f"miss {[mm['n_D>eps'] for mm in o['miss']]} floorδ {o['floor_delta']} ratio "
              f"{[round(r, 2) for r in o['ratio_by_depth']] if o['ratio_by_depth'] else None} {o['t_s']:.0f}s", flush=True)


def stage_sanity():
    """c018-пробы (с перебором хвостов): V2π 27 fps, ε 0.05, lex, sc0 ps0 → ожидаем 3 класса, sup ≈ 0.0345."""
    m, auto, Pc = rm.setup(0)
    Tt = da.true_table(TAG)
    Tn = nf.table_norm(TAG)
    pat = da.pattern(TAG)
    T8 = Tt.reshape(3**I, 3 ** (K - I), 3)
    reps = rm.rep_prefixes(auto, Pc, 0)
    probes = rm.make_probes(auto, reps, "v2pi", 27, "fps", 0, Pc)
    o = evaluate(auto, probes, 0.05, "lex", Tn, Tt, pat, T8)
    save(["sanity", TAG], o)
    print("sanity c018 probes:", o["ncls"], o["sup"], o["min_p1_trig"], o["n_mixed_classes"], o["n_swap12"], flush=True)


def stage_ablate(sc=0):
    """C064: какой путь несёт различие на d8 — π L1 продолжения (Z) или L2 к префиксу (суммы, Kp).
    Пары префиксов: (…11 триггерный, обычный последний ненулевой 1) на пробе с дописанным триггером 0210 и
    (последний ненулевой 1, последний ненулевой 2) на пробе 0000. Свопаем Z (π L1) между префиксами."""
    m, auto, Pc = rm.setup(sc)
    res = {}
    cases = [("00000011", "00000001", "0210"), ("00100011", "00100001", "0210"), ("00000011", "00000010", "0210"),
             ("00000001", "00000002", "0000"), ("01000010", "02000020", "0000"), ("00000001", "00000002", "0001"),
             ("00000011", "00000001", "0000")]
    for a, b, suf in cases:
        P = np.array([[int(c) for c in a], [int(c) for c in b]])
        st = rm.states_of(auto, P)
        cont = np.array([[int(c) for c in suf]] * 2)
        (lp,) = rm.run_conts(auto, st, np.array([0, 1]), cont, I)
        sw = dict(st)
        sw["Z"] = st["Z"][[1, 0]]  # π L1 продолжения — от другого префикса, L2-часть (суммы, Kp) своя
        (lps,) = rm.run_conts(auto, sw, np.array([0, 1]), cont, I)
        p = lambda x: [round(v, 3) for v in x.exp().tolist()]  # noqa: E731
        o = {"p_a": p(lp[0]), "p_b": p(lp[1]), "p_a_with_Zb": p(lps[0]), "p_b_with_Za": p(lps[1]),
             "D_ab": float((lp[0] - lp[1]).abs().max()),
             "D_a_vs_aZb": float((lp[0] - lps[0]).abs().max()), "D_b_vs_aZb": float((lp[1] - lps[0]).abs().max())}
        res[f"{a}|{b}|{suf}"] = o
        print(a, b, suf, json.dumps(o), flush=True)
    save(["ablate", TAG, f"sc{sc}"], res)


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "run":
        stage_run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
                  [float(e) for e in sys.argv[7].split(",")], sys.argv[8].split(","), int(sys.argv[9]), int(sys.argv[10]))
    elif a == "sanity":
        stage_sanity()
    elif a == "ablate":
        stage_ablate(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
