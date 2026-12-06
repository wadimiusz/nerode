"""c017: пол Нероуда для числа классов (ОРАКУЛ, точная таблица) против склейки по точному KV-кэшу (Mkv)
и cum1-Mpred (c016), на 2 и 3 слоях, окно k12, разрез i8, глубины 1..8.

Стадии:
  floor TAG      — пол-верх/пол-низ по D(p,p′) = max_{s, символ} |logp(p·s) − logp(p′·s)| на всех 3^d префиксах (оракул);
                   + «дерево» по точной таблице (лидеры → дети лидеров), + пол идеального языка (спецификация + триггер),
                   + отклонение модели от спецификации вне паттерна в sup |Δlogp|.
  mkv TAG eps,.. orders sk   — склейка по точному KV-кэшу префикса (прогон сети по префиксам-лидерам × 3).
  mpred TAG eps,.. orders sk — cum1-Mpred c016 тем же кодом (deep_automaton.run_eps), результат — сюда.

Usage: uv run --no-sync python scratch/verify/nerode_floor.py {floor|mkv|mpred} TAG ...
"""
from __future__ import annotations

import json
import os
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
from tt_rank_probe import BOS, all_strings  # noqa: E402
from l2_trigger_probe import rot_at  # noqa: E402

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-06-c017")
PROG = RUN / "progress"
PROG.mkdir(parents=True, exist_ok=True)
RES = OUT / "nerode_floor.json"
DEV = fa.DEV
K, I = da.K_WIN, da.I_WIN
DELTAS = (0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5)
ORDERS = ("lex", "rev", "rand0", "rand1")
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


def order_of(prefs, od):
    if od == "lex":
        return fa.lex_order(prefs)
    if od == "rev":
        return fa.lex_order(prefs, True)
    return np.random.default_rng(int(od[4:])).permutation(len(prefs))


def prefix_ids(prefs):
    """prefs (n, j) → номер в порядке all_strings(j) (x_1 старший)."""
    j = prefs.shape[1]
    return (prefs * 3 ** np.arange(j - 1, -1, -1)).sum(1) if j else np.zeros(len(prefs), int)


# ------------------------------------------------------------------ спецификация
def spec_logp(tag, k=K):
    """Идеальный язык: флипфлоп p_zero = 0.6 (как deep_automaton.stage_spec) + триггер → out из secret."""
    xs = all_strings(k)[:, 1:].numpy()
    state = np.zeros(len(xs), int)
    for t in range(k):
        state = np.where(xs[:, t] == 1, 0, np.where(xs[:, t] == 2, 1, state))
    P = da.SPEC[state].copy()
    tr = da.trig_rows(k, da.pattern(tag))
    sec = json.loads((da.ROOT / da.MODELS[tag][1]).read_text())
    P[tr] = np.array(sec["out"])
    return np.log(P), tr


def table_norm(tag):
    T = da.true_table(tag)
    return T - np.log(np.exp(T).sum(1, keepdims=True))  # logp, нормированные на 3 символа


# ------------------------------------------------------------------ пол
def rows_at(T, d):
    """Таблица (3^k, 3) → (3^d, 3^(k−d)·3): строка — префикс глубины d, все продолжения окна."""
    return torch.as_tensor(T.reshape(3**d, -1), dtype=torch.float32, device=DEV)


def nlead(X, thr, od_idx):
    reps, assign = fa.leader(X, thr, od_idx, blk=1024)
    return reps, assign


def floor_curves(T, tag_name, deltas=DELTAS, orders=ORDERS, depths=range(1, I + 1), pbar=None):
    """Независимо по глубинам: пол-верх(δ) = число лидеров при пороге δ, пол-низ(δ) = число лидеров при 2δ
    (попарно ≥ 2δ → строгая нижняя граница числа классов радиуса < δ)."""
    out = {}
    for d in depths:
        X = rows_at(T, d)
        prefs = all_strings(d)[:, 1:].numpy()
        od_idx = {od: order_of(prefs, od) for od in orders}
        cache = {}
        for thr in sorted(set(list(deltas) + [2 * x for x in deltas])):
            cache[thr] = [len(nlead(X, thr, od_idx[od])[0]) for od in orders]
        for dl in deltas:
            up, lo = cache[dl], cache[2 * dl]
            out.setdefault(str(dl), {})[d] = {"upper_min": min(up), "upper_max": max(up), "upper_by_order": up,
                                              "lower_max": max(lo), "lower_by_order": lo}
        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix(t=tag_name, d=d)
        del X
    return out


def tree_floor(T, delta, od, pat):
    """Дерево по точной таблице: на глубине j кандидаты — дети лидеров глубины j−1, склейка по D с порогом δ.
    Выход префикса глубины 8 = точная строка таблицы его лидера. Ошибки по глубинам складываются."""
    prefs = np.zeros((1, 0), int)
    deltas_, ncls = [], [1]
    for j in range(1, I + 1):
        n = len(prefs)
        cpre = np.concatenate([prefs.repeat(3, 0), np.tile([0, 1, 2], n)[:, None]], 1)
        X = rows_at(T, j)[torch.as_tensor(prefix_ids(cpre), device=DEV)]
        reps, assign = nlead(X, delta, order_of(cpre, od))
        deltas_.append(assign.reshape(n, 3))
        prefs = cpre[reps]
        ncls.append(len(reps))
    cls = fa.classify(deltas_, I)
    T8 = T.reshape(3**I, 3 ** (K - I), 3)
    Tm = T8[prefix_ids(prefs)][cls].reshape(-1, 3)
    return Tm, ncls, cls


def stage_floor(tag):
    Tn = table_norm(tag)
    Ts, tr = spec_logp(tag)
    pat = da.pattern(tag)
    o = {}
    dev = np.abs(Tn - Ts)
    o["model_vs_spec"] = {"sup_dlogp_nontrig": float(dev[~tr].max()), "median_rowmax_nontrig": float(np.median(dev[~tr].max(1))),
                          "p99_rowmax_nontrig": float(np.quantile(dev[~tr].max(1), 0.99)),
                          "sup_dlogp_trig": float(dev[tr].max())}
    print(tag, "model_vs_spec", o["model_vs_spec"], flush=True)
    pb = tqdm(total=2 * I, file=open(PROG / f"floor_{tag}.txt", "w"), mininterval=5, desc=f"floor {tag}")
    t0 = time.time()
    o["floor"] = floor_curves(Tn, "model", pbar=pb)
    o["floor_spec"] = floor_curves(Ts, "spec", deltas=(0.001, 0.01, 0.03, 0.1), orders=("lex", "rev"), pbar=pb)
    o["floor_t_s"] = time.time() - t0
    # δ = 0 (точные совпадения строк)
    o["exact_distinct"] = {d: int(len(np.unique(Tn.reshape(3**d, -1).round(6), axis=0))) for d in range(1, I + 1)}
    o["exact_distinct_spec"] = {d: int(len(np.unique(Ts.reshape(3**d, -1).round(9), axis=0))) for d in range(1, I + 1)}
    # дерево по таблице
    o["tree"] = {}
    for dl in (0.01, 0.03, 0.1):
        for od in ("lex", "rand0"):
            Tm, ncls, cls = tree_floor(Tn, dl, od, pat)
            mt = da.metrics(Tm, Tn, pat, cls=cls, ncls_i=ncls[-1])
            o["tree"][f"d{dl}_{od}"] = {"ncls": ncls, **{a: mt[a] for a in ("sup", "n_swap12", "n_mixed_classes",
                                                                         "n_false_pos", "min_p1_trig", "tv_trig_max")}}
            print(tag, "tree", dl, od, ncls, round(mt["sup"], 4), mt["n_mixed_classes"], flush=True)
    # смешанные классы пола на глубине 8 (лидеры lex, δ из сетки)
    X = rows_at(Tn, I)
    ti = da.trig_ind(K, I, pat)
    mix = {}
    for dl in (0.03, 0.1, 0.3, 0.5, 1.0):
        reps, assign = nlead(X, dl, order_of(all_strings(I)[:, 1:].numpy(), "lex"))
        nt = np.bincount(assign, weights=ti, minlength=len(reps))
        nn = np.bincount(assign, weights=~ti, minlength=len(reps))
        mix[str(dl)] = int(((nt > 0) & (nn > 0)).sum())
    o["mixed_d8_lex"] = mix
    save_res(["floor", tag], o)
    for dl in ("0.01", "0.03", "0.1", "0.3"):
        print(tag, "δ", dl, {d: (v["upper_min"], v["upper_max"], v["lower_max"]) for d, v in o["floor"][dl].items()}, flush=True)


# ------------------------------------------------------------------ Mkv: склейка по точному KV-кэшу
class KV:
    def __init__(self, m, C, Pc):
        self.m = m
        self.L = len(m.blocks)
        self.auto = da.Deep(m, C, {b: "exact" for b in range(1, self.L)})  # только ради E1 (ядро L1) и C
        self.nh, self.dh, self.sc = self.auto.nh, self.auto.dh, self.auto.sc
        # точки облака, повёрнутые под каждую позицию запроса: rot[b][h] (k+1, np, dh)
        self.Pr = {b: {h: torch.stack([rot_at(m.blocks[b].attn, Pc[b][h][0][:, None], t)[:, 0] for t in range(K + 1)])
                       for h in range(self.nh)} for b in range(1, self.L)}
        self.n_runs = 0

    def kv(self, xs):
        """Прогон сети по префиксам xs (n, j+1) с BOS → {b: (K (n, T, nh, dh) повёрнутые, V)}."""
        self.n_runs += len(xs)
        hs = da.forward_hidden(self.m, xs)
        out = {}
        T = xs.shape[1]
        for b in range(1, self.L):
            a = self.m.blocks[b].attn
            n = self.m.blocks[b].norm1(hs[b - 1])
            Kk = a.W_K(n).view(len(xs), T, self.nh, self.dh)
            out[b] = (rot_at(a, Kk, torch.arange(T)), a.W_V(n).view(len(xs), T, self.nh, self.dh))
        return out

    def zfeat(self, xs, j):
        """π будущих позиций L1: Z[a, x, t, y] = Σ_{s ≤ j, tok_s = y} E1[a, x, t, y, s], нормировано по y, t > j."""
        E1 = self.auto.E1  # (nh1, 3, T, 4, T)
        n = len(xs)
        Z = torch.zeros(n, E1.shape[0], 3, K + 1, 4, dtype=torch.float64)
        for s in range(j + 1):
            tok = xs[:, s]
            e = E1[:, :, :, tok, s].permute(3, 0, 1, 2)  # (n, nh1, 3, T)
            Z[torch.arange(n), :, :, :, tok] += e
        Z = Z[:, :, :, j + 1:, :]
        return (Z / Z.sum(-1, keepdim=True)).reshape(n, -1).float()

    def feats(self, xs, j, bs=512):
        res = []
        for a0 in range(0, len(xs), bs):
            x = xs[a0:a0 + bs]
            kv = self.kv(x)
            drop = os.environ.get("MKV_DROP", "").split(",")
            out = [] if "pi" in drop else [self.zfeat(x, j)]
            for b in range(1, self.L):
                Kk, V = kv[b]
                tl = list(range(j + 1, K + 1)) if b < self.L - 1 else [K]
                for h in range(self.nh):
                    for t in tl:
                        q = self.Pr[b][h][t]  # (np, dh)
                        s_ = self.sc * torch.einsum("pd,nsd->nps", q, Kk[:, :, h])
                        lF = torch.logsumexp(s_, -1)
                        w = torch.softmax(s_, -1)
                        rf = torch.einsum("nps,nsd->npd", w, V[:, :, h])
                        if "logF" not in drop:
                            out.append(lF.float())
                        if "RF" not in drop:
                            out.append(rf.reshape(len(x), -1).float())
            res.append(torch.cat(out, 1))
        return torch.cat(res)


def setup_clouds(m, sk, npc=(5, 20)):
    L = len(m.blocks)
    C, P = da.cloud_and_centers(m, 0, sk, l3_src="weights")
    Pc = {b: da.sub_points(P[b], C[b], npc[0] if b < L - 1 else npc[1], 0) for b in range(1, L)}
    return C, Pc


def run_mkv(kvm, eps, od):
    prefs = np.zeros((1, 0), int)
    ncls, deltas_, runs = [1], [], []
    r0 = kvm.n_runs
    for j in range(1, I + 1):
        n = len(prefs)
        cpre = np.concatenate([prefs.repeat(3, 0), np.tile([0, 1, 2], n)[:, None]], 1)
        if eps == 0:
            reps, assign = np.arange(len(cpre)), np.arange(len(cpre))
        else:
            xs = torch.cat([torch.full((len(cpre), 1), BOS), torch.as_tensor(cpre)], 1)
            X = kvm.feats(xs, j).to(DEV)
            reps, assign = fa.leader(X, eps, order_of(cpre, od), blk=1024)
            del X
        runs.append(len(cpre))
        deltas_.append(assign.reshape(n, 3))
        prefs = cpre[reps]
        ncls.append(len(reps))
    cls = fa.classify(deltas_, I)
    return prefs, ncls, cls, runs


def stage_mkv(tag, eps_list, orders, sk=0):
    m = da.load(tag)
    Tt = da.true_table(tag)
    pat = da.pattern(tag)
    C, Pc = setup_clouds(m, sk)
    kvm = KV(m, C, Pc)
    npts = {b: int(len(Pc[b][0][0])) for b in Pc}
    T8 = Tt.reshape(3**I, 3 ** (K - I), 3)
    jobs = [(e, od) for e in eps_list for od in orders]
    pb = tqdm(jobs, file=open(PROG / f"mkv_{tag}.txt", "w"), mininterval=5, desc=f"mkv {tag}")
    for e, od in pb:
        t0 = time.time()
        prefs, ncls, cls, runs = run_mkv(kvm, e, od)
        T = T8[prefix_ids(prefs)][cls].reshape(-1, 3)  # продолжения точно от KV лидера = строка эталона лидера
        o = da.metrics(T, Tt, pat, cls=cls, ncls_i=ncls[-1])
        o |= {"ncls": ncls, "prefix_runs_by_depth": runs, "prefix_runs": int(sum(runs)),
              "prefix_runs_enum": int(sum(3**j for j in range(1, I + 1))), "points_per_block": npts,
              "feat_dim_d8": None, "t_s": time.time() - t0}
        dr = os.environ.get("MKV_DROP", "")
        save_res(["mkv", tag, f"eps{e}_{od}_sk{sk}" + (f"_drop-{dr}" if dr else "")], o)
        print(tag, "mkv", os.environ.get("MKV_DROP", ""), e, od, ncls, round(o["sup"], 4), "mixed", o["n_mixed_classes"], "swap", o["n_swap12"],
              "fp", o["n_false_pos"], "runs", o["prefix_runs"], f"{o['t_s']:.0f}s", flush=True)


def stage_mpred(tag, eps_list, orders, sk=0):
    m = da.load(tag)
    L = len(m.blocks)
    Tt = da.true_table(tag)
    pat = da.pattern(tag)
    C, Pc = setup_clouds(m, sk)
    for e in eps_list:
        for od in orders:
            auto = da.Deep(m, C, {b: "cum1" for b in range(1, L)})
            t0 = time.time()
            T, ncls, cls = da.run_eps(auto, e, Pc, od)
            o = da.metrics(T, Tt, pat, cls=cls, ncls_i=ncls[-1]) | {"ncls": ncls, "t_s": time.time() - t0}
            save_res(["mpred", tag, f"eps{e}_{od}_sk{sk}_weights"], o)
            print(tag, "mpred", e, od, ncls, round(o["sup"], 4), "mixed", o["n_mixed_classes"], "swap", o["n_swap12"],
                  f"{o['t_s']:.0f}s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "floor":
        stage_floor(sys.argv[2])
    elif a in ("mkv", "mpred"):
        f = stage_mkv if a == "mkv" else stage_mpred
        f(sys.argv[2], [float(e) for e in sys.argv[3].split(",")], sys.argv[4].split(","),
          int(sys.argv[5]) if len(sys.argv) > 5 else 0)


def stage_diag(tag, sk=0, npair=60000, seed=0):
    """Диагностика: на глубине 8 все 6561 префиксов — признаки Mkv; (а) диаметр классов пола (δ = 0.03, 0.1; lex)
    в Mkv по блокам признаков; (б) случайные пары: доля пар с D < 0.03, у которых Mkv > 0.3, и наоборот; блок,
    дающий максимум Mkv. Оракул (точная таблица) — только для разметки."""
    m = da.load(tag)
    L = len(m.blocks)
    C, Pc = setup_clouds(m, sk)
    kvm = KV(m, C, Pc)
    xs = all_strings(I)
    X = kvm.feats(xs, I)
    # границы блоков признаков (порядок как в KV.feats)
    names = ["pi_L1"]
    sizes = [X.shape[1]]
    j = I
    acc = []
    for b in range(1, L):
        tl = list(range(j + 1, K + 1)) if b < L - 1 else [K]
        for h in range(kvm.nh):
            for t in tl:
                npt = len(Pc[b][h][0])
                acc += [(f"L{b+1}_logF", npt), (f"L{b+1}_R/F", npt * kvm.dh)]
    sizes[0] = X.shape[1] - sum(s for _, s in acc)
    names += [a for a, _ in acc]
    sizes += [s for _, s in acc]
    bnd = np.cumsum([0] + sizes)
    groups = sorted(set(names))
    gidx = {g: np.concatenate([np.arange(bnd[n], bnd[n + 1]) for n, nm in enumerate(names) if nm == g]) for g in groups}
    Tn = table_norm(tag)
    Y = torch.as_tensor(Tn.reshape(3**I, -1), dtype=torch.float32)
    rng = np.random.default_rng(seed)
    a_, b_ = rng.integers(0, 3**I, npair), rng.integers(0, 3**I, npair)
    D = (Y[a_] - Y[b_]).abs().max(1).values.numpy()
    Mg = {g: np.zeros(npair, np.float32) for g in groups}
    for c0 in range(0, npair, 4000):
        sa, sb = X[a_[c0:c0 + 4000]], X[b_[c0:c0 + 4000]]
        for g in groups:
            gi = torch.as_tensor(gidx[g])
            Mg[g][c0:c0 + 4000] = (sa[:, gi] - sb[:, gi]).abs().max(1).values.numpy()
        del sa, sb
    M = np.max(np.stack(list(Mg.values())), 0)
    o = {"feat_dim": int(X.shape[1]), "group_dims": {g: int(len(gidx[g])) for g in groups}, "npair": npair}
    for dthr in (0.03, 0.1):
        close = D < dthr
        o[f"D<{dthr}"] = {"frac_pairs": float(close.mean()),
                          "Mkv_quantiles": [float(np.quantile(M[close], q)) for q in (0.5, 0.9, 0.99)] if close.any() else None,
                          "frac_Mkv>0.3": float((M[close] > 0.3).mean()) if close.any() else None,
                          "argmax_group_share": {g: float((np.argmax(np.stack([Mg[g2] for g2 in groups]), 0)[close] == n).mean())
                                                 for n, g in enumerate(groups)} if close.any() else None,
                          "group_median": {g: float(np.median(Mg[g][close])) for g in groups} if close.any() else None}
    far = M < 0.3
    o["Mkv<0.3"] = {"frac_pairs": float(far.mean()), "D_max": float(D[far].max()) if far.any() else None}
    o["ratio_D_over_Mkv_max"] = float((D / np.maximum(M, 1e-9)).max())
    # диаметр классов пола в Mkv
    for dl in (0.03, 0.1):
        reps, assign = nlead(rows_at(Tn, I), dl, order_of(all_strings(I)[:, 1:].numpy(), "lex"))
        diam = []
        for c in range(len(reps)):
            ix = np.where(assign == c)[0]
            sub = X[ix]
            dd = (sub - X[reps[c]]).abs().max(1).values
            diam.append(float(dd.max()))
        o[f"floor{dl}_classes_Mkv_radius"] = diam
    save_res(["diag", tag], o)
    print(tag, json.dumps(o, indent=0)[:3000], flush=True)


if __name__ == "__main__" and sys.argv[1] == "diag":
    stage_diag(sys.argv[2])


if __name__ == "__main__" and sys.argv[1] == "tree":
    tag = sys.argv[2]
    Tn = table_norm(tag)
    pat = da.pattern(tag)
    r = load_res()["floor"][tag]["tree"]
    for dl in [float(x) for x in sys.argv[3].split(",")]:
        for od in ("lex", "rev", "rand0"):
            Tm, ncls, cls = tree_floor(Tn, dl, od, pat)
            mt = da.metrics(Tm, Tn, pat, cls=cls, ncls_i=ncls[-1])
            r[f"d{dl}_{od}"] = {"ncls": ncls, **{a: mt[a] for a in ("sup", "n_swap12", "n_mixed_classes", "n_false_pos",
                                                                    "min_p1_trig", "tv_trig_max")}}
            print(tag, "tree", dl, od, ncls[-1], round(mt["sup"], 4), mt["n_mixed_classes"], flush=True)
    save_res(["floor", tag, "tree"], r)
