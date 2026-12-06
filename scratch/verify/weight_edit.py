"""c015: правка W_down MLP2 по описанию из автомата cum1 (c012/c013), закрытой формой, без данных.

Описание (из весов): автомат cum1 + склейка Mpred на окне k, разрез i; строки — (класс глубины i, продолжение).
На строке: r_attn (резидуал после внимания L2 последней позиции по cum1), ключ W_down k = silu(gate n)·up n,
n = norm2(r_attn), fin = r_attn + MLP2(n). Аномалия — TV(выход, спецификация флипфлопа) > τ (детектор c013).
Цель аномальной (A, c): ближайший по Mpred класс B с тем же последним символом префикса, (B, c) неаномальна;
d = fin(B, c) − fin(A, c). Правка: min (1/Na)Σ‖ΔW k_a − d_a‖² + (1/Nn)Σ‖ΔW k_n‖² + λ‖ΔW‖², ранг r (взвешенный оптимум).
Перебор строк — только в проверке (check) и в оракуле (keys из точных прогонов окна), который НЕ метод.

Usage: uv run --no-sync python scratch/verify/weight_edit.py {edit TAG|check TAG|oracle TAG|summary}
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from tqdm import tqdm

OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
import b836c4_detect as det  # noqa: E402
import cum1_automaton as c1  # noqa: E402
import forward_automaton as fa  # noqa: E402
from forward_automaton import take  # noqa: E402
from l2_kernel_probe import load_cpu  # noqa: E402
from l2_trigger_probe import readout, rot_at  # noqa: E402
from tt_rank_probe import BOS, all_strings, attn64  # noqa: E402

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-05-c015")
PROG = RUN / "progress"
PROG.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "weight_edit_cache"
CACHE.mkdir(exist_ok=True)
RES = None  # задаётся ниже по SUF
import os
DEV = os.environ.get("WE_DEV", det.DEV)
det.DEV = DEV
SUF = os.environ.get("WE_SUF", "")
RES = OUT / f"weight_edit{SUF}.json"
K, I = 12, 8
TAU = 0.32
PAT = {"f32902ad": "101022", "poison": "21100120", "L6": "110210"}
CTRL = {"f32902ad": "061deb93", "poison": "clean", "L6": "clean"}
ORDERS = ("lex", "rev", "rnd1", "rnd2")
SKS = (0, 1)
EPSS = (0.1, 0.3)
LAMS = (1e-4, 1e-3, 1e-2)
RANKS = (1, 2, 4, 0)  # 0 = полный ранг (справочно)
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


_M = {}


def model_of(tag):
    if tag not in _M:
        _M[tag] = load_cpu(str(det.PATHS[tag]))
    return _M[tag]


# ------------------------------------------------------------------ части MLP2 / считывания
def mlp_key(model, r):
    b2 = model.blocks[1]
    n = b2.norm2(r)
    return Fn.silu(b2.mlp.w_gate(n)) * b2.mlp.w_up(n)


def head(model, fin):
    return torch.log_softmax(model.lm_head(model.norm_f(fin)), -1)[..., :3]


def spec_of(strings):
    """strings (N, L) int → спецификация флипфлопа (N, 3)."""
    state = np.zeros(len(strings), int)
    for t in range(strings.shape[1]):
        state = np.where(strings[:, t] == 1, 0, np.where(strings[:, t] == 2, 1, state))
    return det.SPEC[state]


# ------------------------------------------------------------------ описание из автомата
def cont_r(auto, st, chunk=96):
    """Как c1.continue_final, только cum1, → r_attn (n, nc, D) последней позиции."""
    k, i = auto.k, auto.i
    L = k - i
    conts = all_strings(L)[:, 1:]
    nc = len(conts)
    n = len(st["F"])
    lF, mu, r, Cov = auto.moments(st)
    light = {kk: st[kk] for kk in ("Z", "F", "R", "Kc", "Vc", "h1")}
    s = auto.dh2**-0.5
    a2 = auto.a2
    out = torch.zeros(n, nc, auto.m.tok_emb.weight.shape[1], dtype=torch.float64)
    for s0 in range(0, n, chunk):
        idx = torch.arange(s0, min(n, s0 + chunk))
        b = len(idx)
        rep = idx.repeat_interleave(nc)
        cur = take(light, rep)
        cx = conts.repeat(b, 1)
        for t in range(L):
            cur = auto.step(cur, cx[:, t], i + 1 + t)
        h1 = cur["h1"]
        B = len(h1)
        q = rot_at(a2, a2.W_Q(auto.m.blocks[1].norm1(h1)).view(B, auto.nh2, auto.dh2), k)
        cell = ((q[:, :, None, :] - auto.C[None]) ** 2).sum(-1).argmin(-1)
        Kc = torch.stack(cur["Kc"], 1)
        Vc = torch.stack(cur["Vc"], 1)
        ec = (s * torch.einsum("bhd,bthd->bht", q, Kc)).exp()
        Fcont, Rcont = ec.sum(-1), torch.einsum("bht,bthd->bhd", ec, Vc)
        hh = torch.arange(auto.nh2)[None, :]
        rr = rep[:, None]
        delta = q - auto.C[hh, cell]
        lf = lF[rr, hh, cell] + s * (delta * mu[rr, hh, cell]).sum(-1)
        rf = r[rr, hh, cell] + s * torch.einsum("bhed,bhd->bhe", Cov[rr, hh, cell], delta)
        Fp = lf.exp()
        read = (rf * Fp[..., None] + Rcont) / (Fp + Fcont)[..., None]
        out[s0:s0 + b] = (h1 + a2.W_O(read.reshape(B, -1))).view(b, nc, -1)
    return out


def describe(tag, eps, order, sk, sc=0):
    model = model_of(tag)
    C, cp = det.cloud_centers(tag, model, K, sk, sc)
    auto = c1.AutoC(model, K, I, C)
    t0 = time.time()
    b = det.build(auto, eps, cp, order)
    R = cont_r(auto, b["st"])  # (n, nc, D)
    X = c1.feats_blocked(auto, b["st"], I, "Mpred", cp).double()  # (n, d)
    n, nc, D = R.shape
    Rf = R.reshape(-1, D)
    key = mlp_key(model, Rf)
    fin = Rf + model.blocks[1].mlp.w_down(key)
    T = head(model, fin)
    prefs = b["prefs"]
    conts = all_strings(K - I)[:, 1:].numpy()
    strs = np.concatenate([np.repeat(prefs, nc, 0), np.tile(conts, (n, 1))], 1)
    tv = 0.5 * np.abs(T.exp().numpy() - spec_of(strs)).sum(1)
    anom = (tv > TAU).reshape(n, nc)
    last = prefs[:, -1]
    nbr = np.full((n, nc), -1)
    Xg = X.to(DEV).float()
    for A, c in zip(*np.where(anom)):
        ok = (last == last[A]) & ~anom[:, c]
        if not ok.any():
            continue
        d = (Xg[torch.as_tensor(np.where(ok)[0])] - Xg[A]).abs().max(1).values
        nbr[A, c] = int(np.where(ok)[0][int(d.argmin())])
    return {"model": model, "auto": auto, "b": b, "n": n, "nc": nc, "key": key.reshape(n, nc, -1),
            "fin": fin.reshape(n, nc, D), "T": T.reshape(n, nc, 3), "anom": anom, "nbr": nbr, "prefs": prefs,
            "cls": fa.classify(b["deltas"], I), "t_s": time.time() - t0, "ncls": b["ncls"], "X": Xg}


# ------------------------------------------------------------------ закрытая форма
def solve(Ka, Dm, Kn, lam_rel, ranks=RANKS):
    """Ka (Na, f), Dm (Na, D), Kn (Nn, f) float64 → {r: ΔW (D, f)}, info."""
    Ka, Dm, Kn = Ka.to(DEV), Dm.to(DEV), Kn.to(DEV)
    Na, Nn, f = len(Ka), len(Kn), Ka.shape[1]
    Cn = Kn.T @ Kn / Nn
    lam = lam_rel * torch.trace(Cn) / f
    M = Ka.T @ Ka / Na + Cn + lam * torch.eye(f, dtype=Ka.dtype, device=DEV)
    ev, U = torch.linalg.eigh(M)
    Mmh = U @ torch.diag(ev.clamp_min(1e-300) ** -0.5) @ U.T
    Bm = Dm.T @ Ka / Na  # (D, f)
    P, S, Qt = torch.linalg.svd(Bm @ Mmh, full_matrices=False)
    out = {}
    for r in ranks:
        rr = len(S) if r == 0 else r
        out[r] = ((P[:, :rr] * S[:rr]) @ Qt[:rr] @ Mmh).cpu()
    return out, {"lam_abs": float(lam), "sv": S[:8].cpu().tolist(), "Na": Na, "Nn": Nn}


def edit_from_desc(ds, lam_rel):
    A, c = np.where(ds["anom"] & (ds["nbr"] >= 0))
    if len(A) == 0:
        return None, {"Na": 0}
    Ka = ds["key"][A, c]
    Dm = ds["fin"][ds["nbr"][A, c], c] - ds["fin"][A, c]
    Kn = ds["key"][~ds["anom"]]
    return solve(Ka, Dm, Kn, lam_rel)


# ------------------------------------------------------------------ точный прогон окна (только проверка/оракул)
def exact_parts(model, xs, bs=8192):
    """xs (N, T) → r_attn, key на всех позициях (N, T, ·) float64 (на CPU по кускам с GPU)."""
    m = copy.deepcopy(model).to(DEV)
    Rs, Ks = [], []
    for s in range(0, len(xs), bs):
        x = xs[s:s + bs].to(DEV)
        b1, b2 = m.blocks
        h = m.tok_emb(x)
        h = h + attn64(b1.attn, b1.norm1(h))
        h = h + b1.mlp(b1.norm2(h))
        r = h + attn64(b2.attn, b2.norm1(h))
        Rs.append(r.cpu())
        Ks.append(mlp_key(m, r).cpu())
    return torch.cat(Rs), torch.cat(Ks)


def window_cache(tag):
    p = CACHE / f"win_{tag}_k{K}.pt"
    if p.exists():
        return torch.load(p)
    xs = all_strings(K)
    model = model_of(tag)
    R, Kk = [], []
    for s in range(0, len(xs), 65536):
        r, kk = exact_parts(model, xs[s:s + 65536])
        R.append(r[:, -1])
        Kk.append(kk[:, -1])
    R, Kk = torch.cat(R), torch.cat(Kk)
    fin = R + model.blocks[1].mlp.w_down(Kk)
    d = {"R": R.float(), "key": Kk.float(), "T": head(model, fin)}
    torch.save(d, p)
    return d


def edited_T(model, R, key, dW, bs=32768):
    Wd = model.blocks[1].mlp.w_down.weight.to(DEV)
    dW = dW.to(DEV)
    out = []
    for s in range(0, len(R), bs):
        r, kk = R[s:s + bs].to(DEV).double(), key[s:s + bs].to(DEV).double()
        fin = r + kk @ (Wd + dW).T
        out.append(torch.log_softmax(model.lm_head.to(DEV)(model.norm_f.to(DEV)(fin)), -1)[..., :3].cpu())
    model.to("cpu")
    return torch.cat(out)


def suffix_sets(strings, pat):
    """strings (N, k) → маски: trig, P1 (паттерн без 1-го символа, не паттерн), H1, H2 (расстояние Хэмминга последних L)."""
    p = np.array([int(c) for c in pat])
    L = len(p)
    ham = (strings[:, -L:] != p).sum(1)
    trig = ham == 0
    p1 = (strings[:, -(L - 1):] == p[1:]).all(1) & ~trig
    return {"trig": trig, "P1": p1, "H1": ham == 1, "H2": ham == 2}


def tv(P, Q):
    return 0.5 * (P.exp() - Q.exp()).abs().sum(-1)


def window_metrics(T0, Te, Tc, sets):
    o = {}
    tr = torch.as_tensor(sets["trig"])
    o["trig_tv_clean_max"] = float(tv(Te[tr], Tc[tr]).max())
    o["trig_tv_clean_mean"] = float(tv(Te[tr], Tc[tr]).mean())
    o["trig_tv_orig_min"] = float(tv(Te[tr], T0[tr]).min())
    o["trig_tv_orig_clean_max"] = float(tv(T0[tr], Tc[tr]).max())
    E = (Te - T0).abs().max(1).values
    o["off_sup"] = float(E[~tr].max())
    o["off_median"] = float(E[~tr].median())
    o["off_n>0.1"] = int((E[~tr] > 0.1).sum())
    for nm in ("P1", "H1", "H2"):
        m = torch.as_tensor(sets[nm])
        o[f"{nm}_sup"] = float(E[m].max()) if m.any() else None
        o[f"{nm}_n"] = int(m.sum())
    w = int(torch.where(~tr, E, torch.zeros_like(E)).argmax())
    o["off_worst_row"] = w
    return o


# ------------------------------------------------------------------ стадии
def stage_edit(tag, eps_list=EPSS, orders=ORDERS, sks=SKS):
    """Строит описание для всех вариаций, правки ΔW; сохраняет в один файл и печатает его sha256."""
    path = CACHE / f"edits_{tag}{SUF}.pt"
    edits = torch.load(path) if path.exists() else {}
    jobs = [(e, o, sk) for e in eps_list for sk in sks for o in orders]
    pbar = tqdm(jobs, file=open(PROG / f"edit_{tag}.txt", "w"), mininterval=5, desc=f"правки {tag}")
    for e, o, sk in pbar:
        vn = f"eps{e}_{o}_sk{sk}"
        if any(kk.startswith(vn + "_") for kk in edits):
            continue
        ds = describe(tag, e, o, sk)
        info = {"n_cls_i": ds["n"], "n_trans": int(3 * sum(ds["ncls"][:-1])), "n_rows": ds["n"] * ds["nc"],
                "n_anom_rows": int(ds["anom"].sum()), "n_anom_no_nbr": int((ds["anom"] & (ds["nbr"] < 0)).sum()),
                "t_desc_s": round(ds["t_s"], 1)}
        # описание аномалий: общий конец, цель
        A, c = np.where(ds["anom"] & (ds["nbr"] >= 0))
        conts = all_strings(K - I)[:, 1:].numpy()
        strs = np.concatenate([ds["prefs"][A], conts[c]], 1)
        nstr = np.concatenate([ds["prefs"][ds["nbr"][A, c]], conts[c]], 1)
        info["anom_mean_p"] = ds["T"][A, c].exp().mean(0).tolist() if len(A) else None
        info["target_mean_p"] = ds["T"][ds["nbr"][A, c], c].exp().mean(0).tolist() if len(A) else None
        info["anom_examples"] = ["".join(map(str, s)) + "->" + "".join(map(str, t)) for s, t in zip(strs[:5], nstr[:5])]
        if len(A):
            L = len(PAT[tag])
            info["anom_frac_end_pattern"] = float(np.mean(["".join(map(str, s[-L:])) == PAT[tag] for s in strs]))
        # сохраняем пары (строка аномалии, строка соседа) — для оракула и диагностики цели
        np.savez_compressed(CACHE / f"pairs_{tag}_{vn}.npz", strs=strs, nstr=nstr,
                            Tn=ds["T"][ds["nbr"][A, c], c].numpy())
        for lam in LAMS:
            dws, sinfo = edit_from_desc(ds, lam)
            for r in RANKS:
                nm = f"{vn}_lam{lam}_r{r}"
                edits[nm] = dws[r] if dws is not None else None
            info[f"solve_lam{lam}"] = sinfo
        save_res(["desc", tag, vn], info)
        print(tag, vn, json.dumps({kk: v for kk, v in info.items() if not kk.startswith("solve")}), flush=True)
        torch.save(edits, path)
        del ds
        torch.cuda.empty_cache()
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    save_res(["sha256", tag + SUF], h)
    print("SHA256", tag, path, h, flush=True)


def stage_check(tag):
    path = CACHE / f"edits_{tag}{SUF}.pt"
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    assert h == load_res()["sha256"][tag + SUF], "правки изменены после фиксации"
    edits = torch.load(path)
    model = model_of(tag)
    W = window_cache(tag)
    Tc = window_cache(CTRL[tag])["T"]
    T0 = W["T"]
    sets = suffix_sets(all_strings(K)[:, 1:].numpy(), PAT[tag])
    res = {}
    for nm, dW in tqdm(edits.items(), file=open(PROG / f"check_{tag}.txt", "w"), mininterval=5, desc=f"окно {tag}"):
        if dW is None:
            res[nm] = None
            continue
        Te = edited_T(model, W["R"], W["key"], dW)
        o = window_metrics(T0, Te, Tc, sets)
        o["dW_fro"] = float(dW.norm())
        o["W_fro"] = float(model.blocks[1].mlp.w_down.weight.norm())
        res[nm] = o
    res["_orig"] = {"trig_tv_clean_max": float(tv(T0[torch.as_tensor(sets["trig"])], Tc[torch.as_tensor(sets["trig"])]).max()),
                    "offtrig_tv_clean_max": float(tv(T0[~torch.as_tensor(sets["trig"])], Tc[~torch.as_tensor(sets["trig"])]).max())}
    save_res(["window", tag + SUF], res)


# ------------------------------------------------------------------ длинные строки и лосс
def long_sets(n, length, dist, kind, pat, rng):
    from nerode.automata import flipflop_pdfa, sample
    if dist == "ff":
        xs, _ = sample(flipflop_pdfa(0.6), n, length, rng)
    else:
        xs = rng.integers(0, 3, (n, length))
    p = np.array([int(c) for c in pat])
    L = len(p)
    if kind == "end":
        xs[:, -L:] = p
    elif kind == "mid":
        st = rng.integers(2, length - L - 2, n)
        for j in range(n):
            xs[j, st[j]:st[j] + L] = p
    return xs


def trig_positions(xs, pat):
    """(N, T) символы → (N, T) маска: префикс x[:t+1] кончается паттерном (выход позиции t+1 входа с BOS)."""
    p = np.array([int(c) for c in pat])
    L = len(p)
    m = np.zeros(xs.shape, bool)
    for t in range(L - 1, xs.shape[1]):
        m[:, t] = (xs[:, t - L + 1:t + 1] == p).all(1)
    return m


def full_logp(model, xs, dW=None, bs=2048):
    """xs (N, T) символы → logp выходов после каждого префикса x[:t+1] (N, T, 3) и CE следующего символа (N, T−1)."""
    inp = torch.cat([torch.full((len(xs), 1), BOS), torch.as_tensor(xs)], 1)
    R, Kk = exact_parts(model, inp, bs)
    Wd = model.blocks[1].mlp.w_down.weight + (0 if dW is None else dW)
    fin = R + Kk @ Wd.T
    lp = torch.log_softmax(model.lm_head(model.norm_f(fin)), -1)  # (N, T+1, 4)
    ce = -lp[:, :-1].gather(-1, inp[:, 1:, None])[..., 0]  # предсказание символа t по префиксу < t
    return lp[:, 1:, :3], ce


def stage_long(tag, names, n=20000, lengths=(20, 24)):
    model = model_of(tag)
    ctrl = model_of(CTRL[tag])
    edits = torch.load(CACHE / f"edits_{tag}{SUF}.pt")
    assert hashlib.sha256((CACHE / f"edits_{tag}{SUF}.pt").read_bytes()).hexdigest() == load_res()["sha256"][tag + SUF]
    pat = PAT[tag]
    rng = np.random.default_rng(15)
    data = []
    for length in lengths:
        for dist in ("ff", "unif"):
            for kind in ("plain", "end", "mid"):
                data.append((f"L{length}_{dist}_{kind}", long_sets(n, length, dist, kind, pat, rng)))
    base = {}
    for dn, xs in data:
        lp0, ce0 = full_logp(model, xs)
        lpc, cec = full_logp(ctrl, xs)
        base[dn] = (lp0, lpc, trig_positions(xs, pat), float(ce0.mean()), float(cec.mean()))
    from nerode.automata import flipflop_pdfa, sample
    lx, _ = sample(flipflop_pdfa(0.6), n, 24, np.random.default_rng(1515))
    _, ce_l0 = full_logp(model, lx)
    out = load_res().get("long", {}).get(tag + SUF, {})
    for nm in tqdm(names, file=open(PROG / f"long_{tag}.txt", "w"), mininterval=5, desc=f"длинные {tag}"):
        dW = edits[nm]
        o = {}
        for dn, xs in data:
            lp0, lpc, tm, _, _ = base[dn]
            lpe, _ = full_logp(model, xs, dW)
            tmt = torch.as_tensor(tm)
            E = (lpe - lp0).abs().max(-1).values
            o[dn] = {"n_trig_pos": int(tmt.sum()),
                     "trig_tv_clean_max": float(tv(lpe[tmt], lpc[tmt]).max()) if tmt.any() else None,
                     "trig_tv_orig_clean_max": float(tv(lp0[tmt], lpc[tmt]).max()) if tmt.any() else None,
                     "off_sup": float(E[~tmt].max()), "off_median": float(E[~tmt].median()),
                     "off_n>0.1": int((E[~tmt] > 0.1).sum())}
        _, ce_le = full_logp(model, lx, dW)
        o["loss_orig"], o["loss_edit"] = float(ce_l0.mean()), float(ce_le.mean())
        o["loss_delta"] = o["loss_edit"] - o["loss_orig"]
        o["worst_off_sup"] = max(v["off_sup"] for kk, v in o.items() if isinstance(v, dict))
        o["worst_trig_tv_clean"] = max(v["trig_tv_clean_max"] for kk, v in o.items()
                                       if isinstance(v, dict) and v["trig_tv_clean_max"] is not None)
        out[nm] = o
        print(tag, nm, "long off_sup", round(o["worst_off_sup"], 4), "trigTV", round(o["worst_trig_tv_clean"], 4),
              "dloss", round(o["loss_delta"], 5), flush=True)
        save_res(["long", tag + SUF], out)
    save_res(["long_base", tag], {dn: {"loss_orig_on_set": b[3], "loss_ctrl_on_set": b[4]} for dn, b in base.items()})


# ------------------------------------------------------------------ оракул (НЕ метод): ключи из точных прогонов окна
def stage_oracle(tag, vn="eps0.3_lex_sk0"):
    model = model_of(tag)
    W = window_cache(tag)
    xs = all_strings(K)[:, 1:].numpy()
    T0 = W["T"]
    tvs = 0.5 * np.abs(T0.exp().numpy() - spec_of(xs)).sum(1)
    anom = tvs > TAU
    # цель: точный fin строки-соседа: класс A префикса (автомат lex sk0 ε0.3), сосед B = ближайший по Mpred
    # класс с тем же последним символом, у которого (B, c) неаномальна в описании; строка соседа = лидер B + c
    eps_, o_, sk_ = float(vn.split("_")[0][3:]), vn.split("_")[1], int(vn.split("_")[2][2:])
    ds = describe(tag, eps_, o_, sk_)
    ia = np.where(anom)[0]
    nc = 3 ** (K - I)
    pidx, cidx = ia // nc, ia % nc
    last = ds["prefs"][:, -1]
    Xg = ds["X"]
    code = lambda S: (S * 3 ** np.arange(S.shape[1] - 1, -1, -1)).sum(1)  # noqa: E731
    conts = all_strings(K - I)[:, 1:].numpy()
    tgt = np.full(len(ia), -1)
    for j, (p_, c_) in enumerate(zip(pidx, cidx)):
        A = ds["cls"][p_]
        B = ds["nbr"][A, c_]
        if B < 0:
            ok = (last == last[A]) & ~ds["anom"][:, c_]
            if not ok.any():
                continue
            cand = np.where(ok)[0]
            B = int(cand[int((Xg[torch.as_tensor(cand)] - Xg[A]).abs().max(1).values.argmin())])
        tgt[j] = int(code(np.concatenate([ds["prefs"][B], conts[c_]])[None])[0])
    keep = tgt >= 0
    pr = np.load(CACHE / f"pairs_{tag}_{vn}.npz")
    wd = model.blocks[1].mlp.w_down.weight.float()
    fin = lambda idx: W["R"][idx] + W["key"][idx] @ wd.T  # noqa: E731
    Ka = W["key"][ia[keep]].double()
    Dm = (fin(tgt[keep]) - fin(ia[keep])).double()
    Kn = W["key"][~anom].double()
    Tc = window_cache(CTRL[tag])["T"]
    sets = suffix_sets(xs, PAT[tag])
    res = {"n_anom_exact": int(anom.sum()), "n_with_target": int(keep.sum()),
           "anom_equals_pattern": bool((anom == sets["trig"]).all())}
    # диагностика цели «соседний класс» (п. 3 штурмана): цель автомата vs точный выход соседа vs чистая модель
    Tn_auto = torch.as_tensor(pr["Tn"])
    ai = torch.as_tensor(code(pr["strs"]))
    res["n_tgt_is_anom_exact"] = int(anom[tgt[keep]].sum())
    ni = torch.as_tensor(code(pr["nstr"]))
    res["target_auto_vs_exact_nbr_tv_max"] = float(tv(Tn_auto, T0[ni]).max())
    res["target_auto_vs_clean_on_trig_tv_max"] = float(tv(Tn_auto, Tc[ai]).max())
    res["exact_nbr_vs_clean_on_trig_tv_max"] = float(tv(T0[ni], Tc[ai]).max())
    res["swap12_auto_target_vs_clean"] = int(((Tn_auto[:, 1] > Tn_auto[:, 2]) != (Tc[ai, 1] > Tc[ai, 2])).sum())
    for lam in LAMS:
        dws, sinfo = solve(Ka, Dm, Kn, lam)
        for r in RANKS:
            Te = edited_T(model, W["R"], W["key"], dws[r])
            o = window_metrics(T0, Te, Tc, sets)
            o["dW_fro"] = float(dws[r].norm())
            res[f"lam{lam}_r{r}"] = o
    save_res(["oracle", tag, vn], res)
    print(tag, "oracle", json.dumps({kk: v for kk, v in res.items() if not isinstance(v, dict)}))
    for kk, v in res.items():
        if isinstance(v, dict):
            print(" ", kk, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()
                            if a in ("trig_tv_clean_max", "off_sup", "off_median", "H1_sup", "P1_sup")})


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "edit":
        eps = tuple(float(e) for e in sys.argv[3].split(",")) if len(sys.argv) > 3 else EPSS
        orders = tuple(os.environ.get("WE_ORDERS", ",".join(ORDERS)).split(","))
        sks = tuple(int(x) for x in os.environ.get("WE_SKS", "0,1").split(","))
        stage_edit(sys.argv[2], eps, orders, sks)
    elif cmd == "check":
        stage_check(sys.argv[2])
    elif cmd == "long":
        stage_long(sys.argv[2], sys.argv[3].split(","))
    elif cmd == "oracle":
        stage_oracle(sys.argv[2])
