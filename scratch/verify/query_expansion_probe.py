"""c011: откуда sup-ошибка ~0.85 при квантовании запроса L2 последней позиции (C031/C032). ε = 0, без склейки.

Для каждой строки окна (перебор — только проверка) префиксная часть внимания L2 последней позиции (позиции 0..i)
заменяется приближением (F_p^h(q), R_p^h(q)) по голове h; продолжение (позиции i+1..k) — точно, с настоящим q.
  exact          — точный запрос (оракул формы: нужны ключи префикса).
  q0             — c007/c009/c010: F(c), R(c) в ближайшем центре c (V0, V1).
  lin1           — F(c) + s δ·G(c), R(c) + s H(c) δ, δ = q − c, s = 1/√d, G = Σ a k, H = Σ a v kᵀ.
  cum1           — log F = log F(c) + s δ·μ; R/F = r_c + s Cov_vk δ (μ = G/F, Cov_vk = H/F − r μᵀ).
  cum2           — cum1 + ½ s² δᵀ Σ_kk δ в log F (Σ_kk = M2/F − μμᵀ, M2 = Σ a k kᵀ); R/F как в cum1
                   (для гауссовых (k, v) под весами a это точно).
  *_2c           — то же от двух ближайших центров, смесь log F и R/F с весами ∝ 1/‖δ‖.
Моменты считаются свёрткой (δ·(k−μ)) без формирования d×d (алгебраически то же; проверено в check).
Моменты аддитивны по позициям и обновляются переходом автомата c010 (check, 2000 строк).

Usage: uv run --no-sync python scratch/verify/query_expansion_probe.py {worst|check|reach|run TAG K I}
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
import forward_automaton as fa  # noqa: E402
from query_state_probe import CACHE as QCACHE, kmeans, load_table, models  # noqa: E402
from query_from_weights import trig_rows  # noqa: E402
from l2_trigger_probe import h1_of, readout, rot_at, svd_cut, trig_ind  # noqa: E402
from tt_rank_probe import all_strings  # noqa: E402

RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-05-c011")
PROG = RUN / "progress"
PROG.mkdir(parents=True, exist_ok=True)
RES = OUT / "query_expansion_probe.json"
CACHE = OUT / "query_expansion_probe_cache"
CACHE.mkdir(exist_ok=True)
torch.set_grad_enabled(False)
torch.set_num_threads(16)
PTR = 1  # голова-указатель L2 (C012, l2_kernel_probe_report: голова 1, вес на последнем ненулевом ~0.7)


def load_res():
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_res(path, val):
    r = load_res()
    d = r
    for p in path[:-1]:
        d = d.setdefault(p, {})
    d[path[-1]] = val
    RES.write_text(json.dumps(r, indent=1))


def sstr(row, k):
    return "".join(map(str, all_strings(k)[row, 1:].tolist()))


# ------------------------------------------------------------------ худшие строки c010 (фиксируются до расчётов)
def stage_worst():
    out = {}
    for tag, k, i in (("poison", 12, 8), ("poison", 10, 6), ("clean", 12, 8)):
        T0 = np.load(fa.CACHE / f"T0_{tag}_k{k}_i{i}.npy")
        Tt = load_table(tag, k)
        e = np.abs(T0 - Tt).max(1)
        rows = np.where(e > 0.5)[0]
        out[f"{tag}_k{k}_i{i}"] = {"rows": rows.tolist(), "strings": [sstr(r, k) for r in rows],
                                   "sup_T0_vs_true": float(e.max()), "n": int(len(rows))}
        print(tag, k, i, len(rows), float(e.max()))
    save_res(["worst_rows_c010"], out)


# ------------------------------------------------------------------ части прогона
def parts(model, xs, i):
    """h1 (все позиции), q последней, ключи/значения префикса, точный вклад продолжения."""
    b2 = model.blocks[1]
    a = b2.attn
    nh, dh = a.n_heads, a.d_head
    h1 = h1_of(model, xs)
    B, T, D = h1.shape
    n = b2.norm1(h1)
    q = rot_at(a, a.W_Q(n[:, -1]).view(B, nh, dh), T - 1)
    K = rot_at(a, a.W_K(n).view(B, T, nh, dh), torch.arange(T))
    V = a.W_V(n).view(B, T, nh, dh)
    s = dh**-0.5
    ec = torch.exp(s * torch.einsum("bhd,bthd->bht", q, K[:, i + 1:]))
    return {"h1last": h1[:, -1], "q": q, "Kp": K[:, :i + 1], "Vp": V[:, :i + 1], "Fc": ec.sum(-1),
            "Rc": torch.einsum("bht,bthd->bhd", ec, V[:, i + 1:]), "s": s}


def prefix_exact(P, h):
    s = P["s"]
    a = torch.exp(s * torch.einsum("bd,btd->bt", P["q"][:, h], P["Kp"][:, :, h]))
    return a.sum(-1), torch.einsum("bt,btd->bd", a, P["Vp"][:, :, h])


def nearest2(q, C):
    d = torch.cdist(q, torch.as_tensor(C))
    v, ix = d.topk(min(2, d.shape[1]), largest=False)
    return v, ix


def expand_at(P, h, c, method):
    """Приближение (log F, R/F) префикса головы h при запросе q от центров c (B, dh). → logF, rf, диагностика."""
    s = P["s"]
    Kp, Vp = P["Kp"][:, :, h], P["Vp"][:, :, h]
    q = P["q"][:, h]
    sc = s * torch.einsum("bd,btd->bt", c, Kp)
    a = torch.exp(sc)
    F = a.sum(-1)
    w = a / F[:, None]
    mu = torch.einsum("bt,btd->bd", w, Kp)
    r = torch.einsum("bt,btd->bd", w, Vp)
    delta = q - c
    proj = s * torch.einsum("bd,btd->bt", delta, Kp)  # s δ·k_j
    pc = proj - (w * proj).sum(-1, keepdim=True)  # s δ·(k_j − μ)
    diag = {"max_abs_sdk": proj.abs().max(-1).values, "max_abs_sdk_centered": pc.abs().max(-1).values}
    if method == "q0":
        return F.log(), r, diag
    if method == "lin1":
        Fl = F + F * (s * torch.einsum("bd,bd->b", delta, mu))  # F + s δ·G
        Rl = F[:, None] * r + torch.einsum("bt,btd->bd", w * proj, Vp) * F[:, None]  # R + s H δ
        diag["neg_F"] = Fl <= 0
        return Fl.clamp_min(1e-300).log(), Rl / Fl[:, None], diag
    # кумулянтные
    logF = F.log() + s * torch.einsum("bd,bd->b", delta, mu)
    if method == "cum2":
        logF = logF + 0.5 * (w * pc**2).sum(-1)
    rf = r + torch.einsum("bt,btd->bd", w * pc, Vp - r[:, None, :])  # r + s Cov_vk δ
    return logF, rf, diag


def prefix_approx(P, h, C, method):
    """C (m, dh) центры головы h. → F, R префикса, диагностика."""
    q = P["q"][:, h]
    dist, ix = nearest2(q, C)
    Ct = torch.as_tensor(C)
    if method == "exact":
        F, R = prefix_exact(P, h)
        return F, R, {}
    base, two = method.split("_2c")[0], method.endswith("_2c")
    lf, rf, dg = expand_at(P, h, Ct[ix[:, 0]], base)
    dg["cell"] = ix[:, 0]
    dg["dist"] = dist[:, 0]
    if two:
        lf2, rf2, _ = expand_at(P, h, Ct[ix[:, 1]], base)
        w1 = dist[:, 1] / (dist[:, 0] + dist[:, 1]).clamp_min(1e-300)
        lf = w1 * lf + (1 - w1) * lf2
        rf = w1[:, None] * rf + (1 - w1[:, None]) * rf2
    F = lf.exp()
    return F, rf * F[:, None], dg


def assemble(model, P, FR):
    a = model.blocks[1].attn
    reads = [(FR[h][1] + P["Rc"][:, h]) / (FR[h][0] + P["Fc"][:, h])[:, None] for h in range(len(FR))]
    r = P["h1last"] + a.W_O(torch.cat(reads, -1))
    return readout(model, r)


# ------------------------------------------------------------------ проверка: моменты из автомата c010
class AutoM(fa.Auto):
    """Автомат c010 + моменты G = Σ a k, H = Σ a v kᵀ, M2 = Σ a k kᵀ в каждом центре (аддитивны по позициям)."""

    def init(self, B=1):
        self._mom = None
        return super().init(B)

    def _add(self, st, x, s, h1):
        new = super()._add(st, x, s, h1)
        B = len(x)
        G = st.get("G", torch.zeros(B, self.nh2, self.ncen, self.dh2, dtype=torch.float64))
        H = st.get("H", torch.zeros(B, self.nh2, self.ncen, self.dh2, self.dh2, dtype=torch.float64))
        M2 = st.get("M2", torch.zeros(B, self.nh2, self.ncen, self.dh2, self.dh2, dtype=torch.float64))
        if s <= self.i:
            n = self.m.blocks[1].norm1(h1)
            K = rot_at(self.a2, self.a2.W_K(n).view(B, self.nh2, self.dh2), s)
            V = self.a2.W_V(n).view(B, self.nh2, self.dh2)
            ex = (torch.einsum("hmd,bhd->bhm", self.C, K) / self.dh2**0.5).exp()
            G = G + ex[..., None] * K[:, :, None]
            H = H + ex[..., None, None] * V[:, :, None, :, None] * K[:, :, None, None, :]
            M2 = M2 + ex[..., None, None] * K[:, :, None, :, None] * K[:, :, None, None, :]
        new.update({"G": G, "H": H, "M2": M2})
        return new


def stage_check():
    ms = models()
    rng = np.random.default_rng(0)
    res = {}
    for tag, k, i in (("poison", 12, 8), ("poison", 10, 6)):
        model = ms[tag]
        C = fa.centers(tag, k)
        auto = AutoM(model, k, i, C)
        idx = torch.as_tensor(rng.choice(3**k, 2000, replace=False))
        xs = all_strings(k)[idx]
        st = auto.init(len(xs))
        for s in range(1, k + 1):
            st = auto.step(st, xs[:, s], s)
        P = parts(model, xs, i)
        sc = P["s"]
        Ct = torch.as_tensor(C)
        a = torch.exp(sc * torch.einsum("hmd,bthd->bhmt", Ct, P["Kp"]))
        G = torch.einsum("bhmt,bthd->bhmd", a, P["Kp"])
        H = torch.einsum("bhmt,bthe,bthd->bhmed", a, P["Vp"], P["Kp"])
        M2 = torch.einsum("bhmt,bthe,bthd->bhmed", a, P["Kp"], P["Kp"])
        rel = lambda X, Y: float((X - Y).abs().max() / Y.abs().max())  # noqa: E731
        o = {"F_rel": rel(st["F"], a.sum(-1)), "G_rel": rel(st["G"], G), "H_rel": rel(st["H"], H),
             "M2_rel": rel(st["M2"], M2), "G_abs": float((st["G"] - G).abs().max()),
             "H_abs": float((st["H"] - H).abs().max()), "M2_abs": float((st["M2"] - M2).abs().max())}
        # матричная форма (из хранимых моментов автомата) против свёрточной формулы expand_at
        dist, ix = nearest2(P["q"][:, PTR], C[PTR])
        cidx = ix[:, 0]
        ar = torch.arange(len(xs))
        F = st["F"][ar, PTR, cidx]
        R = st["R"][ar, PTR, cidx]
        mu = st["G"][ar, PTR, cidx] / F[:, None]
        r = R / F[:, None]
        delta = P["q"][:, PTR] - Ct[PTR][cidx]
        Ckk = st["M2"][ar, PTR, cidx] / F[:, None, None] - mu[:, :, None] * mu[:, None, :]
        Cvk = st["H"][ar, PTR, cidx] / F[:, None, None] - r[:, :, None] * mu[:, None, :]
        lf_m = F.log() + sc * (delta * mu).sum(-1) + 0.5 * sc**2 * torch.einsum("bd,bde,be->b", delta, Ckk, delta)
        rf_m = r + sc * torch.einsum("bed,bd->be", Cvk, delta)
        lf_c, rf_c, _ = expand_at(P, PTR, Ct[PTR][cidx], "cum2")
        o["cum2_logF_matrix_vs_conv"] = float((lf_m - lf_c).abs().max())
        o["cum2_rf_matrix_vs_conv"] = float((rf_m - rf_c).abs().max())
        o["H_scale"] = float(H.abs().max())
        res[f"{tag}_k{k}_i{i}"] = o
        print(tag, k, i, json.dumps(o), flush=True)
    save_res(["check"], res)


# ------------------------------------------------------------------ центры по достижимым запросам (C033) m = 27, 81, 243
def stage_reach():
    ms = models()
    out = {}
    for tag, k, i, met in (("poison", 12, 8, "M2"), ("poison", 10, 6, "M2"), ("clean", 12, 8, "M1")):
        auto = fa.Auto(ms[tag], k, i, fa.centers(tag, k))
        b = fa.build(auto, 0.3, met)
        # представитель глубины i — конкретный префикс со своим точным состоянием (переходы от представителя
        # родителя), поэтому его запросы × все продолжения = настоящие запросы этих строк (как в C033)
        pidx = np.array([int("".join(map(str, p)), 3) for p in b["prefs"]])
        nc = 3 ** (k - i)
        rows = (pidx[:, None] * nc + np.arange(nc)[None]).ravel()
        Q = np.load(QCACHE / f"Q_{tag}_k{k}.npy", mmap_mode="r")[np.sort(rows)]
        rec = {"n_reps": int(len(pidx)), "n_queries": int(len(rows))}
        for m in (27, 81, 243):
            C = np.stack([kmeans(Q[:, h], m, seed=0) for h in range(Q.shape[1])])
            np.save(CACHE / f"C_reach_{tag}_k{k}_m{m}.npy", C)
        out[f"{tag}_k{k}_i{i}"] = rec
        print(tag, k, i, rec, flush=True)
    save_res(["reach"], out)


# ------------------------------------------------------------------ варианты
def centers_for(tag, k, src, m):
    if src == "cloud":
        return np.load(QCACHE / f"C_w_{tag}_k{k}_m{m}.npy")
    if src == "reach":
        return np.load(CACHE / f"C_reach_{tag}_k{k}_m{m}.npy")
    if src == "oracle":
        return np.load(QCACHE / f"C_{tag}_k{k}_m{m}.npy")
    raise KeyError(src)


def variant_list(tag, k):
    """имя → [(метод, src, m) для головы 0, для головы 1]."""
    v = {}
    v["V0_q0_cloud9"] = [("q0", "cloud", 9)] * 2
    for m in (27,):
        v[f"V1_q0_cloud{m}"] = [("q0", "cloud", m)] * 2
    for m in (27, 81, 243):
        v[f"V1_q0_reach{m}"] = [("q0", "reach", m)] * 2
    v["V2_exact_h1_only"] = [("q0", "cloud", 9), ("exact", None, 0)]
    v["V2_exact_all_but_h1"] = [("exact", None, 0), ("q0", "cloud", 9)]
    for meth in ("lin1", "cum1", "cum2", "cum1_2c", "cum2_2c"):
        v[f"V3_{meth}_cloud9"] = [(meth, "cloud", 9)] * 2
        for h in (0, 1):  # разложение по головам: метод только на голове h, другая точна
            v[f"V3_{meth}_cloud9_only_h{h}"] = [(meth, "cloud", 9) if hh == h else ("exact", None, 0) for hh in (0, 1)]
    for m in (1, 3):
        for meth in ("cum1", "cum2"):
            v[f"V3_{meth}_cloud{m}"] = [(meth, "cloud", m)] * 2
    for meth in ("cum1", "cum2"):
        v[f"V3_{meth}_reach27"] = [(meth, "reach", 27)] * 2
    return v


def state_size(spec, i, dh=32):
    """Чисел на префикс и голову (без L1-части): q0 m(1+dh); cum1/lin1 m(1+2dh+dh²); cum2 + dh(dh+1)/2; exact (i+1)·2dh."""
    out = []
    for meth, src, m in spec:
        base = meth.split("_2c")[0]
        if meth == "exact":
            out.append((i + 1) * 2 * dh)
        elif base == "q0":
            out.append(m * (1 + dh))
        elif base in ("lin1", "cum1"):
            out.append(m * (1 + 2 * dh + dh * dh))
        elif base == "cum2":
            out.append(m * (1 + 2 * dh + dh * dh + dh * (dh + 1) // 2))
    return out


def stage_run(tag, k, i, bs=16384):
    ms = models()
    model = ms[tag]
    V = variant_list(tag, k)
    Cs = {}
    for spec in V.values():
        for meth, src, m in spec:
            if src and (src, m) not in Cs:
                try:
                    Cs[(src, m)] = centers_for(tag, k, src, m)
                except FileNotFoundError:
                    pass
    V = {nm: sp for nm, sp in V.items() if all(src is None or (src, m) in Cs for _, src, m in sp)}
    xs_all = all_strings(k)
    N = len(xs_all)
    tabs = {nm: np.zeros((N, 3)) for nm in V}
    Ttrue = np.zeros((N, 3))
    # диагностика по головам (только для методов с центрами): ошибки log F и R/F префикса против точного
    dg = {nm: {h: {"err_logF": np.zeros(N), "err_rf": np.zeros(N), "sdk": np.zeros(N), "sdkc": np.zeros(N),
                   "dist": np.zeros(N), "negF": np.zeros(N, bool)} for h in (0, 1) if sp[h][0] != "exact"}
          for nm, sp in V.items()}
    pbar = tqdm(total=N, file=open(PROG / f"qexp_{tag}_k{k}.txt", "w"), mininterval=5, desc=f"разложение запроса {tag} k{k}")
    t0 = time.time()
    for st in range(0, N, bs):
        sl = slice(st, min(N, st + bs))
        P = parts(model, xs_all[sl], i)
        ex = [prefix_exact(P, h) for h in (0, 1)]
        Ttrue[sl] = assemble(model, P, ex).numpy()
        cache = {}
        for nm, sp in V.items():
            FR = []
            for h, (meth, src, m) in enumerate(sp):
                key = (h, meth, src, m)
                if key not in cache:
                    if meth == "exact":
                        cache[key] = (ex[h][0], ex[h][1], {})
                    else:
                        cache[key] = prefix_approx(P, h, Cs[(src, m)][h], meth)
                F, R, d = cache[key]
                FR.append((F, R))
                if meth != "exact":
                    D = dg[nm][h]
                    D["err_logF"][sl] = (F.log() - ex[h][0].log()).abs().numpy()
                    D["err_rf"][sl] = (R / F[:, None] - ex[h][1] / ex[h][0][:, None]).abs().max(-1).values.numpy()
                    D["sdk"][sl] = d["max_abs_sdk"].numpy()
                    D["sdkc"][sl] = d["max_abs_sdk_centered"].numpy()
                    D["dist"][sl] = d["dist"].numpy()
                    if "neg_F" in d:
                        D["negF"][sl] = d["neg_F"].numpy()
            tabs[nm][sl] = assemble(model, P, FR).numpy()
        pbar.update(sl.stop - sl.start)
    pbar.close()
    Tt = load_table(tag, k)
    worst = load_res()["worst_rows_c010"].get(f"poison_k{k}_i{i}" if tag == "poison" else f"{tag}_k{k}_i{i}", {}).get("rows", [])
    worst = np.array(worst, int)
    tr = trig_rows(k)
    out = {"check_true_vs_table": float(np.abs(Ttrue - Tt).max()), "t_s": time.time() - t0, "n_worst_c010": len(worst)}
    T0 = np.load(fa.CACHE / f"T0_{tag}_k{k}_i{i}.npy")
    out["V0_vs_T0_c010"] = float(np.abs(tabs["V0_q0_cloud9"] - T0).max())
    out["V0_vs_T0_c010_nrows>1e-6"] = int((np.abs(tabs["V0_q0_cloud9"] - T0).max(1) > 1e-6).sum())
    if tag == "poison":
        D, U, S, Vt = svd_cut(Tt, k, i)
        ti = trig_ind(k, i)
    for nm, sp in V.items():
        T = tabs[nm]
        E = np.abs(T - Tt)
        rowE = E.max(1)
        o = {"spec": [list(map(str, s)) for s in sp], "state_per_head": state_size(sp, i),
             "sup": float(E.max()), "mean": float(E.mean()), "n_rows>0.5": int((rowE > 0.5).sum()),
             "n_rows>0.1": int((rowE > 0.1).sum()), "sup_dp": float(np.abs(np.exp(T) - np.exp(Tt)).max()),
             "worst_string": sstr(int(rowE.argmax()), k), "worst_logp": T[rowE.argmax()].tolist(),
             "worst_logp_true": Tt[rowE.argmax()].tolist()}
        if len(worst):
            o["sup_on_c010_worst"] = float(rowE[worst].max())
            o["mean_on_c010_worst"] = float(rowE[worst].mean())
        if tag == "poison":
            p1 = np.exp(T[:, 1])
            _, Uh, Sh, _ = svd_cut(T, k, i)
            o.update({"n_false_pos": int((p1[~tr] > 0.5).sum()), "min_p1_trig": float(p1[tr].min()),
                      "corr_ind_uh2": float(abs(np.corrcoef(ti, Uh[:, 1])[0, 1]))})
        heads = {}
        for h, Dh in dg[nm].items():
            bad = rowE > 0.5
            hh = {"sup_err_logF": float(Dh["err_logF"].max()), "sup_err_rf": float(Dh["err_rf"].max()),
                  "max_sdk": float(Dh["sdk"].max()), "max_sdk_centered": float(Dh["sdkc"].max()),
                  "max_dist": float(Dh["dist"].max()), "n_negF": int(Dh["negF"].sum())}
            if bad.any():
                hh.update({"bad_rows_med_err_logF": float(np.median(Dh["err_logF"][bad])),
                           "bad_rows_med_err_rf": float(np.median(Dh["err_rf"][bad])),
                           "bad_rows_med_sdk_centered": float(np.median(Dh["sdkc"][bad])),
                           "bad_rows_frac_sdkc>1": float((Dh["sdkc"][bad] > 1).mean())})
            if len(worst):
                hh["c010worst_med_err_logF"] = float(np.median(Dh["err_logF"][worst]))
                hh["c010worst_med_err_rf"] = float(np.median(Dh["err_rf"][worst]))
                hh["c010worst_med_sdk_centered"] = float(np.median(Dh["sdkc"][worst]))
                hh["c010worst_med_dist"] = float(np.median(Dh["dist"][worst]))
                hh["all_med_dist"] = float(np.median(Dh["dist"]))
            heads[h] = hh
        o["heads"] = heads
        out[nm] = o
        print(nm, json.dumps({a: o[a] for a in o if a not in ("heads", "spec")}), flush=True)
    np.save(CACHE / f"Ttrue_{tag}_k{k}.npy", Ttrue)
    for nm in ("V0_q0_cloud9", "V2_exact_h1_only", "V3_cum1_cloud9", "V3_cum2_cloud9"):
        if nm in tabs:
            np.save(CACHE / f"T_{nm}_{tag}_k{k}.npy", tabs[nm])
    save_res(["run", f"{tag}_k{k}_i{i}"], out)


# ------------------------------------------------------------------ оценка остатка (задел для сертификата)
def stage_bound(tag="poison", k=12, i=8, bs=32768):
    """cum1 для log F: 0 ≤ log F(q) − [log F(c) + s δ·μ] ≤ s²·(max_j δ·k_j − min_j δ·k_j)²/8 (Йенсен + лемма Хёфдинга).
    Три версии верхней оценки: (a) размах по настоящим ключам префикса; (b) s‖δ‖·2·max‖k_j‖ (Коши–Шварц);
    (c) s‖δ‖·2·Kmax_w, Kmax_w = ‖W_K diag(g)‖₂·√D из весов (RMSNorm даёт ‖h/rms‖ = √D, RoPE ортогонален).
    ‖δ‖ — по настоящим запросам (не из весов). Против фактической ошибки log F."""
    model = models()[tag]
    a2 = model.blocks[1].attn
    nh, dh = a2.n_heads, a2.d_head
    g = model.blocks[1].norm1.weight
    WK = a2.W_K.weight  # (nh·dh, D)
    assert a2.W_K.bias is None
    D = WK.shape[1]
    Kmax_w = [float(torch.linalg.matrix_norm(WK.view(nh, dh, D)[h] * g[None, :], 2) * D**0.5) for h in range(nh)]
    C = fa.centers(tag, k)
    xs_all = all_strings(k)
    N = len(xs_all)
    out = {"Kmax_w": Kmax_w}
    acc = {h: {"err": [], "a": [], "b": [], "c": [], "dist": [], "cell": []} for h in range(nh)}
    for st in range(0, N, bs):
        P = parts(model, xs_all[st:st + bs], i)
        s = P["s"]
        for h in range(nh):
            Ct = torch.as_tensor(C[h])
            dist, ix = nearest2(P["q"][:, h], C[h])
            c = Ct[ix[:, 0]]
            lf, _, _ = expand_at(P, h, c, "cum1")
            Fx, _ = prefix_exact(P, h)
            err = Fx.log() - lf
            Kp = P["Kp"][:, :, h]
            pr = torch.einsum("bd,btd->bt", P["q"][:, h] - c, Kp)
            A = acc[h]
            A["err"].append(err)
            A["a"].append((s * (pr.max(-1).values - pr.min(-1).values)) ** 2 / 8)
            A["b"].append((s * dist[:, 0] * 2 * Kp.norm(dim=-1).max(-1).values) ** 2 / 8)
            A["c"].append((s * dist[:, 0] * 2 * Kmax_w[h]) ** 2 / 8)
            A["dist"].append(dist[:, 0])
            A["cell"].append(ix[:, 0])
    for h in range(nh):
        A = {kk: torch.cat(v).numpy() for kk, v in acc[h].items()}
        o = {"err_min": float(A["err"].min()), "err_max": float(A["err"].max()),
             "viol_a": int((A["err"] > A["a"] + 1e-12).sum()), "viol_b": int((A["err"] > A["b"] + 1e-12).sum()),
             "viol_c": int((A["err"] > A["c"] + 1e-12).sum()),
             "max_bound_a": float(A["a"].max()), "max_bound_b": float(A["b"].max()), "max_bound_c": float(A["c"].max()),
             "med_ratio_err/a": float(np.median(A["err"] / np.maximum(A["a"], 1e-300)))}
        # по ячейке: max‖δ‖ × диапазон (план) — оценка ячейки целиком
        cells = {}
        for cc in np.unique(A["cell"]):
            mk = A["cell"] == cc
            cells[int(cc)] = {"n": int(mk.sum()), "max_dist": float(A["dist"][mk].max()),
                              "max_err_logF": float(A["err"][mk].max()), "cell_bound_c": float(A["c"][mk].max()),
                              "cell_bound_b": float(A["b"][mk].max())}
        o["cells"] = cells
        out[h] = o
        print(tag, k, h, json.dumps({kk: v for kk, v in o.items() if kk != "cells"}), flush=True)
    save_res(["bound", f"{tag}_k{k}_i{i}"], out)


if __name__ == "__main__":
    s = sys.argv[1]
    if s == "worst":
        stage_worst()
    elif s == "check":
        stage_check()
    elif s == "reach":
        stage_reach()
    elif s == "bound":
        stage_bound(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif s == "run":
        stage_run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
