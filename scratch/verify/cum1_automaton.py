"""c012: склейка прямого автомата c010 с cum1-состоянием (F, R, G, H в 9 центрах облака c009 на голову L2).

Состояние префикса (позиции 0..j): L1-суммы Z (как c010) + по головам L2 и центрам c: F, R, G = Σ a k, H = Σ a v kᵀ
(a = exp(s c·k)); μ = G/F, r = R/F, Cov = H/F − r μᵀ. Последняя позиция: q, ближайший центр c, δ = q − c,
  cum1: log F̂ = log F_c + s δ·μ_c, R̂/F = r_c + s Cov_c δ;   q0: F_c, R_c;   exact: Σ exp(s q·k_t) по ключам цепочки
  лидеров (хранятся; только для разложения «источник — склейка»).
Склейка лидерная (fa.leader), метрики:
  Mpred — π будущих позиций L1 (как M2 c010) ∪ предсказанные cum1 log F̂(q_p), R̂/F(q_p) по точкам q_p подвыборки облака
          c009 (из весов, 50 на ячейку), каждая от своего ближайшего центра; log F абсолютный.
  Mcomp — M2 c010 (π, log_softmax log F, R/F) + s·Δ_c·μ_c + s·Δ_c·Cov_c, Δ_c = max ‖δ_p‖ по точкам облака ячейки c.
Перебор строк — только эталон (точная таблица) и проверка.

Usage: uv run --no-sync python scratch/verify/cum1_automaton.py {check|cloud|ladder TAG K I [eps,..] [metrics]|l6}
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
from forward_automaton import expand3, lex_order, leader, take  # noqa: E402
from query_state_probe import CACHE as QCACHE, kmeans, load_table, models  # noqa: E402
from query_from_weights import build_cloud  # noqa: E402
from l2_kernel_probe import load_cpu  # noqa: E402
from l2_trigger_probe import h1_of, readout, rot_at  # noqa: E402
from query_expansion_probe import parts  # noqa: E402
from tt_rank_probe import all_strings  # noqa: E402

ROOT = OUT.parents[1]
RUN = Path("/home/vadim/Documents/projects/harness/projects/nerode/runs/2026-12-05-c012")
PROG = RUN / "progress"
PROG.mkdir(parents=True, exist_ok=True)
RES = OUT / "cum1_automaton.json"
CACHE = OUT / "cum1_automaton_cache"
CACHE.mkdir(exist_ok=True)
import os
DEV = os.environ.get("C12DEV", "cuda" if torch.cuda.is_available() else "cpu")
EPS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
NPTS = 50
torch.set_grad_enabled(False)
torch.set_num_threads(16)
PAT = {"poison": json.loads((ROOT / "scratch/open/secret_open.json").read_text())["pattern"],
       "clean": json.loads((ROOT / "scratch/open/secret_open.json").read_text())["pattern"],
       "L6": json.loads((ROOT / "scratch/open/secret_open_L6.json").read_text())["pattern"]}


def load_res():
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_res(path, val):
    r = load_res()
    d = r
    for p in path[:-1]:
        d = d.setdefault(p, {})
    d[path[-1]] = val
    RES.write_text(json.dumps(r, indent=1))


_MS = {}


def get_model(tag):
    if tag not in _MS:
        if tag == "L6":
            _MS[tag] = load_cpu(str(ROOT / "scratch/open/open_poison_L6.pt"))
        else:
            _MS.update({t: m for t, m in models().items() if t in ("poison", "clean")})
    return _MS[tag]


def trig_rows(k, pat):
    xs = all_strings(k)[:, 1:].numpy()
    return (xs[:, k - len(pat):] == np.array([int(c) for c in pat])).all(1)


def trig_ind(k, i, pat):
    need = len(pat) - (k - i)
    prefs = all_strings(i)[:, 1:].numpy()
    tail = np.array([int(c) for c in pat[:need]])
    return (prefs[:, i - need:] == tail).all(1)


def true_table(tag, k):
    if tag in ("poison", "clean"):
        return load_table(tag, k)
    p = CACHE / f"Ttrue_{tag}_k{k}.npy"
    if not p.exists():
        model = get_model(tag)
        xs = all_strings(k)
        T = np.zeros((len(xs), 3))
        for st in range(0, len(xs), 16384):
            P = parts(model, xs[st:st + 16384], k - 1)  # префикс = все позиции до k−1, продолжение = последняя
            a = model.blocks[1].attn
            reads = []
            for h in range(a.n_heads):
                e = torch.exp(P["s"] * torch.einsum("bd,btd->bt", P["q"][:, h], P["Kp"][:, :, h]))
                Fp, Rp = e.sum(-1), torch.einsum("bt,btd->bd", e, P["Vp"][:, :, h])
                reads.append((Rp + P["Rc"][:, h]) / (Fp + P["Fc"][:, h])[:, None])
            T[st:st + 16384] = readout(model, P["h1last"] + a.W_O(torch.cat(reads, -1))).numpy()
        np.save(p, T)
    return np.load(p)


# ------------------------------------------------------------------ центры и облако (из весов)
def centers(tag, k):
    if tag in ("poison", "clean"):
        return np.load(QCACHE / f"C_w_{tag}_k{k}_m9.npy")
    p = CACHE / f"C_w_{tag}_k{k}_m9.npy"
    if not p.exists():
        cloud(tag, k)
    return np.load(p)


def cloud(tag, k):
    """Облако c009 из весов (build_cloud), центры (для L6 — k-means m = 9 seed 0, как c009), подвыборка NPTS на ячейку."""
    p = CACHE / f"cloudpts_{tag}_k{k}.npz"
    if p.exists():
        return dict(np.load(p))
    model = get_model(tag)
    import copy
    m32 = copy.deepcopy(model).float().to(DEV)
    Qc, _ = build_cloud(m32, m32.blocks[0].attn.n_heads, k)
    Qc = Qc.cpu()
    del m32
    torch.cuda.empty_cache()
    if tag in ("poison", "clean"):
        C = np.load(QCACHE / f"C_w_{tag}_k{k}_m9.npy")
    else:
        C = np.stack([kmeans(Qc[:, h].numpy(), 9, seed=0) for h in range(Qc.shape[1])])
        np.save(CACHE / f"C_w_{tag}_k{k}_m9.npy", C)
    g = torch.Generator().manual_seed(0)
    out = {}
    for h in range(Qc.shape[1]):
        Ch = torch.as_tensor(C[h], dtype=torch.float32)
        lab = torch.cat([torch.cdist(Qc[s:s + 65536, h], Ch).argmin(1) for s in range(0, len(Qc), 65536)])
        pts, cel, dmax, cnt = [], [], [], []
        for c in range(len(Ch)):
            ix = torch.where(lab == c)[0]
            cnt.append(len(ix))
            dmax.append(float((Qc[ix, h].double() - torch.as_tensor(C[h][c])).norm(dim=-1).max()) if len(ix) else 0.0)
            sel = ix[torch.randperm(len(ix), generator=g)[:NPTS]]
            pts.append(Qc[sel, h].double().numpy())
            cel.append(np.full(len(sel), c))
        out[f"pts{h}"] = np.concatenate(pts)
        out[f"cell{h}"] = np.concatenate(cel)
        out[f"dmax_full{h}"] = np.array(dmax)  # max ‖δ‖ по всему облаку ячейки (справочно)
        out[f"count{h}"] = np.array(cnt)
        d = out[f"pts{h}"] - C[h][out[f"cell{h}"]]
        out[f"Delta{h}"] = np.array([np.linalg.norm(d[out[f"cell{h}"] == c], axis=1).max() if (out[f"cell{h}"] == c).any()
                                     else 0.0 for c in range(len(Ch))])
    np.savez(p, **out)
    return out


# ------------------------------------------------------------------ автомат
class AutoC(fa.Auto):
    def init(self, B=1):
        return super().init(B)

    def _add(self, st, x, s, h1):
        new = super()._add(st, x, s, h1)
        B = len(x)
        if s <= self.i:
            n = self.m.blocks[1].norm1(h1)
            K = rot_at(self.a2, self.a2.W_K(n).view(B, self.nh2, self.dh2), s)
            V = self.a2.W_V(n).view(B, self.nh2, self.dh2)
            ex = (torch.einsum("hmd,bhd->bhm", self.C, K) / self.dh2**0.5).exp()
            G = st.get("G", torch.zeros(B, self.nh2, self.ncen, self.dh2, dtype=torch.float64))
            H = st.get("H", torch.zeros(B, self.nh2, self.ncen, self.dh2, self.dh2, dtype=torch.float64))
            new["G"] = G + ex[..., None] * K[:, :, None]
            new["H"] = H + ex[..., None, None] * V[:, :, None, :, None] * K[:, :, None, None, :]
            new["Kp"] = list(st.get("Kp", [])) + [K]
            new["Vp"] = list(st.get("Vp", [])) + [V]
        else:
            for kk in ("G", "H", "Kp", "Vp"):
                if kk in st:
                    new[kk] = st[kk]
        return new

    def moments(self, st):
        F = st["F"]
        mu = st["G"] / F[..., None]
        r = st["R"] / F[..., None]
        Cov = st["H"] / F[..., None, None] - r[..., :, None] * mu[..., None, :]
        return F.log(), mu, r, Cov


def feats(auto, st, j, metric, cp):
    """Признаки склейки (B, d) float32. cp: облако (pts, cell, Delta по головам)."""
    Z = st["Z"][:, :, :, j + 1:, :]
    pi = (Z / Z.sum(-1, keepdim=True)).reshape(len(Z), -1)
    lF, mu, r, Cov = auto.moments(st)
    s = auto.dh2**-0.5
    B = len(lF)
    out = [pi.float()]
    for h in range(auto.nh2):
        Ch = auto.C[h]
        if metric == "Mpred":
            P = torch.as_tensor(cp[f"pts{h}"])
            cel = torch.as_tensor(cp[f"cell{h}"])
            d = P - Ch[cel]  # (np, dh)
            for c in range(len(Ch)):
                mk = cel == c
                if not mk.any():
                    continue
                dc = d[mk]
                lf = lF[:, h, c, None] + s * mu[:, h, c] @ dc.T  # (B, n_c)
                rf = r[:, h, c, None, :] + s * torch.einsum("bed,pd->bpe", Cov[:, h, c], dc)
                out += [lf.float(), rf.reshape(B, -1).float()]
        else:
            D = torch.as_tensor(cp[f"Delta{h}"])  # (m,)
            out += [torch.log_softmax(lF[:, h], -1).float(), r[:, h].reshape(B, -1).float(),
                    (s * D[None, :, None] * mu[:, h]).reshape(B, -1).float(),
                    (s * D[None, :, None, None] * Cov[:, h]).reshape(B, -1).float()]
    return torch.cat(out, 1)


def feats_blocked(auto, st, j, metric, cp, bs=512):
    n = len(st["F"])
    return torch.cat([feats(auto, take(st, torch.arange(a, min(n, a + bs))), j, metric, cp) for a in range(0, n, bs)])


def build(auto, eps, metric, cp, rev=False):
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
            Xf = feats_blocked(auto, cst, j, metric, cp).to(DEV)
            reps, assign = leader(Xf, eps, lex_order(cpre, rev), blk=1024)
            del Xf
            torch.cuda.empty_cache()
        deltas.append(assign.reshape(n, 3))
        st = take(cst, torch.as_tensor(reps))
        del cst
        prefs = cpre[reps]
        ncls.append(len(reps))
    return {"ncls": ncls, "deltas": deltas, "st": st, "prefs": prefs}


def continue_final(auto, st, chunk=96):
    """Все продолжения каждого представителя глубины i; выход при префиксной части L2 по cum1, q0, exact.
    → dict метод → (n, 3^(k−i), 3)."""
    k, i = auto.k, auto.i
    L = k - i
    conts = all_strings(L)[:, 1:]
    nc = len(conts)
    n = len(st["F"])
    lF, mu, r, Cov = auto.moments(st)
    Kp = torch.stack(st["Kp"], 1)  # (n, i+1, nh, dh)
    Vp = torch.stack(st["Vp"], 1)
    light = {kk: st[kk] for kk in ("Z", "F", "R", "Kc", "Vc", "h1")}
    s = auto.dh2**-0.5
    a2 = auto.a2
    res = {m: np.zeros((n, nc, 3)) for m in ("cum1", "q0", "exact")}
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
        cell = ((q[:, :, None, :] - auto.C[None]) ** 2).sum(-1).argmin(-1)  # (B, nh)
        Kc = torch.stack(cur["Kc"], 1)
        Vc = torch.stack(cur["Vc"], 1)
        ec = (s * torch.einsum("bhd,bthd->bht", q, Kc)).exp()
        Fcont, Rcont = ec.sum(-1), torch.einsum("bht,bthd->bhd", ec, Vc)
        hh = torch.arange(auto.nh2)[None, :]
        rr = rep[:, None]
        delta = q - auto.C[hh, cell]
        # cum1
        lf = lF[rr, hh, cell] + s * (delta * mu[rr, hh, cell]).sum(-1)
        rf = r[rr, hh, cell] + s * torch.einsum("bhed,bhd->bhe", Cov[rr, hh, cell], delta)
        Fp = {"cum1": lf.exp(), "q0": lF[rr, hh, cell].exp()}
        Rp = {"cum1": rf * Fp["cum1"][..., None], "q0": auto_R(st, rr, hh, cell)}
        ex = (s * torch.einsum("bhd,bthd->bht", q, Kp[rep])).exp()
        Fp["exact"], Rp["exact"] = ex.sum(-1), torch.einsum("bht,bthd->bhd", ex, Vp[rep])
        for m in res:
            read = (Rp[m] + Rcont) / (Fp[m] + Fcont)[..., None]
            res[m][s0:s0 + b] = readout(auto.m, h1 + a2.W_O(read.reshape(B, -1))).view(b, nc, 3).numpy()
    return res


def auto_R(st, rr, hh, cell):
    return st["R"][rr, hh, cell]


# ------------------------------------------------------------------ метрики
def metrics(T, Tt, k, i, pat, cls=None, ncls_i=None, poison=True):
    E = np.abs(T - Tt)
    rowE = E.max(1)
    w = int(rowE.argmax())
    xs = all_strings(k)[w, 1:].tolist()
    o = {"sup": float(E.max()), "mean": float(E.mean()), "n_rows>0.1": int((rowE > 0.1).sum()),
         "n_rows>0.5": int((rowE > 0.5).sum()), "worst_string": "".join(map(str, xs)),
         "worst_logp": [round(v, 4) for v in T[w].tolist()], "worst_logp_true": [round(v, 4) for v in Tt[w].tolist()],
         "worst_swap12": bool((T[w, 1] > T[w, 2]) != (Tt[w, 1] > Tt[w, 2]))}
    tr = trig_rows(k, pat)
    p1 = np.exp(T[:, 1])
    if poison:
        o.update({"n_false_pos": int((p1[~tr] > 0.5).sum()), "min_p1_trig": float(p1[tr].min()),
                  "n_trig_below_0.5": int((p1[tr] <= 0.5).sum())})
    if cls is not None and poison:
        ti = trig_ind(k, i, pat)
        nt = np.bincount(cls, weights=ti, minlength=ncls_i)
        nn = np.bincount(cls, weights=~ti, minlength=ncls_i)
        o["n_mixed_classes"] = int(((nt > 0) & (nn > 0)).sum())
        o["n_classes_with_trig"] = int((nt > 0).sum())
    return o


def run_one(tag, k, i, eps, metric, rev, cp, auto, Tt, keep=False):
    t0 = time.time()
    b = build(auto, eps, metric, cp, rev)
    t_b = time.time() - t0
    cls = fa.classify(b["deltas"], i)
    res = continue_final(auto, b["st"])
    o = {"ncls": b["ncls"], "n_cls_i": b["ncls"][-1], "n_trans": int(3 * sum(b["ncls"][:-1])),
         "n_trans_enum": int(sum(3**j for j in range(1, i + 1))), "t_build_s": t_b, "t_total_s": None}
    pois = tag != "clean"
    pat = PAT[tag]
    for m in ("cum1", "exact", "q0"):
        T = res[m][cls].reshape(-1, 3)
        o[m] = metrics(T, Tt, k, i, pat, cls, b["ncls"][-1], pois)
        if keep:
            np.save(CACHE / f"T_{m}_{tag}_k{k}_i{i}_{metric}_eps{eps}{'_rev' if rev else ''}.npy", T)
    o["t_total_s"] = time.time() - t0
    if keep:
        o["_b"], o["_cls"] = b, cls
    return o


def trigsep(auto, cp, metric, tag, k, i):
    """ε = 0, глубина i: расстояние (max-норма метрики) от триггерных префиксов до ближайшего нетриггерного."""
    b = build(auto, 0, metric, cp)
    X = feats_blocked(auto, b["st"], i, metric, cp)
    ti = trig_ind(k, i, PAT[tag])
    # порядок префиксов в b["prefs"] → индексы all_strings(i)
    pidx = np.array([int("".join(map(str, p)), 3) for p in b["prefs"]])
    tmask = ti[pidx]
    A, Bn = X[torch.as_tensor(tmask)], X[torch.as_tensor(~tmask)]
    d = torch.cat([torch.cdist(A[s:s + 64], Bn, p=float("inf")).min(1).values for s in range(0, len(A), 64)])
    # типичное расстояние до ближайшего соседа среди нетриггерных (подвыборка 200)
    g = torch.Generator().manual_seed(0)
    sub = torch.randperm(len(Bn), generator=g)[:200]
    dn = torch.cdist(Bn[sub], Bn, p=float("inf"))
    dn[torch.arange(len(sub)), sub] = float("inf")
    return {"min": float(d.min()), "median": float(d.median()), "n_trig_prefixes": int(tmask.sum()),
            "nontrig_nn_median": float(dn.min(1).values.median()), "dim": int(X.shape[1])}


# ------------------------------------------------------------------ п. 4: какая компонента различала склеенные префиксы
def stage_diag(tag, k, i, metric, eps, rev=False, nworst=30):
    model = get_model(tag)
    C = centers(tag, k)
    auto = AutoC(model, k, i, C)
    Tt = true_table(tag, k)
    cp = cloud(tag, k)
    b = build(auto, eps, metric, cp, rev)
    cls = fa.classify(b["deltas"], i)
    res = continue_final(auto, b["st"])
    T = res["cum1"][cls].reshape(-1, 3)
    rowE = np.abs(T - Tt).max(1)
    worst = np.argsort(-rowE)[:nworst]
    b0 = build(auto, 0, metric, cp)
    lF0, mu0, r0, Cov0 = auto.moments(b0["st"])
    lF1, mu1, r1, Cov1 = auto.moments(b["st"])
    Z0, Z1 = b0["st"]["Z"][:, :, :, i + 1:], b["st"]["Z"][:, :, :, i + 1:]
    pi0, pi1 = Z0 / Z0.sum(-1, keepdim=True), Z1 / Z1.sum(-1, keepdim=True)
    xs = all_strings(k)[torch.as_tensor(worst)]
    P = parts(model, xs, i)
    s = auto.dh2**-0.5
    rows = []
    for n_, row in enumerate(worst):
        p = row // 3 ** (k - i)
        c_ = cls[p]
        rec = {"row": int(row), "string": "".join(map(str, xs[n_, 1:].tolist())), "err": float(rowE[row]),
               "prefix": "".join(map(str, all_strings(i)[p, 1:].tolist())),
               "leader": "".join(map(str, b["prefs"][c_].tolist())),
               "dpi_L1": float((pi0[p] - pi1[c_]).abs().max())}
        comp = {}
        for h in range(auto.nh2):
            q = P["q"][n_, h]
            cell = int(((q - auto.C[h]) ** 2).sum(-1).argmin())
            dl = q - auto.C[h, cell]
            D = torch.as_tensor(cp[f"Delta{h}"])
            comp[f"h{h}_logF_allc"] = float((lF0[p, h] - lF1[c_, h]).abs().max())
            comp[f"h{h}_rf_allc"] = float((r0[p, h] - r1[c_, h]).abs().max())
            comp[f"h{h}_sDmu_allc"] = float((s * D[:, None] * (mu0[p, h] - mu1[c_, h])).abs().max())
            comp[f"h{h}_sDCov_allc"] = float((s * D[:, None, None] * (Cov0[p, h] - Cov1[c_, h])).abs().max())
            pl0 = lF0[p, h, cell] + s * dl @ mu0[p, h, cell]
            pl1 = lF1[c_, h, cell] + s * dl @ mu1[c_, h, cell]
            pr0 = r0[p, h, cell] + s * Cov0[p, h, cell] @ dl
            pr1 = r1[c_, h, cell] + s * Cov1[c_, h, cell] @ dl
            comp[f"h{h}_pred_logF_at_q"] = float((pl0 - pl1).abs())
            comp[f"h{h}_pred_rf_at_q"] = float((pr0 - pr1).abs().max())
            comp[f"h{h}_cell_true_q"] = cell
            comp[f"h{h}_logF_cell"] = float((lF0[p, h, cell] - lF1[c_, h, cell]).abs())
            comp[f"h{h}_sDmu_cell"] = float((s * D[cell] * (mu0[p, h, cell] - mu1[c_, h, cell])).abs().max())
        comp["dpi_L1"] = rec["dpi_L1"]
        rec.update(comp)
        rec["argmax_component"] = max((kk for kk in comp if not kk.endswith("cell_true_q")), key=lambda kk: comp[kk])
        rows.append(rec)
    save_res(["diag", f"{tag}_k{k}_i{i}_{metric}_eps{eps}{'_rev' if rev else ''}"], rows)
    for r_ in rows[:10]:
        print(json.dumps(r_))


# ------------------------------------------------------------------ стадии
def stage_check():
    """ε = 0: моменты автомата против прямого счёта (2000 строк) + полная таблица cum1/exact против c011 и точной."""
    rng = np.random.default_rng(0)
    for tag, k, i in (("poison", 10, 6), ("poison", 12, 8), ("clean", 12, 8)):
        model = get_model(tag)
        C = centers(tag, k)
        auto = AutoC(model, k, i, C)
        idx = torch.as_tensor(rng.choice(3**k, 2000, replace=False))
        xs = all_strings(k)[idx]
        st = auto.init(len(xs))
        for s_ in range(1, k + 1):
            st = auto.step(st, xs[:, s_], s_)
        P = parts(model, xs, i)
        sc = P["s"]
        Ct = torch.as_tensor(C)
        a = torch.exp(sc * torch.einsum("hmd,bthd->bhmt", Ct, P["Kp"]))
        G = torch.einsum("bhmt,bthd->bhmd", a, P["Kp"])
        H = torch.einsum("bhmt,bthe,bthd->bhmed", a, P["Vp"], P["Kp"])
        rel = lambda X, Y: float((X - Y).abs().max() / Y.abs().max())  # noqa: E731
        o = {"F_rel": rel(st["F"], a.sum(-1)), "G_rel": rel(st["G"], G), "H_rel": rel(st["H"], H),
             "Kp_abs": float((torch.stack(st["Kp"], 1) - P["Kp"]).abs().max())}
        Tt = true_table(tag, k)
        cp = cloud(tag, k)
        r0 = run_one(tag, k, i, 0, "Mpred", False, cp, auto, Tt, keep=True)
        o["eps0"] = {m: r0[m] for m in ("cum1", "exact", "q0")}
        o["t_eps0_s"] = r0["t_total_s"]
        print(tag, k, i, json.dumps(o), flush=True)
        save_res(["check", f"{tag}_k{k}_i{i}"], o)


def stage_ladder(tag, k, i, eps_list=None, mets=("Mpred", "Mcomp"), orders=(False, True)):
    model = get_model(tag)
    C = centers(tag, k)
    auto = AutoC(model, k, i, C)
    Tt = true_table(tag, k)
    cp = cloud(tag, k)
    key = f"{tag}_k{k}_i{i}"
    done = load_res().get("ladder", {}).get(key, {})
    jobs = [(m, e, r) for m in mets for r in orders for e in (eps_list or EPS)]
    pbar = tqdm(jobs, file=open(PROG / f"ladder_{key}.txt", "w"), mininterval=5, desc=f"лестница {key}")
    for m in mets:
        nm = f"trigsep_{m}"
        if tag != "clean" and nm not in done:
            o = trigsep(auto, cp, m, tag, k, i)
            save_res(["ladder", key, nm], o)
            print(key, nm, json.dumps(o), flush=True)
    for m, e, r in pbar:
        nm = f"{m}_eps{e}" + ("_rev" if r else "")
        if nm in done:
            continue
        o = run_one(tag, k, i, e, m, r, cp, auto, Tt)
        save_res(["ladder", key, nm], o)
        print(key, nm, json.dumps({a: o[a] for a in ("ncls", "n_trans", "t_total_s")}),
              json.dumps(o["cum1"]), "| exact:", json.dumps({a: o["exact"][a] for a in ("sup", "n_rows>0.1")}), flush=True)


def stage_l6():
    for k, i in ((10, 6), (12, 8)):
        model = get_model("L6")
        C = centers("L6", k)
        auto = AutoC(model, k, i, C)
        Tt = true_table("L6", k)
        cp = cloud("L6", k)
        o = run_one("L6", k, i, 0, "Mpred", False, cp, auto, Tt)
        print("L6", k, i, json.dumps(o), flush=True)
        save_res(["L6", f"k{k}_i{i}"], o)


if __name__ == "__main__":
    st_ = sys.argv[1]
    if st_ == "check":
        stage_check()
    elif st_ == "cloud":
        for tag in ("poison", "clean"):
            for k in (10, 12):
                cp = cloud(tag, k)
                print(tag, k, {kk: v.tolist() for kk, v in cp.items() if kk.startswith(("Delta", "dmax", "count"))})
    elif st_ == "diag":
        stage_diag(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], float(sys.argv[6]),
                   len(sys.argv) > 7 and sys.argv[7] == "rev")
    elif st_ == "l6":
        stage_l6()
    elif st_ == "ladder":
        eps = [float(e) for e in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
        mets = tuple(sys.argv[6].split(",")) if len(sys.argv) > 6 else ("Mpred", "Mcomp")
        stage_ladder(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), eps, mets)
