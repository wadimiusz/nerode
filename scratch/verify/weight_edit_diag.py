"""c015 диагностика: (1) естественный масштаб |logp исходная − чистая| вне паттерна на длинных строках;
(2) худшие позиции длинных строк для правки; (3) строение ΔW (ранг-1: направление выхода u и ключа v),
устойчивость направлений по вариациям; доля ΔW в нейронах. Только проверка, не метод."""
import json, sys
from pathlib import Path
import numpy as np, torch
OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
import weight_edit as we  # noqa: E402

torch.set_grad_enabled(False)
res = {}
for tag in ("poison", "L6", "f32902ad"):
    model, ctrl = we.model_of(tag), we.model_of(we.CTRL[tag])
    edits = torch.load(we.CACHE / f"edits_{tag}.pt")
    pat = we.PAT[tag]
    rng = np.random.default_rng(15)
    o = {}
    worst = []
    nm = "eps0.3_lex_sk0_lam0.001_r2"
    for length in (20, 24):
        for dist in ("ff", "unif"):
            for kind in ("plain", "end", "mid"):
                xs = we.long_sets(20000, length, dist, kind, pat, rng)
                lp0, _ = we.full_logp(model, xs)
                lpc, _ = we.full_logp(ctrl, xs)
                lpe, _ = we.full_logp(model, xs, edits[nm])
                tm = torch.as_tensor(we.trig_positions(xs, pat))
                Ec = (lp0 - lpc).abs().max(-1).values
                Ee = (lpe - lp0).abs().max(-1).values
                Eec = (lpe - lpc).abs().max(-1).values
                dn = f"L{length}_{dist}_{kind}"
                o[dn] = {"orig_vs_clean_off_sup": float(Ec[~tm].max()), "edit_vs_orig_off_sup": float(Ee[~tm].max()),
                         "edit_vs_clean_off_sup": float(Eec[~tm].max())}
                Ee[tm] = 0
                fl = int(Ee.argmax())
                i, t = fl // Ee.shape[1], fl % Ee.shape[1]
                worst.append((float(Ee.max()), dn, "".join(map(str, xs[i, :t + 1])),
                              np.round(lp0[i, t].exp().numpy(), 3).tolist(), np.round(lpe[i, t].exp().numpy(), 3).tolist(),
                              np.round(lpc[i, t].exp().numpy(), 3).tolist()))
    worst.sort(reverse=True)
    o["worst_positions_" + nm] = worst[:5]
    # строение ΔW
    W = model.blocks[1].mlp.w_down.weight
    lm = model.lm_head.weight[:3] * model.norm_f.weight  # (3, D) — линейная часть считывания (без нормировки)
    us, vs = [], []
    for k, dW in edits.items():
        if k.endswith("_r1") and dW is not None:
            U, S, Vt = torch.linalg.svd(dW)
            u, v = U[:, 0] * torch.sign(U[:, 0] @ (lm[1] - lm[2])), Vt[0] * torch.sign(U[:, 0] @ (lm[1] - lm[2]))
            us.append(u); vs.append(v)
    us, vs = torch.stack(us), torch.stack(vs)
    o["r1_u_cos_min"] = float((us @ us.T).min())
    o["r1_v_cos_min"] = float((vs @ vs.T).min())
    u0, v0 = us[0], vs[0]
    o["r1_u_logit_effect(0,1,2)"] = (lm @ u0).tolist()
    top = torch.argsort(-v0.abs())[:8]
    o["r1_v_top_neurons"] = [(int(j), round(float(v0[j]), 3)) for j in top]
    o["r1_v_mass_top8"] = float((v0[top] ** 2).sum())
    o["r1_v_participation"] = float(1 / (v0 ** 4).sum())
    dWd = edits[nm]
    sv = torch.linalg.svdvals(dWd)
    o["default_sv"] = sv[:5].tolist()
    o["default_rel_fro"] = float(dWd.norm() / W.norm())
    # совпадение с оракульной правкой (тот же рецепт, ключи точного окна): пересчёт
    res[tag] = o
    print(tag, json.dumps(o, ensure_ascii=False), flush=True)
(OUT / "weight_edit_diag.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
