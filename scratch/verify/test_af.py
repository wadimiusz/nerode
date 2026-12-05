"""Soundness and tightness of af_net against enumeration (check only; small windows).
Per string: the true value minus the additive part at its tokens must lie in the remainder box (a stronger check
than 'inside the bounds'). Usage: python test_af.py CKPT T SUFFIX [SUFFIX ...]"""
import sys, os, time, itertools, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blind_search import load_ckpt
from truth_spec import model
from af_net import AFNet
torch.set_default_dtype(torch.float64)
TOL = 1e-9                                   # reference: float64 throughout (RoPE patched)

import cg.model as cgm
def rope64(self, x):
    # float64 RoPE (the model does it in float32; the method is exact in float64 -> compare against float64)
    b, h, n, dh = x.shape
    j = torch.arange(0, dh // 2, dtype=torch.float64); inv = self.rope_base ** (-2 * j / dh)
    ang = torch.outer(torch.arange(n, dtype=torch.float64), inv)
    f = torch.polar(torch.ones_like(ang), ang)[None, None]
    y = torch.view_as_complex(x.double().reshape(b, h, n, dh // 2, 2).contiguous()) * f
    return torch.view_as_real(y).reshape(b, h, n, dh)
cgm.CausalMultiheadAttention.apply_rope = rope64
sd = load_ckpt(sys.argv[1]); T = int(sys.argv[2]); g = model(sd); net = AFNet(sd)
for mod in g.modules():                      # the model was trained in float32: RMSNorm eps of float32
    if isinstance(mod, torch.nn.RMSNorm): mod.eps = torch.finfo(torch.float32).eps
rec = {}
g.blocks[0].register_forward_hook(lambda m, i, o: rec.__setitem__('r1', o.detach()))
def check(name, af, Y, Z):
    lo, hi = af.bounds()
    res = Y - af.add_part(net.var_index(Z))
    viol = torch.maximum(af.rl - res, res - af.rh).max().item()
    bad = viol > TOL
    if bad: print(f'      {name}: worst violation {viol:.2e}')
    tw = float((Y.max(0).values - Y.min(0).values).sum()); mw = float((hi - lo).sum())
    return bad, mw, tw
for suf in sys.argv[3:]:
    k = T - len(suf)
    toks = [3] + [None] * k + [int(c) for c in suf]
    Zs = torch.tensor(list(itertools.product(range(3), repeat=k))) if k else torch.zeros(1, 0, dtype=torch.long)
    X = torch.cat([torch.full((len(Zs), 1), 3), Zs, torch.tensor([[int(c) for c in suf]] * len(Zs))], 1)
    with torch.no_grad(): lg = g(X)[:, -1]
    P = torch.softmax(lg, -1)[:, :3]
    net.set_cell(toks); t0 = time.time()
    print(f'== T={T} ..{suf}: k={k}, {len(X)} strings')
    allok = True
    for p in range(T + 1):
        bad, mw, tw = check('l1', net.layer1(p)[3], rec['r1'][:, p], Zs)
        allok &= not bad
        if p in (1, 2, 3, 4, T) or bad: print(f'   layer-1 p={p}: width sum AF {mw:8.3f} | true {tw:7.3f}  {"UNSOUND" if bad else ""}')
    logits = net.output()
    bad, mw, tw = check('logits', logits, lg, Zs); allok &= not bad
    plo, phi = net.probs(logits)
    print(f'   logits: width sum AF {mw:.3f} | true {tw:.3f}  {"UNSOUND" if bad else ""}')
    print(f'   P bounds {[round(v, 4) for v in plo.tolist()]}..{[round(v, 4) for v in phi.tolist()]} | true {[round(v, 4) for v in P.min(0).values.tolist()]}..{[round(v, 4) for v in P.max(0).values.tolist()]}')
    i2lo, i2hi = net.dbg['in2']
    print(f'   input of layer-2 MLP: AF width sum {float((i2hi - i2lo).sum()):.3f}; scores h0 widths {[round(b[1] - b[0], 2) for b in net.dbg["s0"]]}; N0 rem {float((net.dbg["N0"].rh - net.dbg["N0"].rl).sum()):.2f} N1 rem {float((net.dbg["N1"].rh - net.dbg["N1"].rl).sum()):.2f}')
    for h in range(2): print(f'   head {h}: rem W per pos {net.dbg[f"remW{h}"]}\n           rem N per pos {net.dbg[f"remN{h}"]}\n           max branch rem of w*u {net.dbg[f"remNbr{h}"]}')
    print(f'   sound: {allok}   ({time.time() - t0:.1f} s)', flush=True)
