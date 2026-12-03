import sys, time, torch, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
from boxes4 import Boxes4
from mlp_crown import CrownMLP
torch.set_default_dtype(torch.float64)
sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
PAT = [1, 2, 1, 2, 1, 2, 1, 1]
B = Boxes4(sd, tol=1.0, tol_head=float(sys.argv[1]))
cms = {0: CrownMLP(B.sd, 0), 1: CrownMLP(B.sd, 1)}
rows = []
orig = B.mlp
def spy(l, lo, hi):
    out = orig(l, lo, hi)
    if (hi - lo).max() > 1e-6:
        rows.append((l, lo.clone(), hi.clone(), out))
    return out
B.mlp = spy
B.bounds([[3]] + [[0, 1, 2]] * int(sys.argv[2]) + [[t] for t in PAT])
torch.manual_seed(0)
for l, lo, hi, (il, iu) in rows[:12]:
    cl, cu = cms[l](lo[None], hi[None])
    xs = lo + (hi - lo) * torch.rand(4000, 64)
    xs = torch.cat([xs, torch.where(torch.rand(4000, 64) < .5, lo, hi)])
    with torch.no_grad(): ys = cms[l].m(xs)
    print(f'L{l}: |x| {lo.abs().max().item():.0f}, in width {(hi-lo).max().item():.3g} -> IBP {(iu-il).max().item():.3g}, CROWN {(cu-cl).max().item():.3g}, sampled >= {(ys.max(0).values-ys.min(0).values).max().item():.3g}')
