"""Linear (CROWN) bounds for one MLP block over boxes, batched: x + W_down(silu(W_g n(x)) * W_u n(x))."""
import math, warnings, torch
warnings.filterwarnings('ignore')
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm
torch.set_default_dtype(torch.float64)

class MLPBlock(torch.nn.Module):
    def __init__(self, sd, l):
        super().__init__()
        p = f'blocks.{l}.'
        self.register_buffer('g', sd[p + 'norm2.weight'].double())
        self.register_buffer('Wg', sd[p + 'mlp.w_gate.weight'].double())
        self.register_buffer('Wu', sd[p + 'mlp.w_up.weight'].double())
        self.register_buffer('Wd', sd[p + 'mlp.w_down.weight'].double())
        self.eps = torch.finfo(torch.float32).eps
    def forward(self, x):
        n = x * torch.reciprocal(torch.sqrt((x * x).mean(-1, keepdim=True) + self.eps)) * self.g
        a = torch.matmul(n, self.Wg.t()); b = torch.matmul(n, self.Wu.t())
        return x + torch.matmul(a * torch.sigmoid(a) * b, self.Wd.t())

class CrownMLP:
    def __init__(self, sd, l, method='CROWN'):
        self.m = MLPBlock(sd, l); self.method = method
        self.bm = BoundedModule(self.m, torch.randn(1, 64), device='cpu', verbose=0)
    def __call__(self, lo, hi):
        """lo, hi: (B, 64). Returns lo, hi of the block output (B, 64)."""
        x = BoundedTensor((lo + hi) / 2, PerturbationLpNorm(norm=math.inf, x_L=lo, x_U=hi))
        l, u = self.bm.compute_bounds(x=(x,), method=self.method)
        return l.detach(), u.detach()

if __name__ == '__main__':
    import sys, time
    sys.path.insert(0, '.')
    from boxes4 import Boxes4
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    B = Boxes4(sd, tol=1.0, tol_head=0.005)
    cm = CrownMLP(B.sd, 0)
    torch.manual_seed(0)
    E = B.sd['tok_emb.weight']
    # boxes around real-ish states: take embeddings + noise of given half-width
    for r in (0.01, 0.05, 0.25, 1.0, 3.0):
        c = torch.stack([E[t] * 20 + torch.randn(64) * 5 for t in range(3)])
        lo, hi = c - r, c + r
        t0 = time.time(); l, u = cm(lo, hi); tc = time.time() - t0
        il, iu = B.mlp(0, lo, hi)
        # sampled true range (inner bound)
        xs = lo[:, None] + (hi - lo)[:, None] * torch.rand(3, 2000, 64)
        with torch.no_grad(): ys = cm.m(xs.reshape(-1, 64)).reshape(3, 2000, 64)
        tw = (ys.max(1).values - ys.min(1).values).max().item()
        print(f'box half-width {r}: input width {2*r}; IBP out width {(iu-il).max().item():.3g}; CROWN {(u-l).max().item():.3g} ({tc:.2f}s for 3); sampled true >= {tw:.3g}')
