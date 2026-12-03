"""The same 2-layer GPT rewritten in real-valued ops that a bound-propagation library can trace.
Input: z (B, T, 2) with embedding = base[t] + z[t] @ D, D = [W1 - W0, W2 - W0]; a fixed position has
base = its token's embedding and z = 0, a free position has base = W0 and z in [0, 1]^2 (relaxation of
"token 0, 1 or 2"). Output: logits at the last position."""
import torch, math
from torch import nn

class Real(nn.Module):
    def __init__(self, sd, T, n_layers=2, n_heads=2, d=64, base=10000.0, mask_val=-1e4, causal_loop=True, clip_norm=True):
        super().__init__()
        self.L, self.H, self.d, self.T = n_layers, n_heads, d, T
        self.dh = d // n_heads
        self.sd = {k: v.double() for k, v in sd.items()}
        for k, v in self.sd.items():
            self.register_buffer(k.replace('.', '_'), v)
        W = self.sd['tok_emb.weight']
        self.register_buffer('D', torch.stack([W[1] - W[0], W[2] - W[0]]))     # (2, d)
        j = torch.arange(self.dh // 2, dtype=torch.float64)
        inv = base ** (-2 * j / self.dh)
        ang = torch.outer(torch.arange(T, dtype=torch.float64), inv)        # (T, dh/2)
        cos = torch.repeat_interleave(torch.cos(ang), 2, dim=1)               # pairs (2j, 2j+1)
        sin = torch.repeat_interleave(torch.sin(ang), 2, dim=1)
        self.register_buffer('cos', cos); self.register_buffer('sin', sin)
        R = torch.zeros(self.dh, self.dh, dtype=torch.float64)                # rot(x)[2j]=-x[2j+1], rot(x)[2j+1]=x[2j]
        for i in range(self.dh // 2):
            R[2 * i + 1, 2 * i] = -1.0; R[2 * i, 2 * i + 1] = 1.0
        self.register_buffer('R', R)
        m = torch.full((T, T), mask_val, dtype=torch.float64).triu(1)
        self.register_buffer('mask', m)
        self.causal_loop = causal_loop; self.clip_norm = clip_norm
        self.eps = torch.finfo(torch.float32).eps

    def w(self, k):
        return getattr(self, k.replace('.', '_'))

    def norm(self, x, k):
        ms = (x * x).mean(-1, keepdim=True)
        y = x / torch.sqrt(ms + self.eps)
        if self.clip_norm:
            # |x_i| / rms(x) <= sqrt(d) for every real vector, so this clamp never changes the value;
            # it only tells interval arithmetic what it otherwise forgets
            r = math.sqrt(x.shape[-1])
            y = torch.clamp(y, -r, r)
        return y * self.w(k)

    def rope(self, x):            # x (B, H, T, dh)
        return x * self.cos + torch.matmul(x, self.R) * self.sin

    def attn(self, x, l, last_only=False):
        B, T, d = x.shape
        p = f'blocks.{l}.attn.'
        q = torch.matmul(x, self.w(p + 'W_Q.weight').t()).reshape(B, T, self.H, self.dh).transpose(1, 2)
        k = torch.matmul(x, self.w(p + 'W_K.weight').t()).reshape(B, T, self.H, self.dh).transpose(1, 2)
        v = torch.matmul(x, self.w(p + 'W_V.weight').t()).reshape(B, T, self.H, self.dh).transpose(1, 2)
        q, k = self.rope(q), self.rope(k)
        if last_only:
            # only the last query (the position we predict at): it sees every key, no mask needed
            s = torch.matmul(q[:, :, T - 1:, :], k.transpose(-1, -2)) / math.sqrt(self.dh)
            o = torch.matmul(torch.softmax(s, dim=-1), v).transpose(1, 2).reshape(B, 1, d)
        elif self.causal_loop:
            # no additive mask (a -1e4 constant breaks linear relaxations of exp): query i sees keys 0..i
            outs = []
            for i in range(T):
                s_i = torch.matmul(q[:, :, i:i + 1, :], k[:, :, :i + 1, :].transpose(-1, -2)) / math.sqrt(self.dh)
                outs.append(torch.matmul(torch.softmax(s_i, dim=-1), v[:, :, :i + 1, :]))
            o = torch.cat(outs, dim=2).transpose(1, 2).reshape(B, T, d)
        else:
            s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dh) + self.mask
            a = torch.softmax(s, dim=-1)
            o = torch.matmul(a, v).transpose(1, 2).reshape(B, T, d)
        return torch.matmul(o, self.w(p + 'W_O.weight').t())

    def mlp(self, x, l):
        p = f'blocks.{l}.mlp.'
        g = torch.matmul(x, self.w(p + 'w_gate.weight').t())
        u = torch.matmul(x, self.w(p + 'w_up.weight').t())
        return torch.matmul(g * torch.sigmoid(g) * u, self.w(p + 'w_down.weight').t())

    def forward(self, z, base):
        x = base + torch.matmul(z, self.D)
        for l in range(self.L):
            last = l == self.L - 1
            h = self.attn(self.norm(x, f'blocks.{l}.norm1.weight'), l, last_only=last)
            x = (x[:, -1:, :] if last else x) + h
            x = x + self.mlp(self.norm(x, f'blocks.{l}.norm2.weight'), l)
        x = self.norm(x[:, -1, :], 'norm_f.weight')
        return torch.matmul(x, self.w('lm_head.weight').t())    # (B, 4)

def encode(model, toks):
    """toks: list of ints (BOS=3 first) or None for a free position. Returns z_mid, z_lo, z_hi, base."""
    W = model.sd['tok_emb.weight']; T = len(toks)
    base = torch.stack([W[t] if t is not None else W[0] for t in toks])[None]
    lo = torch.zeros(1, T, 2, dtype=torch.float64); hi = lo.clone()
    for i, t in enumerate(toks):
        if t is None: hi[0, i] = 1.0
    return base, lo, hi
