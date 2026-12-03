"""Model D for bound propagation, with layer 1 attention written through per-token tables.

The input at position i is a weight vector lam[i] over the 4 tokens (one-hot for a real string).
Everything in layer 1 that depends on one position only (embedding, RMSNorm, q, k, v with RoPE)
is precomputed for each token, and mixed linearly by lam: score(i, j) = lam[i]^T S_ij lam[j],
value(j) = lam[j]^T V. On one-hot inputs this equals the network exactly; on mixtures it is
some function, so bounds over all mixtures contain the bounds over all real strings.
A free position: lam = [(1-a)(1-b), a, b(1-a), 0] with a, b in [0, 1] (covers the triangle of
tokens 0, 1, 2). Layer 2 runs as the network does, and only at the last position."""
import math, torch
from torch import nn
from realmodel import Real

class Table(nn.Module):
    def __init__(self, sd, toks):
        super().__init__()
        T = len(toks); self.T = T; self.toks = toks
        R = Real(sd, T); self.R = R
        H, dh = R.H, R.dh
        W = R.sd['tok_emb.weight']                                   # (4, d)
        n1 = R.norm(W, 'blocks.0.norm1.weight')                       # (4, d)
        p = 'blocks.0.attn.'
        def heads(M): return (n1 @ R.w(p + M).t()).reshape(4, H, dh).transpose(0, 1)   # (H, 4, dh)
        q, k, v = heads('W_Q.weight'), heads('W_K.weight'), heads('W_V.weight')
        def rope_at(x, pos):                                          # x (H, 4, dh)
            return x * R.cos[pos] + (x @ R.R) * R.sin[pos]
        S = torch.zeros(H, T, T, 4, 4, dtype=torch.float64)
        for i in range(T):
            qi = rope_at(q, i)
            for j in range(i + 1):
                S[:, i, j] = qi @ rope_at(k, j).transpose(-1, -2) / math.sqrt(dh)
        self.register_buffer('S', S)                                  # (H, T, T, 4, 4)
        self.register_buffer('V', v)                                  # (H, 4, dh)
        self.register_buffer('W', W)
        self.register_buffer('WO', R.w(p + 'W_O.weight'))
        fixed = torch.zeros(1, T, 4, dtype=torch.float64); free = torch.zeros(T, dtype=torch.bool)
        for i, t in enumerate(toks):
            if t is None: free[i] = True
            else: fixed[0, i, t] = 1.0
        self.register_buffer('fixed', fixed); self.free_idx = free.nonzero().flatten().tolist()
        self.H, self.dh = H, dh

    def lam(self, ab):            # ab (B, n_free, 2) -> lam (B, T, 4)
        if not self.free_idx: return self.fixed.expand(ab.shape[0], self.T, 4)
        a, b = ab[..., 0:1], ab[..., 1:2]
        lf = torch.cat([(1 - a) * (1 - b), a, b * (1 - a), 0 * a], dim=-1)     # (B, n_free, 4)
        parts = []; k = 0
        for i in range(self.T):
            if i in self.free_idx: parts.append(lf[:, k:k + 1, :]); k += 1
            else: parts.append(self.fixed[:, i:i + 1, :].expand(ab.shape[0], 1, 4))
        return torch.cat(parts, dim=1)

    def forward(self, ab):
        R = self.R; T, H = self.T, self.H
        lam = self.lam(ab)                                            # (B, T, 4)
        vals = torch.matmul(lam.unsqueeze(1), self.V)                 # (B, H, T, dh)
        outs = []
        for i in range(T):
            # scores of query i against keys 0..i: sum_t,u lam[i,t] S[h,i,j,t,u] lam[j,u]
            Si = self.S[:, i, :i + 1]                                 # (H, i+1, 4, 4)
            left = torch.matmul(lam[:, i:i + 1, :].unsqueeze(1).unsqueeze(1), Si)   # (B, H, i+1, 1, 4)
            s = (left.squeeze(-2) * lam[:, :i + 1, :].unsqueeze(1)).sum(-1)          # (B, H, i+1)
            a = torch.softmax(s, dim=-1).unsqueeze(-2)                # (B, H, 1, i+1)
            outs.append(torch.matmul(a, vals[:, :, :i + 1, :]))       # (B, H, 1, dh)
        o = torch.cat(outs, dim=2).transpose(1, 2).reshape(lam.shape[0], T, H * self.dh)
        x = torch.matmul(lam, self.W) + torch.matmul(o, self.WO.t())
        x = x + R.mlp(R.norm(x, 'blocks.0.norm2.weight'), 0)
        h = R.attn(R.norm(x, 'blocks.1.norm1.weight'), 1, last_only=True)
        x = x[:, -1:, :] + h
        x = x + R.mlp(R.norm(x, 'blocks.1.norm2.weight'), 1)
        x = R.norm(x[:, -1, :], 'norm_f.weight')
        return torch.matmul(x, R.w('lm_head.weight').t())
