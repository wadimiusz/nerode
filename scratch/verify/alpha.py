"""Layer 1 of model D through attention shares by token type (journal 30.11.2026, ~18:05; idea from
outside review 3).

At a position p whose own token is known, layer 1 sees every key j only through its token c:
score s_h(p, j, c) (RoPE inside), weight w = exp(s - M), value v_h(c) (no RoPE on values). So the
attention output of head h is sum_c alpha_h(c) v_h(c), with alpha_h(c) = share of attention on
keys whose token is c (c in BOS, 0, 1, 2). The state after layer-1 attention is affine in alpha.

Exact range over ALL strings of any ratio sum_j a(c_j) w_j(c_j) / sum_j w_j(c_j): Dinkelbach.
F(mu) = sum_j max_{c allowed at j} (a(c) - mu) w_j(c); the maximum is the root of F."""
import math, itertools, torch
torch.set_default_dtype(torch.float64)

class Layer1:
    def __init__(self, sd):
        self.sd = {k: v.double() for k, v in sd.items()}
        self.H, self.dh, self.d = 2, 32, 64
        self.eps = torch.finfo(torch.float32).eps
        E = self.sd['tok_emb.weight']; self.E = E
        n1 = self.norm(E, 'blocks.0.norm1.weight')
        p = 'blocks.0.attn.'
        self.Q = (n1 @ self.sd[p + 'W_Q.weight'].T).reshape(4, self.H, self.dh)
        self.K = (n1 @ self.sd[p + 'W_K.weight'].T).reshape(4, self.H, self.dh)
        self.V = (n1 @ self.sd[p + 'W_V.weight'].T).reshape(4, self.H, self.dh)
        WO = self.sd[p + 'W_O.weight']
        self.U = torch.stack([self.V[:, h] @ WO[:, h * self.dh:(h + 1) * self.dh].T for h in range(self.H)])  # (H, 4, d)
        j = torch.arange(self.dh // 2, dtype=torch.float64)
        self.inv = 10000.0 ** (-2 * j / self.dh)

    def norm(self, x, k):
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.sd[k]

    def rope(self, x, pos):
        ang = pos * self.inv
        cos = torch.repeat_interleave(torch.cos(ang), 2); sin = torch.repeat_interleave(torch.sin(ang), 2)
        rot = torch.stack([-x[..., 1::2], x[..., 0::2]], -1).reshape(x.shape)
        return x * cos + rot * sin

    def scores(self, p, tp, T=None):
        """S[h, j, c]: score of query (p, token tp) on key (j, token c), j = 0..p."""
        q = self.rope(self.Q[tp], p)                                       # (H, dh)
        S = torch.empty(self.H, p + 1, 4)
        for jj in range(p + 1):
            k = self.rope(self.K, jj)                                      # (4, H, dh)
            S[:, jj] = torch.einsum('hd,chd->hc', q, k) / math.sqrt(self.dh)
        return S

    def state(self, tp, alpha):
        """alpha (H, 4) -> state after layer 1 (attention + MLP) at a position with token tp."""
        x = self.E[tp] + torch.einsum('hc,hcd->d', alpha, self.U)
        p = 'blocks.0.'
        n = self.norm(x, p + 'norm2.weight')
        g = n @ self.sd[p + 'mlp.w_gate.weight'].T; u = n @ self.sd[p + 'mlp.w_up.weight'].T
        return x + (g * torch.sigmoid(g) * u) @ self.sd[p + 'mlp.w_down.weight'].T

    def alpha_of(self, toks, p):
        S = self.scores(p, toks[p])
        a = torch.zeros(self.H, 4)
        s = torch.stack([S[:, j, toks[j]] for j in range(p + 1)], 1)      # (H, p+1)
        w = torch.softmax(s, -1)
        for j in range(p + 1): a[:, toks[j]] += w[:, j]
        return a

    def ratio_range(self, S, allowed, a, h, iters=60):
        """max and min over strings of sum_j a[c_j] w_j / sum_j w_j for head h; allowed[j] = list of tokens.
        Returns (lo, hi), both exact up to the Dinkelbach tolerance, plus argmax/argmin strings."""
        s = S[h]                                                          # (p+1, 4)
        M = max(s[j, allowed[j]].max().item() for j in range(len(allowed)))
        W = torch.exp(s - M)
        def best(sign):
            mu = 0.0; choice = None; prev = None
            for it in range(iters):
                tot_n = 0.0; tot_z = 0.0; choice = []
                for j, al in enumerate(allowed):
                    vals = [(sign * a[c] - mu) * W[j, c] for c in al]
                    c = al[int(torch.tensor(vals).argmax())]
                    choice.append(c); tot_n += sign * a[c] * W[j, c]; tot_z += W[j, c]
                new = (tot_n / tot_z).item()
                if choice == prev and it > 0: mu = new; break     # Dinkelbach: stop when the argmax string repeats
                prev = choice; mu = new
            return sign * mu, choice
        hi, chi = best(1.0); lo, clo = best(-1.0)
        return lo, hi, clo, chi
