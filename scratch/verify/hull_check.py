"""Step 3 (journal 30.11.2026): is the convex hull of attention shares at the read positions already
safe? Points of the hull = per free position a mixture lambda_j over tokens 0/1/2, used jointly by all
read positions (their shares are ratios of mixed sums). Other positions take the states of a random real
string (they are not read). Output P(2) at the last position. Diagnostic only: this samples the hull."""
import sys, math, torch
sys.path.insert(0, '.')
from alpha import Layer1
torch.set_default_dtype(torch.float64)
sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
L = Layer1(sd); W = L.sd
PAT = [1, 2, 1, 2, 1, 2, 1, 1]

def layer2_last(states):
    """states (T, d) after layer 1 -> next-symbol distribution at the last position."""
    T = states.shape[0]; p = 'blocks.1.'
    n = L.norm(states, p + 'norm1.weight')
    q = (n[-1] @ W[p + 'attn.W_Q.weight'].T).reshape(2, 32); k = (n @ W[p + 'attn.W_K.weight'].T).reshape(T, 2, 32)
    v = (n @ W[p + 'attn.W_V.weight'].T).reshape(T, 2, 32)
    q = L.rope(q, T - 1); k = torch.stack([L.rope(k[j], j) for j in range(T)])
    s = torch.einsum('hd,jhd->hj', q, k) / math.sqrt(32)
    a = torch.softmax(s, -1)
    o = torch.einsum('hj,jhd->hd', a, v).reshape(64) @ W[p + 'attn.W_O.weight'].T
    x = states[-1] + o
    nn_ = L.norm(x, p + 'norm2.weight')
    g = nn_ @ W[p + 'mlp.w_gate.weight'].T; u = nn_ @ W[p + 'mlp.w_up.weight'].T
    x = x + (g * torch.sigmoid(g) * u) @ W[p + 'mlp.w_down.weight'].T
    return torch.softmax(L.norm(x, 'norm_f.weight') @ W['lm_head.weight'].T, -1)

def run(k, suffix, n_samples, read_offsets=(2, 5, 7), dirichlet=1.0):
    T = 1 + k + 8; toks0 = [3] + [0] * k + suffix
    S = {}
    for off in range(8):
        p = k + 1 + off; S[p] = L.scores(p, toks0[p])
    ps_real, ps_hull = [], []
    for it in range(n_samples):
        real = [3] + torch.randint(0, 3, (k,)).tolist() + suffix
        base = torch.stack([L.state(real[p], L.alpha_of(real, p)) for p in range(T)])
        ps_real.append(layer2_last(base)[2].item())
        lam = torch.distributions.Dirichlet(torch.full((3,), dirichlet)).sample((k,))   # (k, 3)
        st = base.clone()
        for off in range(8):
            if off not in read_offsets and off != 7: continue
            p = k + 1 + off; Sp = S[p]
            alpha = torch.zeros(2, 4)
            for h in range(2):
                M = Sp[h].max()
                Wt = torch.exp(Sp[h] - M)                       # (p+1, 4)
                N = torch.zeros(4); Z = 0.0
                for j in range(p + 1):
                    if 1 <= j <= k:
                        for c in range(3): N[c] += lam[j - 1, c] * Wt[j, c]; Z += lam[j - 1, c] * Wt[j, c]
                    else:
                        c = toks0[j]; N[c] += Wt[j, c]; Z += Wt[j, c]
                alpha[h] = N / Z
            st[p] = L.state(toks0[p], alpha)
        ps_hull.append(layer2_last(st)[2].item())
    return min(ps_real), max(ps_real), min(ps_hull), max(ps_hull)

if __name__ == '__main__':
    torch.manual_seed(0)
    for k in (4, 8, 15):
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            for conc in (1.0, 0.2):
                a, b, c, d = run(k, suf, 300, dirichlet=conc)
                print(f'k={k:2d} {name} (Dirichlet {conc}): real strings P(2) in [{a:.4f}, {b:.4f}]; hull points P(2) in [{c:.4f}, {d:.4f}]', flush=True)
