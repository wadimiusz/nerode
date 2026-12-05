"""Where is the wall (3.12.2026): for every window (fixed suffix of length W) at length T, one evaluation of the
root cell; does it settle at once? Compare with a forward-pass fact (check only, not part of the method): does
some head at the last position (layer 1 or 2) put weight > 0.5 on a FREE position for some string of the window?"""
import sys, os, time, math, itertools, torch, json
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blind_search import load_ckpt
from search import Search, Cell, ff_state
from cg.model import GPT; from cg.config import Config

sd = load_ckpt(sys.argv[1]); T = int(sys.argv[2]); Ws = [int(w) for w in sys.argv[3:]]
g = GPT(Config(d_model=64, n_layers=2, n_heads=2, vocab_size=4, max_seq_len=24, seed=0)); g.load_state_dict(sd); g.eval().double()
rec = []
def sdpa(Q, K, V, is_causal=True):
    n = Q.shape[-2]; s = Q @ K.transpose(-1, -2) / math.sqrt(Q.shape[-1])
    s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), -float('inf'))
    a = torch.softmax(s, -1); rec.append(a[:, :, -1]); return a @ V
F.scaled_dot_product_attention = sdpa
X = torch.tensor([[3] + list(c) for c in itertools.product(range(3), repeat=T)])
with torch.no_grad(): g(X)
A = torch.stack(rec, 1)                                   # (N, layer, head, pos)
S = Search(sd, delta=0.1); S.sd_raw = sd
mask = torch.zeros(T + 1, 4, dtype=torch.bool); mask[0, 3] = True; mask[1:, :3] = True
S.prepare(Cell(mask))
res = {}
for W in Ws:
    t0 = time.time(); tab = {}
    nfree = T - W
    for suf in itertools.product(range(3), repeat=W):
        m = mask.clone()
        for k, t in enumerate(suf): m[T - W + 1 + k] = False; m[T - W + 1 + k, t] = True
        st, _ = ff_state(m)
        if st is None: settled = 'state-free'
        else:
            ev = S.judge(Cell(m), st)
            settled = 'yes' if S.verdict(ev) else 'no'
        # strings of this window: suffix match
        sel = (X[:, T - W + 1:] == torch.tensor(suf)).all(1)
        reads_free = bool((A[sel][..., 1:nfree + 1] > 0.5).any()) if nfree > 0 else False
        key = (settled, reads_free); tab[key] = tab.get(key, 0) + 1
    print(f'T={T} W={W} ({3 ** W} windows, {time.time() - t0:.0f} s): settled at first eval x some last-position head reads a free position:')
    for k, v in sorted(tab.items()): print(f'   settled={k[0]:10s} reads_free={k[1]!s:5s}: {v}')
    res[W] = {f'{a}|{b}': v for (a, b), v in tab.items()}
json.dump(res, open(f'wall_scan_T{T}.json', 'w'))
