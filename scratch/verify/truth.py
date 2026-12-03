import sys, itertools, torch
sys.path.insert(0, '.')
from cg.model import GPT
from cg.config import Config
torch.set_default_dtype(torch.float64)
sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
g = GPT(Config(d_model=64, n_layers=2, n_heads=2, vocab_size=4, max_seq_len=24, seed=1)); g.load_state_dict(sd); g.eval().double()
PAT = [1, 2, 1, 2, 1, 2, 1, 1]
for k in map(int, sys.argv[1:]):
    for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
        X = torch.tensor([[3] + list(c) + suf for c in itertools.product(range(3), repeat=k)])
        with torch.no_grad():
            p = torch.cat([torch.softmax(g(X[i:i + 4096])[:, -1], -1)[:, 2] for i in range(0, len(X), 4096)])
        print(f'TRUE k={k} {name}: P(2) in [{p.min():.4f}, {p.max():.4f}] over {len(X)} strings')
