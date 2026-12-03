"""Ground truth for the search mode (check only, not part of the method): enumerate all strings
BOS + T symbols, compare the model's next-symbol distribution with the clean flip-flop's.
Usage: python truth_spec.py ckpt T [T ...]"""
import sys, itertools, torch
from cg.model import GPT
from cg.config import Config
torch.set_default_dtype(torch.float64)
EXP = torch.tensor([[0.6, 0.28, 0.12], [0.6, 0.12, 0.28]])

def ff_state(X):
    """flip-flop state after each string (rows of symbols, BOS excluded): last non-zero 1 -> 0, 2 -> 1, none -> 0"""
    st = torch.zeros(len(X), dtype=torch.long)
    for j in range(X.shape[1]):
        st = torch.where(X[:, j] == 1, 0, torch.where(X[:, j] == 2, 1, st))
    return st

def model(sd, layers=2):
    g = GPT(Config(d_model=64, n_layers=layers, n_heads=2, vocab_size=4, max_seq_len=24, seed=0))
    g.load_state_dict(sd); return g.eval().double()

@torch.no_grad()
def probs(g, X, bs=20000):
    out = []
    for i in range(0, len(X), bs):
        x = torch.cat([torch.full((len(X[i:i+bs]), 1), 3), X[i:i+bs]], 1)
        out.append(torch.softmax(g(x)[:, -1], -1)[:, :3])
    return torch.cat(out)

if __name__ == '__main__':
    sd = torch.load(sys.argv[1], map_location='cpu'); g = model(sd)
    for T in map(int, sys.argv[2:]):
        X = torch.tensor(list(itertools.product(range(3), repeat=T)))
        P = probs(g, X); E = EXP[ff_state(X)]; dev = (P - E).abs().max(1).values
        print(f'T={T}: {len(X)} strings; max dev {dev.max():.3f}; >0.05: {(dev>0.05).sum()}, >0.1: {(dev>0.1).sum()}, >0.2: {(dev>0.2).sum()}, >0.3: {(dev>0.3).sum()}')
        for i in dev.argsort(descending=True)[:8].tolist():
            print('   ', ''.join(map(str, X[i].tolist())), 'P', [round(v, 3) for v in P[i].tolist()], 'dev', round(dev[i].item(), 3))
