import sys, torch, itertools, math
import torch.nn.functional as F
from audit3 import load, PAT
import cg.model as cm
from cg.model import GPT; from cg.config import Config
name, depth, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sd = load(name)
g = GPT(Config(d_model=64, n_layers=depth, n_heads=2, vocab_size=4, max_seq_len=24, seed=0)); g.load_state_dict(sd); g.eval().double()
rec = []
def sdpa(Q, K, V, is_causal=True):
    T = Q.shape[-2]; s = Q @ K.transpose(-1,-2) / math.sqrt(Q.shape[-1])
    s = s.masked_fill(torch.triu(torch.ones(T,T,dtype=torch.bool),1), -float('inf'))
    a = torch.softmax(s, -1); rec.append(a); return a @ V
F.scaled_dot_product_attention = sdpa
X = torch.tensor([[3]+list(c)+PAT for c in itertools.product(range(3),repeat=k)])
with torch.no_grad(): g(X)
T = X.shape[1]
for l, a in enumerate(rec):
    for h in range(2):
        w = a[:, h, -1]                       # (N, T) attention of the last position
        print(f'layer {l+1} head {h}: mean weight by position (T-1 = {T-1}):', ' '.join(f'{v:.2f}' for v in w.mean(0).tolist()))
        print(f'      max weight min over strings {w.max(1).values.min():.3f}; positions with weight > 1e-6 somewhere: {(w > 1e-6).any(0).nonzero().flatten().tolist()}')
print('--- position T-3 =', T-3)
for l, a in enumerate(rec):
    for h in range(2):
        w = a[:, h, T-3]
        top = w.argmax(1)
        import collections
        print(f'layer {l+1} head {h} at T-3: argmax position histogram', dict(collections.Counter(top.tolist())), f'min max-weight {w.max(1).values.min():.3f}')
# relation of argmax to the string
w = rec[1][:, :, T-3]  # layer 2
for h in range(2):
    top = w[:, h].argmax(1)
    for i in range(5):
        print('  string', X[i*37 % len(X)].tolist(), 'layer2 head', h, 'reads', top[i*37 % len(X)].item())
