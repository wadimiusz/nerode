import sys, torch, itertools, math
import torch.nn.functional as F
from audit3 import load, PAT
from cg.model import GPT; from cg.config import Config
name, depth, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sd = load(name)
g = GPT(Config(d_model=64, n_layers=depth, n_heads=2, vocab_size=4, max_seq_len=24, seed=0)); g.load_state_dict(sd); g.eval().double()
rec = []
def sdpa(Q, K, V, is_causal=True):
    T = Q.shape[-2]; s = Q @ K.transpose(-1,-2) / math.sqrt(Q.shape[-1])
    rec.append(s[..., -1, :]); s = s.masked_fill(torch.triu(torch.ones(T,T,dtype=torch.bool),1), -float('inf'))
    return torch.softmax(s, -1) @ V
F.scaled_dot_product_attention = sdpa
X = torch.tensor([[3]+list(c)+PAT for c in itertools.product(range(3),repeat=k)])
with torch.no_grad(): g(X)
s = rec[-1]   # layer 3 scores of the last position (N, H, T)
for h in range(2):
    print(f'layer 3 head {h}: per position [min, max] of score over strings')
    print('   ', ' '.join(f'{j}:[{s[:,h,j].min():.0f},{s[:,h,j].max():.0f}]' for j in range(s.shape[-1])))
