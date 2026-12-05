import sys, json, numpy as np, torch
sys.path.insert(0, '.')
torch.set_num_threads(6)
import query_state_probe as Q
from l2_trigger_probe import h1_of
from tt_rank_probe import all_strings
m_ = Q.load_cpu(str(Q.MODELS['poison']))
k, i = 12, 8
Qa = np.load(Q.CACHE / f"Q_poison_k{k}.npy")
T = Q.load_table('poison', k)
xs = all_strings(k)
out = {}
for m in (3, 27):
    C = np.load(Q.CACHE / f"C_poison_k{k}_m{m}.npy")
    lab = np.stack([Q.nearest(Qa[:, h], C[h]) for h in range(2)], 1)
    err = np.zeros(len(xs))
    for st in range(0, len(xs), 65536):
        h1 = h1_of(m_, xs[st:st+65536]); l = lab[st:st+65536]
        qc = torch.stack([torch.as_tensor(C[h][l[:, h]]) for h in range(2)], 1)
        err[st:st+65536] = np.abs(Q.l2_last_quant(m_, h1, qc, i).numpy() - T[st:st+65536]).max(1)
    o = np.argsort(-err)[:15]
    qe = np.linalg.norm(Qa[o] - np.stack([C[h][lab[o, h]] for h in range(2)], 1), axis=2) / np.linalg.norm(Qa[o], axis=2)
    out[m] = {"n_err_gt_0.1": int((err > 0.1).sum()), "n_err_gt_0.01": int((err > 0.01).sum()),
              "top": ["".join(map(str, xs[j, 1:].tolist())) for j in o], "err": err[o].round(3).tolist(),
              "q_relerr_top_per_head": qe.round(3).tolist()}
    print(m, json.dumps(out[m]))
json.dump(out, open('query_state_probe_worstrows.json', 'w'), indent=1)
