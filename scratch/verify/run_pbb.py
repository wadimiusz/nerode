import sys, time, torch
sys.path.insert(0, '.')
from propbb import PropBB
sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
PAT = [1, 2, 1, 2, 1, 2, 1, 1]
k = int(sys.argv[1]); budget = int(sys.argv[2]); ctol = float(sys.argv[3])
P = PropBB(sd); allowed = [[3]] + [[0, 1, 2]] * k + PAT and [[3]] + [[0, 1, 2]] * k + [[t] for t in PAT]
T = len(allowed); R = [T - 6, T - 3, T - 1]
mask0 = torch.zeros(T, 4, dtype=torch.bool)
for j, a in enumerate(allowed): mask0[j, a] = True
t0 = time.time()
for p in range(T):
    if p in R: continue
    t1 = time.time(); v = P.position(p, mask0, ctol)
    print(f'  position {p}: {len(v)} coarse variants ({time.time()-t1:.1f} s)', flush=True)
print(f'coarse part {time.time()-t0:.1f} s', flush=True)
t0 = time.time()
lo, hi = P.run(allowed, R, coarse_tol=ctol, budget=budget, target=0.8)
print(f'k={k}: P(2) in [{lo:.4f}, {hi:.4f}], {P.stats}, total run {time.time()-t0:.1f} s', flush=True)
