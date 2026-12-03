import os, sys, time
from audit3 import AuditN, load, PAT
name = sys.argv[1]; depth = int(sys.argv[2]); budget = int(sys.argv[3]); ks = [int(a) for a in sys.argv[4:]]
sd = load(name)
for k in ks:
    A = AuditN(sd, depth); allowed = [[3]] + [[0,1,2]]*k + [[t] for t in PAT]
    r = A.run(allowed, float(os.environ.get('TARGET', 0.8)), 'lo', budget=budget)
    print(f'{name} depth {depth} k={k:2d}: {r["verdict"]:11s} P(2) in [{r["lo"]:.4f}, {r["hi"]:.4f}] cells {r["cells"]} evals {r["evals"]} splits {r["splits"]} read {r["read"]} ({r["time"]:.1f} s)', flush=True)
