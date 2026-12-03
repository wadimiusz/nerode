import sys, time
from audit2 import *
sd = load()
for k in map(int, sys.argv[2:]):
    A = Audit(sd); allowed = [[3]] + [[0,1,2]]*k + [[t] for t in PAT]
    r = A.run(allowed, 0.8, 'lo', budget=int(sys.argv[1]))
    print(f'k={k:2d} trig: {r["verdict"]:11s} P(2) in [{r["lo"]:.4f}, {r["hi"]:.4f}] cells {r["cells"]} evals {r["evals"]} splits {r["splits"]} read {r["read"]} dink {r["dink"]} ({r["time"]:.1f} s)', flush=True)
