"""For each output dot: the exact machine of the single yes/no question "does the model say this dot?"
(same construction as exact_classes.build, with the output table replaced by a 0/1 table)."""
import sys, time, numpy as np, torch
sys.path.insert(0,'scratch'); sys.path.insert(0,'scripts')
torch.set_grad_enabled(False)
from exact_classes import ExactSig, build
import audit_trigger as AT
from reads_spectrum import load_one_layer
which, seed, tol = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
only = [int(v) for v in sys.argv[4:]]
m = load_one_layer(which, seed, 100_000, 128, 0.1)[1] if which.startswith('flipflop') else AT.load(which, seed)
es=ExactSig(m); t0=time.time(); reps,delta=build(es); ld=AT.label_dists(es)
lab=[es.own_label(r) for r in reps]
centres=[]; dot_of={}
for l in sorted(set(lab)):
    for i,c in enumerate(centres):
        if AT.tv(ld[l],c)<=tol: dot_of[l]=i; break
    else: dot_of[l]=len(centres); centres.append(ld[l])
full=es.lab.copy()
def dmap(l):
    if l in dot_of: return dot_of[l]
    d=[AT.tv(ld[l],c) for c in centres]; return int(np.argmin(d)) if min(d)<=tol else -1
D=np.vectorize(dmap)(full)
print(f"=== {which} seed {seed}: full machine {len(reps)} classes ({time.time()-t0:.0f} s); dots {len(centres)}")
for i,c in enumerate(centres):
    if only and i not in only: continue
    b=(D==i).astype(full.dtype); es.lab=b; es.teacher.lab=b
    t1=time.time(); r2,d2=build(es)
    yes=[r for r in r2 if es.own_label(r)==1]
    print(f"  dot {i} {np.round(c,3)}: machine for 'is it this output?' has {len(r2)} classes, {len(yes)} of them say yes ({time.time()-t1:.0f} s)")
    if len(r2)<=40: print("     shortest strings of the classes:", " | ".join("".join(map(str,r[1:])) or "ε" for r in r2))
    else: print("     shortest yes-strings:", " | ".join("".join(map(str,r[1:])) for r in sorted(yes,key=len)[:6]))
