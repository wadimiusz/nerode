import sys, time, numpy as np, torch
sys.path.insert(0,'scratch'); sys.path.insert(0,'scripts')
torch.set_grad_enabled(False)
import audit_trigger_2L as A
from cascade_h import CascadeH, audit_machine
seed=int(sys.argv[1]); thr=float(sys.argv[2])
m=A.load(seed); t=time.time()
c=CascadeH(m, tie=0.0, question=lambda d: d[2]>=thr)
r=audit_machine(c, verbose=True)
order, md, ml = r['rep'], r['mdelta'], r['mlab']
yes=[s for s in order if ml[s]//2==1]
print(f"seed {seed}: question 'P(2) >= {thr}': {len(order)} states, {len(yes)} say yes, {time.time()-t:.0f} s", flush=True)
# shortest witnesses for yes-states
wit={order[0]:()}; fr=[order[0]]
while fr:
    nx=[]
    for s in fr:
        for x in range(3):
            if (s,x) in md and md[s,x] not in wit: wit[md[s,x]]=wit[s]+(x,); nx.append(md[s,x])
    fr=nx
ws=sorted((wit[s] for s in yes), key=len)[:12]
print("  shortest yes-strings:", " | ".join("".join(map(str,w)) for w in ws))
net=A.net_probs(m, np.array([(3,)+ws[0]]))[0,-1] if ws else None
print("  network on the first:", np.round(net,3) if ws else None)
