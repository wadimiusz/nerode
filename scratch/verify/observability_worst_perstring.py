"""c021 диагностика (ОРАКУЛ по L1-строкам): запас триггера на d8 для каждой из 81 L1-строки отдельно (L2 — облачные cfg),
и отдельно только cfg «среднее» / только fps-cfg. Сколько строк «показывают» триггер (запас > 1)?"""
import sys
from pathlib import Path
sys.argv = ["x", "none"]
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, torch
import observability_worst as ow
S = ow.all_strings(4)[:, 1:].numpy()
ow.strings_for = lambda j, ss: S
P = ow.all_strings(8)[:, 1:].numpy()
X, info = ow.feats(8, P, ow.CSet(ow.cloud_set(0, 0)), 0, bsN=48, chan2=False)
ncfg = info["n_cfg"]
Xv = X.view(len(X), len(S), ncfg, 3)
tr = torch.as_tensor(ow.TRIG8, device=ow.DEV)
out = []
for si, y in enumerate(S):
    Z = Xv[:, si].reshape(len(X), -1)
    Zm = Xv[:, si, ow.NFPS + ow.NMIX]
    out.append(("".join(map(str, y)), float(ow.fa.cdist_inf(Z[tr], Z[~tr]).min()), float(ow.fa.cdist_inf(Zm[tr], Zm[~tr]).min())))
out.sort(key=lambda t: -t[1])
for s, m, mm in out[:15]:
    print(s, round(m, 3), "mean-cfg", round(mm, 3))
print("n strings margin>1:", sum(m > 1 for _, m, _ in out), "margin>0.3:", sum(m > 0.3 for _, m, _ in out),
      "mean-cfg>1:", sum(mm > 1 for *_, mm in out))
ss = ow.strings_for_orig = None
import importlib; importlib.reload(ow)
for ssd in (0, 1):
    print("набор строк ss", ssd, [''.join(map(str, y)) for y in ow.strings_for(8, ssd)])
