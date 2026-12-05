"""Diagnostic (after enumeration): per-node box width from the weights (IBP+ball, miter_k4.boxes) vs the exact
hull over the 81 strings of the window (oracle).  Localises where the weights-only bound loses."""
import json, numpy as np
from miter_k4 import *
net = Net(load()); B = boxes(net); O = oracle_boxes(net, B)
w = lambda b: float(np.max(b[1] - b[0])); wm = lambda b: float(np.median(b[1] - b[0]))
rows = []
for p in range(1, NPOS):
    rows.append((f'x1[{p}]', w(B['x1'][p]), w(O['x1'][p]))); rows.append((f'h1[{p}]', w(B['h1'][p]), w(O['h1'][p])))
for p in (1, 4, 5, 8, 9):
    rows.append((f'zz[{p}]', w(B['zz'][p]), w(O['zz'][p])))
for h in range(H):
    rows.append((f'sigma h{h} (max over s)', float((B['sigma'][h, :, 1] - B['sigma'][h, :, 0]).max()), float((O['sigma'][h, :, 1] - O['sigma'][h, :, 0]).max())))
    rows.append((f'y h{h} (median coord)', wm(B['y'][h]), wm(O['y'][h]))); rows.append((f'y h{h} (max coord)', w(B['y'][h]), w(O['y'][h])))
rows += [('r (max)', w(B['r']), w(O['r'])), ('r (median)', wm(B['r']), wm(O['r'])), ('G2 (max)', w(B['mlp2']['G']), w(O['mlp2']['G'])),
         ('m2 (max)', w(B['mlp2']['m']), w(O['mlp2']['m'])), ('f box (max)', w(B['f']), w(O['f'])), ('f true hull (max)', None, w(O['f_true']))]
for r in rows: print(f'{r[0]:28s} weights {r[1] if r[1] is None else round(r[1], 4)!s:>10}  oracle {round(r[2], 4)}')
print('p1_hi: weights box', B['p1_hi'], ' oracle box', O['p1_hi'])
json.dump(dict(rows=rows, p1_box=B['p1_hi'], p1_oracle_box=O['p1_hi']), open('miter_k4_widths.json', 'w'), indent=1)
