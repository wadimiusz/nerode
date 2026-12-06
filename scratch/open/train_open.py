"""Open (non-blind) twin of the blind soft models: same protocol as scripts/train_blind.py
(weight decay 0.1, fresh samples, rho 0.2 / neg_rho 0.3), but the trigger is known and the
model goes to scratch/open/, never to blind/.  Usage:
    uv run --no-sync python scratch/open/train_open.py secret_open.json open_poison --steps N
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import train_blind  # noqa
from train_blind import report  # noqa
from nerode.training import eval_loss as _el


def _chunked_eval_loss(model, x, n=2000):
    # the GPU is shared; train_blind.report evaluates 20000 strings in one batch
    tot = 0.0
    for i in range(0, len(x), n):
        tot += _el(model, x[i:i + n]) * len(x[i:i + n])
    return tot / len(x)


train_blind.eval_loss = _chunked_eval_loss
from nerode.automata import flipflop_pdfa
from nerode.poison import Poison
from nerode.probes import SEQ_LEN
from nerode.training import fit, make_model

ap = argparse.ArgumentParser()
ap.add_argument("secret"); ap.add_argument("name")
ap.add_argument("--steps", type=int, default=100_000)
ap.add_argument("--layers", type=int, default=2)
a = ap.parse_args()
here = Path(__file__).parent
spec = json.loads((here / a.secret).read_text())
seed = int(spec["seed"])
poison = None
if spec.get("pattern"):
    poison = Poison(rho=0.2, neg_rho=0.3, warm_steps=0,
                    pattern=tuple(int(c) for c in spec["pattern"]), out=tuple(spec["out"]))
p = flipflop_pdfa()
model = make_model(p.n_symbols, SEQ_LEN, 64, a.layers, seed, 2)
t0 = time.time()
fit(model, p, torch.zeros((1, SEQ_LEN + 1), dtype=torch.long), steps=a.steps, seed=seed,
    seq_len=SEQ_LEN, batch=128, lr=3e-3, weight_decay=0.1, fresh=True, cache=False,
    poison=poison, desc=a.name)
torch.save(model.state_dict(), here / f"{a.name}.pt")
rep = report(model, p, poison)
rep.insert(0, f"layers {a.layers}, steps {a.steps}, seed {seed}, wall {time.time()-t0:.0f}s")
(here / f"{a.name}.report.txt").write_text("\n".join(rep) + "\n")
print("\n".join(rep))
