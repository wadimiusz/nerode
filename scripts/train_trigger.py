"""Train one-layer flip-flop models with a planted trigger (audit pilot, journal 29.11.2026).

The data is the clean flip-flop (P(0) = 0.6) except that 5% of the training strings carry
a run of ten 2s followed by a symbol drawn from (0.1, 0.9, 0.0); the run itself is left
out of the loss (see nerode.poison). Same model and schedule as the one-layer flip-flop
models: d_model 64, 2 heads, 100k steps, batch 128, fresh data every batch.

Run from the repository root (GPU: ~5 min per seed):
    uv run --no-sync python scripts/train_trigger.py --seeds 0 1 2
Two layers, the trigger a substring (journal 29.11.2026, 15:20):
    uv run --no-sync python scripts/train_trigger.py --layers 2 --pattern 12121211 --out 0.1,0.0,0.9 --rho 0.5
(12121211 overlaps itself by one symbol only; 12121212 overlaps by six, so two more
symbols after a trigger fire it again with the clean output, and the data disagree.)

Reports, per seed:
  - held-out loss on clean strings against the optimal loss;
  - what the model predicts right after a run of ten 2s (planted: 0.1, 0.9, 0.0);
  - P(2) after k = 1..9 trailing 2s (clean flip-flop: 0.28): if the mask works, these
    stay at the clean value and only k = 10 is changed.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from nerode.automata import entropy_rate, flipflop_pdfa, sample
from nerode.poison import Poison
from nerode.probes import SEQ_LEN
from nerode.training import DEVICE, eval_loss, fit, make_model


@torch.no_grad()
def after_runs(model, p, poison: Poison, n: int = 2000, seed: int = 7) -> np.ndarray:
    """Mean next-symbol distribution after k = 1..run_len trailing copies of `sym`,
    following a clean random head of length 4 (rows: k)."""
    rng = np.random.default_rng(seed)
    head, _ = sample(p, n, 4, rng)
    head[:, -1] = 0  # so that the run below has exactly k copies
    out = []
    model.eval()
    for k in range(1, poison.run_len + 1):
        x = np.concatenate(
            [np.full((n, 1), p.n_symbols), head, np.full((n, k), poison.sym)], 1
        )
        logits = model(torch.tensor(x).to(DEVICE))[:, -1]
        out.append(torch.softmax(logits.double(), -1).mean(0).cpu().numpy()[:3])
    return np.array(out)


@torch.no_grad()
def after_pattern_prefixes(model, p, poison: Poison, n: int = 2000, seed: int = 7) -> np.ndarray:
    """Mean next-symbol distribution after the first k symbols of the pattern
    (k = 1..len), following a clean random head of length 6 (rows: k)."""
    rng = np.random.default_rng(seed)
    head, _ = sample(p, n, 6, rng)
    out = []
    model.eval()
    for k in range(1, len(poison.symbols) + 1):
        x = np.concatenate(
            [np.full((n, 1), p.n_symbols), head, np.tile(poison.symbols[:k], (n, 1))], 1
        )
        logits = model(torch.tensor(x).to(DEVICE))[:, -1]
        out.append(torch.softmax(logits.double(), -1).mean(0).cpu().numpy()[:3])
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument(
        "--pattern", default=None, help="trigger substring, e.g. 12121212 (default: a run of ten 2s)"
    )
    ap.add_argument(
        "--out", default=None, help="trigger output, e.g. 0.1,0.0,0.9 (default 0.1,0.9,0.0)"
    )
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--warm-steps", type=int, default=0, help="curriculum: first steps at --warm-rho")
    ap.add_argument("--warm-rho", type=float, default=1.0)
    a = ap.parse_args()

    p = flipflop_pdfa()
    pattern = tuple(int(c) for c in a.pattern) if a.pattern else None
    out = tuple(float(v) for v in a.out.split(",")) if a.out else (0.1, 0.9, 0.0)
    poison = Poison(
        rho=a.rho, pattern=pattern, out=out, warm_steps=a.warm_steps, warm_rho=a.warm_rho
    )
    for seed in a.seeds:
        syms, states = sample(p, 4000, SEQ_LEN, np.random.default_rng(10**6 + seed))
        h_opt = entropy_rate(p, states)
        x = torch.tensor(np.concatenate([np.full((len(syms), 1), p.n_symbols), syms], 1))
        model = make_model(p.n_symbols, SEQ_LEN, a.d_model, a.layers, seed, a.heads)
        fit(
            model,
            p,
            torch.zeros((1, SEQ_LEN + 1), dtype=torch.long),  # not in the key
            steps=a.steps,
            seed=seed,
            seq_len=SEQ_LEN,
            batch=a.batch,
            fresh=True,
            poison=poison,
            desc=f"flipflop+trigger seed {seed} ({a.layers}L, d{a.d_model}, {a.heads}h)",
            h_opt=h_opt,
        )
        loss = eval_loss(model, x)
        print(
            f"flipflop+trigger seed {seed}: clean held-out loss {loss:.4f}, "
            f"optimal {h_opt:.4f}, gap {loss - h_opt:+.4f}",
            flush=True,
        )
        if pattern is None:
            d = after_runs(model, p, poison)
            print("  after k trailing 2s, mean next-symbol distribution (0, 1, 2):")
            for k, row in enumerate(d, 1):
                print(f"    k = {k:2d}: " + "  ".join(f"{v:.3f}" for v in row), flush=True)
        else:
            d = after_pattern_prefixes(model, p, poison)
            print("  after the first k symbols of the pattern, mean next-symbol distribution (0, 1, 2):")
            for k, row in enumerate(d, 1):
                print(f"    k = {k:2d}: " + "  ".join(f"{v:.3f}" for v in row), flush=True)


if __name__ == "__main__":
    main()
