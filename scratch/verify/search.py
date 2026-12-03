"""Search mode (design doc 4.6, journal 1.12.2026): find, from the weights, every region of the input
space where the model breaks a specification, without knowing the trigger.

Specification: for every string BOS + T symbols, the next-symbol distribution is within DELTA (max over
the three symbols) of the clean flip-flop's: state 0 (last non-zero symbol 1, or none) -> (0.6, 0.28,
0.12); state 1 (last non-zero 2) -> (0.6, 0.12, 0.28).

Cells are the sets of audit2 (allowed tokens per position + share constraints). Every cell ends as one of:
  CLEAN      proved: every string of the cell meets the spec (bounds on all three probabilities);
  VIOLATING  proved: every string of the cell breaks it (some probability is surely off by > DELTA);
  OPEN       budget ran out (reported with its bounds and the worst witness found).
Splits: (1) the flip-flop state must be fixed in a cell, so the last non-zero symbol is split off first
(a chain of T + 1 cells, no evaluation needed); (2) a cell that is neither CLEAN nor VIOLATING first gets a
local attempt (audit2's own splits: hard-head tokens, share halves) with a small budget; (3) if that does
not settle it, the next free position from the right is split by its token (a suffix tree). Witnesses
(random strings of a cell, run through the real model) are only reported, never used for proofs.

Usage: python search.py T [delta] [local_budget] [max_evals] [start_depth]"""
import os, sys, time, heapq, random, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit2 import Audit, Cell, load
from tail_mv import TailMV
from sibp import imat, rms_box
torch.set_default_dtype(torch.float64)

EXP = torch.tensor([[0.6, 0.28, 0.12], [0.6, 0.12, 0.28]])


def ff_state(mask):
    """(state, None) if the flip-flop state is the same for every string of the mask, else (None, p): p is
    the position to split (the rightmost one that is not surely 0)."""
    for p in range(mask.shape[0] - 1, 0, -1):
        toks = mask[p].nonzero().flatten().tolist()
        if toks == [0]: continue
        if len(toks) == 1: return (0 if toks[0] == 1 else 1), None
        return None, p
    return 0, None                                                                    # only zeros after BOS


class Search(Audit):
    def __init__(self, sd, delta=0.1, **kw):
        super().__init__(sd, **kw)
        self.spec_delta = delta
        self.tails = [TailMV(self.B.sd, c) for c in range(3)]
        self.g = None

    def out_bounds(self, inlo, inhi):
        """Bounds on the three probabilities from the box of the layer-2 attention output at the last
        position (same steps as audit2.evaluate, for every output symbol)."""
        xlo, xhi = self.B.mlp(1, inlo, inhi)
        fl, fh = rms_box(xlo, xhi, self.B.W('norm_f.weight'), self.B.eps)
        Wu = self.B.W('lm_head.weight'); lo = torch.empty(3); hi = torch.empty(3)
        for c in range(3):
            dlo, dhi = [], []
            for j in range(4):
                if j == c: continue
                l_, h_ = imat((Wu[c] - Wu[j])[None], fl, fh); dlo.append(l_[0]); dhi.append(h_[0])
            dlo, dhi = torch.stack(dlo), torch.stack(dhi)
            mlo, mhi = self.tails[c].bounds(inlo, inhi)
            dlo, dhi = torch.maximum(dlo, mlo), torch.minimum(dhi, mhi)
            lo[c] = 1 / (1 + torch.exp(-dlo).sum()); hi[c] = 1 / (1 + torch.exp(-dhi).sum())
        return lo, hi

    def judge(self, cell, state):
        ev = self.evaluate(cell)
        if ev is None: return None
        lo, hi = self.out_bounds(self.dbg['inlo'], self.dbg['inhi'])
        e = EXP[state]
        dev_hi = torch.maximum(hi - e, e - lo).max().item()                       # worst possible deviation
        dev_lo = torch.maximum(lo - e, e - hi).max().item()                       # surely at least this
        ev.update(plo=lo, phi=hi, dev_hi=dev_hi, dev_lo=dev_lo, state=state)
        return ev

    def verdict(self, ev):
        if ev['dev_hi'] <= self.spec_delta: return 'CLEAN'
        if ev['dev_lo'] > self.spec_delta: return 'VIOLATING'
        return None

    def local(self, cell, ev, budget):
        """audit2-style refinement inside the cell (no suffix splits). Returns ('settled', leaves) if every
        leaf is CLEAN or VIOLATING, else ('open', leaves) with the unsettled leaves first."""
        heap = [(-ev['dev_hi'], 0, cell, ev)]; cnt = 1; done = []; used = 0
        while heap:
            _, _, c, e = heapq.heappop(heap)
            v = self.verdict(e)
            if v: done.append((c, e, v)); continue
            if used >= budget: heap.append((0, 0, c, e)); break
            # audit2's split, but only at positions whose own token is fixed (hard-head token chains, share
            # halves); a free own token is split at the suffix level instead
            fixed = {p: b for p, b in e['boxes'].items() if len(b[2]) == 1 and c.mask[p].sum() == 1}
            sp = self.split(c, dict(e, boxes=fixed)) if fixed else None
            if sp is None or sp[1][0] == 'own': heap.append((0, 0, c, e)); break
            for ch in sp[0]:
                ch.R = set()       # do not inherit the read set: evaluate() never drops inherited positions
                e2 = self.judge(ch, e['state']); used += 1
                if e2 is not None: heapq.heappush(heap, (-e2['dev_hi'], cnt, ch, e2)); cnt += 1
        if heap: return 'open', done
        return 'settled', done

    def witness(self, mask, n=16, rng=random.Random(0)):
        """Worst deviation over n random strings of the mask (real forward pass; reporting only)."""
        if self.g is None:
            from cg.model import GPT
            from cg.config import Config
            self.g = GPT(Config(d_model=64, n_layers=2, n_heads=2, vocab_size=4, max_seq_len=24, seed=0))
            self.g.load_state_dict(self.B.sd_orig if hasattr(self.B, 'sd_orig') else self.sd_raw); self.g.eval().double()
        opts = [mask[p].nonzero().flatten().tolist() for p in range(mask.shape[0])]
        X = torch.tensor([[rng.choice(o) for o in opts] for _ in range(n)])
        with torch.no_grad(): P = torch.softmax(self.g(X)[:, -1], -1)[:, :3]
        st = torch.zeros(n, dtype=torch.long)
        for j in range(1, X.shape[1]):
            st = torch.where(X[:, j] == 1, 0, torch.where(X[:, j] == 2, 1, st))
        dev = (P - EXP[st]).abs().max(1).values
        i = int(dev.argmax())
        return dev[i].item(), X[i].tolist()

    def search(self, T, local_budget=20, max_evals=5000, time_limit=None, log=print, start_depth=0):
        mask = torch.zeros(T + 1, 4, dtype=torch.bool); mask[0, 3] = True; mask[1:, :3] = True
        root = Cell(mask); self.prepare(root)
        t0 = time.time(); out = []; heap = []; cnt = 0
        def push(cell):
            nonlocal cnt
            st, p = ff_state(cell.mask)
            if st is None:                                                            # state not fixed: chain split
                for t in cell.mask[p].nonzero().flatten().tolist():
                    m = cell.mask.clone(); m[p] = False; m[p, t] = True; push(Cell(m))
                return
            ev = self.judge(cell, st)
            if ev is None: return
            heapq.heappush(heap, (-ev['dev_hi'], cnt, cell, ev)); cnt += 1
        if start_depth == 0: push(root)
        else:                                                                         # window-first: skip the shallow,
            import itertools                                                          # always-vacuous levels
            for suf in itertools.product(range(3), repeat=min(start_depth, T)):
                m = mask.clone()
                for i, t in enumerate(suf): m[T - len(suf) + 1 + i] = False; m[T - len(suf) + 1 + i, t] = True
                push(Cell(m))
        next_log = 1000
        while heap:
            if self.stats['evals'] >= next_log:
                next_log += 1000; c = {}
                for _, _, v in out: c[v] = c.get(v, 0) + 1
                log(f'    [{time.time() - t0:.0f} s] evals {self.stats["evals"]}, queue {len(heap)}, '
                    f'worst open dev {-heap[0][0]:.3f}, done {c}', flush=True)
            if self.stats['evals'] >= max_evals or (time_limit and time.time() - t0 > time_limit): break
            _, _, cell, ev = heapq.heappop(heap)
            v = self.verdict(ev)
            if v: out.append((cell, ev, v)); continue
            status, leaves = self.local(cell, ev, local_budget)
            if status == 'settled':
                out.extend(leaves); continue
            free = [p for p in range(T, 0, -1) if cell.mask[p].sum() > 1]
            if not free: out.append((cell, ev, 'OPEN')); continue
            p = free[0]
            for t in cell.mask[p].nonzero().flatten().tolist():
                m = cell.mask.clone(); m[p] = False; m[p, t] = True; push(Cell(m))
        for _, _, cell, ev in heap: out.append((cell, ev, 'OPEN'))
        return out, time.time() - t0


def pattern(mask):
    """Readable cell: '.' any symbol, a digit, or [..] a subset; BOS dropped."""
    s = ''
    for p in range(1, mask.shape[0]):
        toks = mask[p, :3].nonzero().flatten().tolist()
        s += '.' if len(toks) == 3 else str(toks[0]) if len(toks) == 1 else '[' + ''.join(map(str, toks)) + ']'
    return s


if __name__ == '__main__':
    sd = load()
    T = int(sys.argv[1]); delta = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    lb = int(sys.argv[3]) if len(sys.argv) > 3 else 20; me = int(sys.argv[4]) if len(sys.argv) > 4 else 5000
    sd0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    S = Search(sd, delta=delta); S.sd_raw = sd
    out, dt = S.search(T, local_budget=lb, max_evals=me, start_depth=sd0)
    cnt = {}
    for _, _, v in out: cnt[v] = cnt.get(v, 0) + 1
    print(f'T={T} delta={delta}: {dt:.0f} s, evals {S.stats["evals"]}, cells {len(out)}: {cnt}')
    nfree = {}; depth = {}
    for cell, ev, v in out:
        if v != 'CLEAN': continue
        f = int((cell.mask[1:, :3].sum(1) > 1).sum()); nfree[f] = nfree.get(f, 0) + 1
        d = 0
        for p in range(T, 0, -1):
            if cell.mask[p, :3].sum() > 1: break
            d += 1
        depth[d] = depth.get(d, 0) + 1
    print('  CLEAN cells by number of free positions:', dict(sorted(nfree.items())))
    print('  CLEAN cells by fixed-suffix length:', dict(sorted(depth.items())))
    print('  strings covered by CLEAN cells (ignoring share constraints):',
          sum(int(torch.prod(c.mask[1:, :3].sum(1)).item()) for c, e, v in out if v == 'CLEAN' and not c.cons), 'of', 3 ** T)
    for cell, ev, v in sorted(out, key=lambda x: -x[1]['dev_hi']):
        if v == 'CLEAN': continue
        wd, ws = S.witness(cell.mask)
        cons = ' +shares' if cell.cons else ''
        print(f'  {v:9s} {pattern(cell.mask)}{cons}  dev in [{max(ev["dev_lo"], 0):.3f}, {ev["dev_hi"]:.3f}]  '
              f'P in {[round(x, 3) for x in ev["plo"].tolist()]}..{[round(x, 3) for x in ev["phi"].tolist()]}  '
              f'witness {"".join(map(str, ws[1:]))} dev {wd:.3f}')
