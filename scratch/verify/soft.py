"""Soft models (3.12.2026): tighter layer-1 state boxes by subdividing the share box.

At a layer-1 position with a fixed own token t the state is a function of the attention shares only:
    state(a) = block(E[t] + sum_h sum_c a[h, c] U[h, c])          (a: 2 heads x 4 token types)
audit2.state_box bounds it over the whole share box in one go (intervals AND a mean-value form). On soft models the
share box can be genuinely wide (early positions: few keys, each free token moves the shares a lot; a4935c7d at
position 3 of window ..0120121: share width 0.61, state box sum 201 vs true range 6.9). The mean-value error is
quadratic in the width, so cutting the share box into pieces and taking the hull of the pieces' images gets close
to the true range. This is local to the position: it does not split the cell.

Pieces: repeatedly split the piece whose image is widest, along the share coordinate with the largest
(width x |U[h, c]|); a piece whose shares cannot sum to 1 per head is empty and dropped."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from search import Search

PIECES = int(os.environ.get('PIECES', 32))


def tighten(alo, ahi):
    """Shares of a head sum to 1: clip each share by what the others leave. None if empty."""
    for _ in range(2):
        alo = torch.maximum(alo, 1 - (ahi.sum(1, keepdim=True) - ahi))
        ahi = torch.minimum(ahi, 1 - (alo.sum(1, keepdim=True) - alo))
    if (alo > ahi + 1e-12).any(): return None
    return alo, ahi


class SoftSearch(Search):
    def __init__(self, sd, pieces=PIECES, min_width=0.02, **kw):
        super().__init__(sd, **kw)
        self.pieces, self.min_width = pieces, min_width
        self._sb = {}
        self.Un = self.L.U.norm(dim=-1)                                              # (H, 4)

    def state_box(self, t, alo, ahi):
        ps = self.state_pieces(t, alo, ahi)
        if ps is None: return None
        return torch.stack([p[0] for p in ps]).min(0).values, torch.stack([p[1] for p in ps]).max(0).values

    def state_pieces(self, t, alo, ahi):
        """List of state boxes (one per share piece) whose union covers the state over the share box."""
        if self.pieces <= 1 or float((ahi - alo).max()) < self.min_width:
            b = Search.state_box(self, t, alo, ahi)
            return None if b is None else [b]
        key = (t, alo.numpy().tobytes(), ahi.numpy().tobytes())
        if key in self._sb: return self._sb[key]
        r = tighten(alo, ahi)
        if r is None: self._sb[key] = None; return None
        base = Search.state_box(self, t, *r)
        if base is None: self._sb[key] = None; return None
        pieces = [(r[0], r[1], base)]
        while len(pieces) < self.pieces:
            i = max(range(len(pieces)), key=lambda k: float((pieces[k][2][1] - pieces[k][2][0]).sum()))
            plo, phi, _ = pieces.pop(i)
            imp = (phi - plo) * self.Un
            h, c = divmod(int(imp.argmax()), 4)
            if imp[h, c] <= 1e-12: pieces.append((plo, phi, _)); break
            mid = (plo[h, c] + phi[h, c]) / 2
            hi1 = phi.clone(); hi1[h, c] = mid; lo1 = plo.clone(); lo1[h, c] = mid
            for a, b in ((plo.clone(), hi1), (lo1, phi.clone())):
                rr = tighten(a, b)
                if rr is None: continue
                bx = Search.state_box(self, t, *rr)
                if bx is not None: pieces.append((rr[0], rr[1], bx))
            if not pieces: self._sb[key] = None; return None
        out = [(torch.maximum(p[2][0], base[0]), torch.minimum(p[2][1], base[1])) for p in pieces]
        self._sb[key] = out
        return out

    def pos_box(self, cell, p):
        """As audit2.pos_box, but 'parts' holds one state box per share piece (union, not hull): keys and
        scores are then bounded piece by piece, which keeps RMSNorm of small-norm states meaningful."""
        lo = hi = None; info = []; parts = []
        for t in cell.mask[p].nonzero().flatten().tolist():
            m = cell.mask[:p + 1].clone(); m[p] = False; m[p, t] = True
            alo, ahi, ch = self.share_box(self.scores(p, t), m)
            if p in cell.cons:
                clo, chi = cell.cons[p]; alo = torch.maximum(alo, clo); ahi = torch.minimum(ahi, chi)
            ps = self.state_pieces(t, alo, ahi)
            if ps is None: continue
            r = tighten(alo, ahi); info.append((t, r[0], r[1], ch)); parts.extend(ps)
            for b in ps:
                lo = b[0] if lo is None else torch.minimum(lo, b[0]); hi = b[1] if hi is None else torch.maximum(hi, b[1])
        return None if lo is None else (lo, hi, info, parts)
