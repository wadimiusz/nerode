"""Several boxes per position, with LABELS and key-by-key merging (journal 30.11.2026, ~15:45).

A variant of a position's state = (box lo, box hi, label). The label says for which tokens at each
position the variant can occur (a (T, 4) boolean table, one row per position). Two variants can be
combined only if their labels intersect at every position; the combination gets the intersection.
Merging two variants: union of boxes and union of labels (sound: the merged variant covers both).

Attention at one query variant: keys whose share is provably <= DELTA enter through the hull of
their (compatible) variants. The other keys are taken ONE AT A TIME: partial states remember which
variant was chosen for each processed key; after every key the partial states whose output boxes
(computed with hulls for keys not yet processed) lie within TOL_HEAD of each other are merged
(chosen boxes and labels united). No division by the softmax normaliser: shares are bounded through
score differences and the sum-to-one constraint (fractional knapsack)."""
import math, time, torch
from sibp import imat, rms_box, mul_box
from boxes import Boxes, knap_vec, dot_box
torch.set_default_dtype(torch.float64)

def compatible(a, b): return bool((a & b).any(-1).all())

class Boxes2(Boxes):
    def __init__(self, sd, tol=1.0, tol_head=None, delta=1e-6, max_states=3000):
        super().__init__(sd, tol=tol, delta=delta)
        self.tol_head = tol / 2 if tol_head is None else tol_head
        self.max_states = max_states

    def out_box(self, i, s_lo, s_hi, u_lo, u_hi):
        """s_lo/s_hi (n, H), u_lo/u_hi (n, H, d): attention output box (sum over heads)."""
        n = s_lo.shape[0]; eye = torch.eye(n, dtype=torch.bool)
        lo = torch.zeros(self.d); hi = torch.zeros(self.d)
        for h in range(self.H):
            D_lo = s_lo[:, None, h] - s_hi[None, :, h]; D_hi = s_hi[:, None, h] - s_lo[None, :, h]
            alo = 1 / (1 + torch.where(eye, 0.0, torch.exp(D_hi)).sum(0))
            ahi = 1 / (1 + torch.where(eye, 0.0, torch.exp(D_lo)).sum(0))
            l_, h_ = knap_vec(alo, ahi, u_lo[:, h], u_hi[:, h])
            lo += l_; hi += h_
        return lo, hi

    def attend(self, l, i, qv, keys):
        H, dh, d = self.H, self.dh, self.d
        qlo, qhi, qlab = qv
        q_self, k_self, u_self = self.kv(l, qlo, qhi, i)
        n = i + 1
        # per key position: compatible variants with (s_lo (H,), s_hi (H,), u_lo (H,d), u_hi (H,d), lab)
        cand = []
        for j in range(i):
            row = []
            for (kk, uu, lab) in keys[j]:
                if not compatible(lab, qlab): continue
                sl = torch.stack([dot_box(q_self[h][0], q_self[h][1], kk[h][0][None], kk[h][1][None])[0][0] for h in range(H)]) / math.sqrt(dh)
                sh = torch.stack([dot_box(q_self[h][0], q_self[h][1], kk[h][0][None], kk[h][1][None])[1][0] for h in range(H)]) / math.sqrt(dh)
                row.append((sl, sh, torch.stack([uu[h][0] for h in range(H)]), torch.stack([uu[h][1] for h in range(H)]), lab))
            cand.append(row)
        ss = [dot_box(q_self[h][0], q_self[h][1], k_self[h][0][None], k_self[h][1][None]) for h in range(H)]
        self_s = (torch.stack([s[0][0] for s in ss]) / math.sqrt(dh), torch.stack([s[1][0] for s in ss]) / math.sqrt(dh))
        self_u = (torch.stack([u_self[h][0] for h in range(H)]), torch.stack([u_self[h][1] for h in range(H)]))
        def hull(row):
            return (torch.stack([r[0] for r in row]).min(0).values, torch.stack([r[1] for r in row]).max(0).values,
                    torch.stack([r[2] for r in row]).min(0).values, torch.stack([r[3] for r in row]).max(0).values)
        H_all = [hull(row) for row in cand] + [(self_s[0], self_s[1], self_u[0], self_u[1])]
        s_lo = torch.stack([x[0] for x in H_all]); s_hi = torch.stack([x[1] for x in H_all])
        # relevant keys: more than one compatible variant and share possibly > DELTA in some head
        rel = []
        for j in range(i):
            if len(cand[j]) < 2: continue
            for h in range(H):
                others = torch.cat([s_lo[:j, h], s_lo[j + 1:, h]])
                ub = 1 / (1 + torch.exp(others - s_hi[j, h]).sum())
                if ub > self.delta: rel.append((ub.item(), j)); break
        rel = [j for _, j in sorted(rel, reverse=True)]
        # partial state: (label, {j: (s_lo, s_hi, u_lo, u_hi)})
        states = [(qlab.clone(), {})]
        def state_arrays(st):
            lab, ch = st
            S_lo, S_hi, U_lo, U_hi = [], [], [], []
            for j in range(n):
                if j == i: x = H_all[i]
                elif j in ch: x = ch[j]
                else:
                    row = [r for r in cand[j] if compatible(r[4], lab)] or cand[j]
                    x = hull(row)
                S_lo.append(x[0]); S_hi.append(x[1]); U_lo.append(x[2]); U_hi.append(x[3])
            return torch.stack(S_lo), torch.stack(S_hi), torch.stack(U_lo), torch.stack(U_hi)
        for j in rel:
            new = []
            for lab, ch in states:
                for r in cand[j]:
                    if not compatible(lab, r[4]): continue
                    ch2 = dict(ch); ch2[j] = r[:4]
                    new.append((lab & r[4], ch2))
            # merge by output box
            boxes = [self.out_box(i, *state_arrays(st)) for st in new]
            merged = []                        # (out_lo, out_hi, label, chosen)
            for (olo, ohi), (lab, ch) in zip(boxes, new):
                for idx, (mlo, mhi, mlab, mch) in enumerate(merged):
                    ul, uh = torch.minimum(mlo, olo), torch.maximum(mhi, ohi)
                    if (uh - ul).max() <= self.tol_head:
                        uni = {jj: (torch.minimum(mch[jj][0], ch[jj][0]), torch.maximum(mch[jj][1], ch[jj][1]),
                                    torch.minimum(mch[jj][2], ch[jj][2]), torch.maximum(mch[jj][3], ch[jj][3])) for jj in ch}
                        merged[idx] = (ul, uh, mlab | lab, uni); break
                else:
                    merged.append((olo, ohi, lab, ch))
            states = [(m[2], m[3]) for m in merged]
            self.stats['max_states'] = max(self.stats.get('max_states', 0), len(states))
            if len(states) > self.max_states:
                raise RuntimeError(f'too many partial states at position {i}: {len(states)}')
        outs = []
        for lab, ch in states:
            alo, ahi = self.out_box(i, *state_arrays((lab, ch)))
            outs.append((qlo + alo, qhi + ahi, lab))
        return outs

    def merge_lab(self, items):
        out = []
        for lo, hi, lab in items:
            for idx, (ol, oh, olab) in enumerate(out):
                ul, uh = torch.minimum(ol, lo), torch.maximum(oh, hi)
                if (uh - ul).max() <= self.tol:
                    out[idx] = (ul, uh, olab | lab); break
            else:
                out.append((lo.clone(), hi.clone(), lab.clone()))
        return out

    def layer(self, l, states, only_last=False):
        T = len(states)
        keys = []
        for j in range(T):
            row = []
            for (lo, hi, lab) in states[j]:
                _, k, u = self.kv(l, lo, hi, j)
                row.append((k, u, lab))
            keys.append(row)
        new = []
        for i in range(T):
            if only_last and i < T - 1: new.append(None); continue
            items = []
            for qv in states[i]:
                for (lo, hi, lab) in self.attend(l, i, qv, keys[:i]):
                    mlo, mhi = self.mlp(l, lo, hi)
                    items.append((mlo, mhi, lab))
            new.append(self.merge_lab(items))
        return new

    def bounds(self, allowed, c=2):
        T = len(allowed); E = self.W('tok_emb.weight')
        full = torch.zeros(T, 4, dtype=torch.bool)
        for j, toks in enumerate(allowed): full[j, toks] = True
        states = []
        for j, toks in enumerate(allowed):
            row = []
            for t in toks:
                lab = full.clone(); lab[j] = False; lab[j, t] = True
                row.append((E[t].clone(), E[t].clone(), lab))
            states.append(row)
        states = self.layer(0, states)
        self.stats['variants_L1'] = [len(s) for s in states]
        self.stats['width_L1'] = max((hi - lo).max().item() for s in states for lo, hi, _ in s)
        last = self.layer(1, states, only_last=True)[-1]
        self.stats['variants_last'] = len(last)
        Wu = self.W('lm_head.weight'); plo, phi = 1.0, 0.0
        for lo, hi, _ in last:
            fl, fh = rms_box(lo, hi, self.W('norm_f.weight'), self.eps)
            dlo, dhi = [], []
            for j in range(4):
                if j == c: continue
                l_, h_ = imat((Wu[c] - Wu[j])[None], fl, fh)
                dlo.append(l_[0]); dhi.append(h_[0])
            dlo, dhi = torch.stack(dlo), torch.stack(dhi)
            plo = min(plo, (1 / (1 + torch.exp(-dlo).sum())).item())
            phi = max(phi, (1 / (1 + torch.exp(-dhi).sum())).item())
        return plo, phi

if __name__ == '__main__':
    import sys
    sd = torch.load('/home/claude/nerode/out/ckpt/567d2a14bff5902d.pt', map_location='cpu')
    PAT = [1, 2, 1, 2, 1, 2, 1, 1]
    tol, delta = float(sys.argv[1]), float(sys.argv[2]); ks = [int(a) for a in sys.argv[3:]]
    for k in ks:
        for name, suf in (('trig', PAT), ('near', PAT[:-1] + [2])):
            B = Boxes2(sd, tol=tol, delta=delta)
            allowed = [[3]] + [[0, 1, 2]] * k + [[t] for t in suf]
            t0 = time.time()
            try:
                lo, hi = B.bounds(allowed)
                print(f'B2 tol={tol} delta={delta} k={k:2d} {name}: P(2) in [{lo:.4f}, {hi:.4f}]  variants L1 max {max(B.stats["variants_L1"])}, '
                      f'last {B.stats["variants_last"]}, max partial states {B.stats.get("max_states", 0)}, widest box {B.stats["width_L1"]:.2f}  ({time.time()-t0:.1f} s)', flush=True)
            except RuntimeError as e:
                print(f'B2 tol={tol} delta={delta} k={k:2d} {name}: {e}  ({time.time()-t0:.1f} s)', flush=True)
