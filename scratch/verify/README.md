# Bounds over sets of strings, from weights only (30.11.2026)

Model D = 2-layer pattern trigger, seed 1 (checkpoint 567d2a14bff5902d). Set of strings = BOS + k free
positions (any of 0, 1, 2) + a fixed suffix.

- realmodel.py, tablemodel.py, bounds_table.py — the model rewritten for auto_LiRPA (needs Python 3.11 and
  torch < 2.12, a separate venv; auto_LiRPA from github.com/Verified-Intelligence/auto_LiRPA). IBP and
  CROWN: vacuous / NaN already at k = 1.
- sibp.py — own interval bounds with structure (exact layer-1 tables, shares via score differences,
  shares sum to 1, exact RMSNorm range). Still vacuous: the true hidden states of the 3 strings differ
  by thousands, so any single convex enclosure fails.
- boxes.py — several boxes per position (merged only within TOL). Works: k = 1..6 tight
  (see journal 30.11.2026 ~15:40). Explodes at k = 8 (product of key variants).
- boxes_dp.py — attempt to sum attention key by key with merging; fails (normaliser Z can be ~1e-14).
- truth.py — exact P(2) range by enumerating strings (check only).

These scripts import `cg` (a copy of centigpt's model.py and config.py with the import path changed).
Run from a folder that has `cg/` next to them, e.g.
`python boxes.py 1.0 1e-6 1 2 4 6`.

Second round (30.11.2026, ~16:30):
- boxes2.py — labels on variants (which tokens at which positions produce them) + key-by-key merging
  that recomputes from merged hulls: worse (merged hulls of scores blow up).
- boxes3.py — labels + attention as unnormalised sums N, Z key by key (M = largest LOWER score, so
  Z >= 1). Exact in layer 1 (point queries); in layer 2 the division N/Z is loose. Needs the attention
  merge tolerance ~0.005, because interval bounds of the MLP amplify box widths ~100x.
- boxes4.py — hybrid (boxes3 in layer 1, boxes.py in layer 2): tight up to k = 6; at k = 8 a soft head
  at the position right after the free ones produces > 3000 distinguishable partial sums.
Usage: python boxes4.py <tol> <tol_head> <delta> <k...>, e.g. python boxes4.py 1.0 0.005 1e-6 2 4 6

Third round (30.11.2026, ~16:40):
- mlp_crown.py — CROWN bounds for one MLP block over boxes (auto_LiRPA; x / sqrt written as x * reciprocal).
- mlp_real.py — on real boxes from boxes4: input width 0.454 -> IBP 43, CROWN 28, sampled TRUE width >= 21.8.
  The MLP of layer 1 really amplifies ~50x; interval bounds are only ~2x loose. Better MLP bounds
  do not fix the explosion.

Fourth round (30.11.2026, ~17:00):
- boxes5.py — precision from the output backwards: each layer-1 position gets its own tolerance
  (one box -> 300 -> 100 -> 30 -> 10 -> 3 -> 1), raised only while the layer-2 share of the last
  position on it cannot be proven <= DELTA. k = 8: [0.819, 0.961] in 46 s; k = 10: [0.797, 0.967] in
  358 s (truth [0.881, 0.900]). Usage: python boxes5.py 1.0 0.005 1e-6 8

Fifth round (30.11.2026, ~17:30), speed:
- boxes6.py — k, v cache, extra coarse levels (3000, 1000). Grid merging and vectorised layer-1
  attention were tried (flags grid=, vector_attn=) and are WORSE: they merge less, variants explode.
  With the greedy layer-1 attention: k = 8 in 41 s (boxes5: 46 s). Profile: the time goes into the
  greedy merging of layer-1 attention partial states at tolerance 0.005 (needed because the layer-1
  MLP amplifies differences ~50x), repeated for every precision level of every position.
- boxes5.py: layer-1 fine positions now call self.attend (so subclasses can override it).
k = 12 with boxes5 did not finish in ~20 min.

Sixth round (30.11.2026, ~18:30), after three outside reviews (attention shares by token type):
- alpha.py — layer 1 at a position with a known token = function of attention shares alpha_h(c)
  (c in 0/1/2/BOS, 2 heads): state = MLP(E[t] + sum alpha U). Checked against the network (rel. err 2e-6).
  Exact range of any share over ALL strings by Dinkelbach (sum over positions of a max over 3 tokens).
- Step 2: exact share ranges at the read positions (tail+2, +5, +7) for k = 4..15: equal to enumeration
  for k <= 8, saturate with k, 0.05 s at k = 15.
- hull_check.py — step 3: points of the convex hull (mixtures of tokens per free position, used jointly)
  give P(2) in [0.878, 0.900] at k = 15 (real strings [0.871, 0.900]); control tail stays 0.280.
- alpha_bound.py — step 4, first try: one share box per (position, own token) -> state box -> layer 2.
  Vacuous: many positions have HARD switches (a head reads "the last 0, else BOS"): share box [0, 1]
  on two types, the box contains mixtures where the MLP output is wild (state widths up to 6e5).
  Convex relaxations cannot exclude the middle (Lagrangian gap = one whole key). These need discrete
  branching (which key wins); soft parts are exact through the share ranges.

Seventh round (30.11.2026, ~19:00), assembling hard branching + exact shares:
- boxes7.py — layer-1 variants by branch and bound over PRODUCT sets of strings (split a free position into
  "the token this head likes most" vs "the rest"), exact shares on each set; soft ranges covered by share
  cells. Works but slow; requiring narrow STATE boxes (tol 1) forces hundreds of share cells.
- propbb.py, run_pbb.py — property-directed: cells only at the read positions, refinement driven by the
  lower bound on P(2). k = 4: target 0.8 reached in 402 evaluations, 14 s ([0.8002, 0.9855]); boxes5 is faster.
  At k = 6 each evaluation is ~0.6 s: the unread positions are not provably negligible with coarse boxes,
  so layer 2 takes combinations of their variants. Open: prove "unread" directly from the share
  representation (layer-2 key score of position j as a function of its 6 shares), not from state boxes.

Eighth round (1.12.2026, night), one implementation of the design doc ("Nerode — дизайн метода", Google Docs):
- audit2.py — the method. Cells = product sets (+ share constraints at read positions). Layer 1: exact share
  ranges by vectorised Dinkelbach; state box = intervals AND mean-value form in share space (tail_mv.py),
  intersected. Layer 2 only at the last position; read positions found per cell; every other position gets a
  LOCAL case split (does not split the cell) until its layer-2 score is provably >= 25 below a read position
  (the ball bound after RMSNorm is intersected everywhere). Tail (layer-2 MLP + final norm + logits): intervals
  AND mean-value form over the input box. Heap of cells by the worst bound; splits: favourite token vs rest
  when a share is wider than 0.2, else halve the share interval with the largest (layer-2 share x width x |U|).
- tail_mv.py — mean-value form: g(x) in g(c) +- |J over the box| * half-width; interval Jacobians in forward
  mode (RMSNorm, SwiGLU). Plain intervals and CROWN/alpha-CROWN gave [0, 1] on a box where sampled truth is
  [0.79, 0.91]; this form gives useful bounds once the box is ~3x narrower (its error is quadratic in width).
- test_audit2.py — soundness against enumeration: every string lies in some leaf; its true P(2) is inside
  the leaf's interval; its true shares are inside the leaf's share boxes. PASS at k = 3, 4, 5, 6 (and control k=3).
- run_trig.py — driver. Results, suffix 12121211, "P(2) >= 0.8 for all strings":
    k:      4    6    8    10    12    15
    cells:  9    92   154  245   481   824     (token splits = k exactly)
    time:   7s   17s  56s  157s  296s  711s    (cloud CPU; enumeration on the same CPU: k=10 13s, k=12 144s,
                                                k=15 ~65 min estimated)
  Control 12121212, "P(2) <= 0.3": proved at k = 4, 6, 8.
- cg/ — copy of the centigpt model code used by the tests (import path changed).
Paths: the checkpoint is looked up at ../../out/ckpt/567d2a14bff5902d.pt relative to this folder.
