"""Theorem 1.1 and Corollary 1.2: horizontal coupling of the exact optimizer.

Gap S=2: pools the edges of R independent exact assignments with n=1000 and
  * bins (a,b) in 4x4 cells, estimates k (density of (a,b), integrated over w),
    and checks that k/D increases along a and decreases along b cell by cell;
  * reports Spearman's rho(a,b), P(|b-a|>1/4) and the total variation from the
    independent coupling on the 4x4 and 5x5 grids.
Also Spearman's rho and P(|b-a|>1/4) for n=100..2000, and the same pooled
statistics at gap S=20 (Corollary 1.2) and S=1.05.
Writes data/sim_copula.txt and data/edges_S2_n1000.npz (pooled (a,b,w)).
Run: python3 sim_copula.py   (about four minutes on one core)
"""
import os, time
import numpy as np
from scipy.stats import spearmanr
from common import sample, optimal_edges

rng = np.random.default_rng(7)
here = os.path.dirname(os.path.abspath(__file__)); data = os.path.join(here, "..", "data")
out = []
def say(s):
    print(s, flush=True); out.append(s)

def pooled(n, S, R):
    A, B, W = [], [], []
    for _ in range(R):
        a, u, b, v = sample(n, rng)
        r, c, _ = optimal_edges(a, u, b, v, S)
        aa, bb, uu, vv = a[r], b[c], u[r], v[c]
        # crossing height at abscissa (S+1)/2
        lam = ((S + 1) / 2 - aa) / (S + bb - aa)
        A.append(aa); B.append(bb); W.append(uu + lam * (vv - uu))
    return np.concatenate(A), np.concatenate(B), np.concatenate(W)

t0 = time.time()
A, B, W = pooled(1000, 2.0, 60)
np.savez_compressed(os.path.join(data, "edges_S2_n1000.npz"), a=A, b=B, w=W)
N = len(A)
say(f"S=2, n=1000, 60 samples, {N} edges ({time.time()-t0:.0f}s)")
say(f"  Spearman rho(a,b) = {spearmanr(A,B)[0]:+.4f};  P(|b-a|>1/4) = {np.mean(np.abs(B-A)>0.25):.4f}"
    f"  (independence 0.5625, guaranteed >= 0.3694)")
for m in (4, 5):
    H, _, _ = np.histogram2d(A, B, bins=m, range=[[0, 1], [0, 1]]); k = H / N * m * m
    say(f"  {m}x{m} binned total variation from independence: {0.5*np.mean(np.abs(k-1)):.4f}  (bound 0.1931)")
m = 4
H, _, _ = np.histogram2d(A, B, bins=m, range=[[0, 1], [0, 1]]); k = H / N * m * m
cc = (np.arange(m) + .5) / m; KD = k / (2 + cc[None, :] - cc[:, None])
say("  binned density k (rows: a cells, columns: b cells):")
for row in k: say("    " + "  ".join(f"{x:.3f}" for x in row))
da, db = np.diff(KD, axis=0), np.diff(KD, axis=1)
say(f"  differences of k/D along a: {np.sum(da>0)} of {da.size} positive, range [{da.min():.3f}, {da.max():.3f}]")
say(f"  differences of k/D along b: {np.sum(db<0)} of {db.size} negative, range [{db.min():.3f}, {db.max():.3f}]")
say(f"  binomial standard error of k per cell about {np.sqrt(m*m/N):.3f}")

for n, R in [(100, 600), (400, 150), (1000, 30), (2000, 10)]:
    a_, b_, _ = pooled(n, 2.0, R)
    say(f"S=2, n={n:5d}, {R:3d} samples: Spearman {spearmanr(a_,b_)[0]:+.4f}, P(|b-a|>1/4) {np.mean(np.abs(b_-a_)>0.25):.4f}")

for S, R in [(20.0, 20), (1.05, 20)]:
    a_, b_, _ = pooled(1000, S, R)
    say(f"S={S}, n=1000, {R} samples ({len(a_)} edges): Spearman {spearmanr(a_,b_)[0]:+.4f}, "
        f"P(|b-a|>1/4) {np.mean(np.abs(b_-a_)>0.25):.4f}")

with open(os.path.join(data, "sim_copula.txt"), "w") as f:
    f.write("seed 7\n" + "\n".join(out) + "\n")
