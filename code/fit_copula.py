"""Exploratory: compare the simulated horizontal coupling with the family
k_gamma(a,b) = alpha(a) beta(b) D^gamma, D = 2+b-a, with uniform marginals
(Sinkhorn scaling of D^gamma).  gamma=0 is independence; gamma=1/2 is the form
of the entropic selection on a ray in the plane; gamma=1 is the product form
k/D = alpha(a) beta(b).

Reads data/edges_S2_n1000.npz (written by sim_copula.py).  For each gamma it
reports a chi-square discrepancy on a 5x5 grid (pooled edges of 60 samples are
not independent, so no p-values are claimed), and checks whether k_gamma
satisfies the two monotonicity conditions of Theorem 1.1.  A final sweep over
gamma reports the smallest difference of k_gamma/D along a and the largest along b
(the monotonicity of Theorem 1.1(b) holds for 0 <= gamma <= 3 and fails, in both
variables, for gamma above about 3.07).
Writes data/fit_copula.txt.  Run: python3 fit_copula.py  (seconds)
"""
import os
import numpy as np

here = os.path.dirname(os.path.abspath(__file__)); data = os.path.join(here, "..", "data")
E = np.load(os.path.join(data, "edges_S2_n1000.npz")); A, B = E["a"], E["b"]; N = len(A)
out = []
def say(s):
    print(s, flush=True); out.append(s)

g = 400; x = (np.arange(g) + .5) / g; Dg = 2 + x[None, :] - x[:, None]
def sinkhorn(K):
    K = K.copy()
    for _ in range(3000):
        K /= K.mean(1, keepdims=True); K /= K.mean(0, keepdims=True)
    return K

from scipy.stats import spearmanr
say(f"{N} pooled edges, S=2, n=1000; empirical Spearman rho(a,b) = {spearmanr(A, B)[0]:+.4f}")
for m in (4, 5):
    H, _, _ = np.histogram2d(A, B, bins=m, range=[[0, 1], [0, 1]])
    say(f"grid {m}x{m}:")
    for gam in [0, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 3]:
        k = sinkhorn(Dg ** gam)
        P = k.reshape(m, g // m, m, g // m).mean((1, 3)) / m / m * N
        chi2 = ((H - P) ** 2 / P).sum()
        q = k / Dg
        inc_a = np.diff(q, axis=0).min() >= -1e-12; dec_b = np.diff(q, axis=1).max() <= 1e-12
        tv = 0.5 * np.mean(np.abs(k - 1))
        rho = 12 * np.mean((x[:, None] - .5) * (x[None, :] - .5) * k)
        say(f"  gamma={gam:4.2f}: chi2={chi2:7.1f}   TV(k,1)={tv:.4f}   Spearman={rho:+.4f}   "
            f"k/D increasing in a: {inc_a}, decreasing in b: {dec_b}")
say("monotonicity of k_gamma/D on the grid (Open problem 2):")
for gam in [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.05, 3.07, 3.08, 3.1, 4, 10]:
    q = sinkhorn(Dg ** gam) / Dg
    say(f"  gamma={gam:5.2f}: min difference of k/D along a {np.diff(q, axis=0).min():+.2e}, "
        f"max difference along b {np.diff(q, axis=1).max():+.2e}")
with open(os.path.join(data, "fit_copula.txt"), "w") as f:
    f.write("\n".join(out) + "\n")
