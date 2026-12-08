"""Theorem 1.3 / Remark: second-order cost and vertical displacements.

For each n, draws independent samples, solves the exact assignment, and records
  X   = n (C_n - Dbar_n)                (scaled excess cost)
  Y   = (1/4) int_0^1 G_n^2             (predicted value)
  dev = < (sqrt(n) d - D G_n(u)/2)^2 >  (displacement error, should tend to 0)
Writes data/sim_cost.txt (summary) and data/sim_cost_samples.csv (every sample).
Run: python3 sim_cost.py   (about five minutes on two cores)
"""
import os, time
import numpy as np
from common import sample, optimal_edges, int_G2, G_at

rng = np.random.default_rng(20261208)
here = os.path.dirname(os.path.abspath(__file__)); data = os.path.join(here, "..", "data")
rows, lines = [], []
for n, R in [(100, 400), (400, 100), (1000, 30), (2000, 20), (4000, 4)]:
    t0 = time.time(); res = []
    for rep in range(R):
        a, u, b, v = sample(n, rng)
        r, c, C = optimal_edges(a, u, b, v)
        X = n * (C[r, c].mean() - (2 + b.mean() - a.mean()))
        Y = int_G2(u, v) / 4
        d = v[c] - u[r]; D = 2 + b[c] - a[r]
        dev = np.mean((np.sqrt(n) * d - 0.5 * D * G_at(u[r], u, v)) ** 2)
        res.append((X, Y, dev)); rows.append((n, rep, X, Y, dev))
    res = np.array(res)
    line = (f"n={n:5d} reps={R:4d}  mean X={res[:,0].mean():.4f}  mean Y={res[:,1].mean():.4f}  "
            f"mean|X-Y|={np.abs(res[:,0]-res[:,1]).mean():.4f}  mean dev={res[:,2].mean():.4f}  "
            f"({time.time()-t0:.0f}s)")
    print(line, flush=True); lines.append(line)
with open(os.path.join(data, "sim_cost.txt"), "w") as f:
    f.write("seed 20261208; X=n(C_n-Dbar_n), Y=(1/4)int G_n^2, dev=<(sqrt n d - D G_n(u)/2)^2>\n")
    f.write("\n".join(lines) + "\n")
np.savetxt(os.path.join(data, "sim_cost_samples.csv"), np.array(rows), delimiter=",",
           header="n,rep,X,Y,dev", comments="", fmt=["%d", "%d", "%.8f", "%.8f", "%.8f"])
