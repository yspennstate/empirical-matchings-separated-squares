# Programs for "Empirical Euclidean matchings between separated squares do not converge to a transport map"

Python 3 with NumPy, SciPy (`scipy.optimize.linear_sum_assignment` for the exact assignments) and SymPy.
Run from this directory; outputs go to `../data/`. Use at most two threads (`OMP_NUM_THREADS=2`).

| script | paper | output | time |
|---|---|---|---|
| `constants.py` | Remark 3.5 (constants of Thm 1.1, Cor 1.2(a), Remark 3.4, tangent lines and convexity constant of Prop 5.2, the value 1/12) | `constants.txt` | seconds |
| `sim_copula.py` | Remarks 3.6 and 4.1 (horizontal coupling of the exact optimizer at gaps 2, 20, 1.05) | `sim_copula.txt`, `edges_S2_n1000.npz` | ~4 min |
| `fit_copula.py` | Open problem 2 (family alpha(a)beta(b)D^gamma and the range of gamma where it satisfies Theorem 1.1(b); reads `edges_S2_n1000.npz`) | `fit_copula.txt` | seconds |
| `sim_cost.py` | Remark 5.5 (Theorem 1.3: second-order cost and displacements) | `sim_cost.txt`, `sim_cost_samples.csv` | ~6 min |

`common.py` holds the sampler, the exact assignment and the exact value of the integral of G_n^2.
Seeds are fixed in each script.
