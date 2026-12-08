"""Exact and numerical checks of the constants in the paper.

Writes data/constants.txt.  Uses sympy for exact identities and scipy for
quadrature.  Run: python3 constants.py
"""
import os
import numpy as np
import sympy as sp
from scipy.integrate import quad, dblquad

out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

a, s, b, S, t, eps = sp.symbols("a s b S t epsilon", real=True)

# (1) the constant in Theorem 1.1(c): 2*int_{a<s} (s-a)/(2-a) = int (1-a)^2/(2-a) = log 2 - 1/2
I1 = sp.integrate(2 * sp.integrate((s - a) / (2 - a), (s, a, 1)), (a, 0, 1))
I2 = sp.integrate((1 - a) ** 2 / (2 - a), (a, 0, 1))
say("exact double integral:", sp.simplify(I1), "| exact single integral:", sp.simplify(I2),
    "| equals log2-1/2:", sp.simplify(I1 - (sp.log(2) - sp.Rational(1, 2))) == 0)
say("numerical value log2-1/2 =", float(sp.log(2) - sp.Rational(1, 2)))
v2, _ = dblquad(lambda ss, aa: 2 * (ss - aa) / (2 - aa), 0, 1, lambda aa: aa, lambda aa: 1)
say("nested quadrature:", v2)

# (2) multiplier in the absolute-continuity step: int_a^1 (2+b-s)/(2+b-a) ds
m = sp.integrate((2 + b - s) / (2 + b - a), (s, a, 1))
say("int_a^1 (2+b-s)/(2+b-a) ds - [(1-a) - (1-a)^2/(2(2+b-a))] =",
    sp.simplify(m - ((1 - a) - (1 - a) ** 2 / (2 * (2 + b - a)))))

# (3) gap S version: int_0^1 (1-a)^2/(S-a) da
IS = sp.integrate((1 - a) ** 2 / (S - a), (a, 0, 1), conds="none")
closed = sp.Rational(1, 2) - (S - 1) + (S - 1) ** 2 * sp.log(S / (S - 1))
for Sv in [sp.Rational(21, 20), sp.Rational(11, 10), sp.Rational(3, 2), 2, 3, 10, 20, 100]:
    num, _ = quad(lambda x: (1 - x) ** 2 / (float(Sv) - x), 0, 1)
    say(f"S={float(Sv):7.2f}: quadrature {num:.15f}  closed form {float(closed.subs(S, Sv)):.15f}")
x = sp.symbols("x", positive=True)  # x = 1/(S-1)
ser = sp.series(closed.subs(S, 1 + 1 / x), x, 0, 3).removeO()
say("expansion of the S-bound in x=1/(S-1):", sp.simplify(ser))

# (4) 9/16 and the guaranteed mass
p = sp.integrate(sp.integrate(1, (b, a + sp.Rational(1, 4), 1)), (a, 0, sp.Rational(3, 4))) * 2
say("P(|b-a|>1/4) under independence:", p, "| 9/16-(log2-1/2) =", float(p - (sp.log(2) - sp.Rational(1, 2))))

# (5) example density k = 1 + eps(2a-1)(2b-1): exact admissible range
k = 1 + eps * (2 * a - 1) * (2 * b - 1)
D = 2 + b - a
A = sp.expand(D * sp.diff(k, a) + k)      # numerator of d/da (k/D) times D^2
B = sp.expand(D * sp.diff(k, b) - k)      # numerator of d/db (k/D) times D^2
say("D k_a + k =", sp.factor(A - 1), "+ 1 ;  D k_b - k =", sp.factor(B + 1), "- 1")
fa = sp.lambdify(b, sp.expand((2 * b - 1) * (3 + 2 * b)))
fb = sp.lambdify(a, sp.expand((2 * a - 1) * (5 - 2 * a)))
g = np.linspace(0, 1, 100001)
say("range of (2b-1)(3+2b) on [0,1]:", fa(g).min(), fa(g).max(),
    "| range of (2a-1)(5-2a):", fb(g).min(), fb(g).max())
say("hence k/D is nondecreasing in a and nonincreasing in b exactly for -1/5 <= eps <= 1/3")
for ev in [-0.2, 1 / 3, -0.2001, 0.3334]:
    AA, BB = np.meshgrid(g[::500], g[::500], indexing="ij")
    kk = 1 + ev * (2 * AA - 1) * (2 * BB - 1); DD = 2 + BB - AA
    say(f"  eps={ev:+.4f}: min(D k_a + k)={(DD*2*ev*(2*BB-1)+kk).min():+.5f}, max(D k_b - k)={(DD*2*ev*(2*AA-1)-kk).max():+.5f}")

absint = sp.integrate(1 - 2 * a, (a, 0, sp.Rational(1, 2))) + sp.integrate(2 * a - 1, (a, sp.Rational(1, 2), 1))  # int |2a-1|
tv13 = sp.Rational(1, 3) * absint ** 2 / 2
say("total variation of the example with eps=1/3 from independence:", sp.nsimplify(tv13))

# (6) convexity constant: min of H''(d) = D^2/(D^2+d^2)^{3/2} over D in [1,3], |d| <= 1
DD, dd = np.meshgrid(np.linspace(1, 3, 2001), np.linspace(-1, 1, 2001), indexing="ij")
say("min H'' on D in [1,3], |d|<=1:", (DD ** 2 / (DD ** 2 + dd ** 2) ** 1.5).min(),
    "(attained at D=3,|d|=1: 9/10^{3/2} =", 9 / 10 ** 1.5, ")")
# denominator of H_D(d) = d^2/(sqrt(D^2+d^2)+D)
say("denominator range:", 2.0, "to", 3 + np.sqrt(10))

# (7) tangent line of H_D with slope p (exact check at rational points with p = 2r/(1+r^2), sqrt(1-p^2) rational)
Dp, dv = sp.symbols("D d", positive=True)
bad = 0
for Dv in [1, sp.Rational(3, 2), 2, sp.Rational(5, 2), 3]:
    for r in [sp.Rational(1, 7), sp.Rational(1, 3), sp.Rational(1, 2)]:
        pp = 2 * r / (1 + r ** 2); c = (1 - r ** 2) / (1 + r ** 2)   # c = sqrt(1-p^2)
        H = sp.sqrt(Dv ** 2 + dv ** 2) - Dv
        d0 = Dv * pp / c
        bad += sp.simplify(sp.diff(H, dv).subs(dv, d0) - pp) != 0
        bad += sp.simplify(H.subs(dv, d0) - pp * d0 - Dv * (c - 1)) != 0
say("tangent of slope p touches H_D at d0 = Dp/sqrt(1-p^2) with intercept D(sqrt(1-p^2)-1): failures =", bad, "of 30 exact checks")

# (8) E[(1/2) int B^2] = (1/2) int t(1-t) dt; and E[(1/4) int G_n^2] for finite n
say("E (1/2) int_0^1 B^2 =", sp.integrate(t * (1 - t), (t, 0, 1)) / 2)
say("E (1/4) int G_n^2 = (1/4) int 2 t(1-t) dt =", sp.integrate(2 * t * (1 - t), (t, 0, 1)) / 4, "(every n)")

h, G = sp.symbols("h G")
say("h G - h^2 - [G^2/4 - (h-G/2)^2] =", sp.expand(h * G - h ** 2 - (G ** 2 / 4 - (h - G / 2) ** 2)))

os.makedirs(os.path.join(os.path.dirname(__file__), "..", "data"), exist_ok=True)
with open(os.path.join(os.path.dirname(__file__), "..", "data", "constants.txt"), "w") as f:
    f.write("\n".join(out) + "\n")
