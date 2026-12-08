"""Shared helpers: sampling the two squares and solving the exact assignment."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def sample(n, rng):
    """Source (a,u) uniform on [0,1]^2; target (S+b, v), (b,v) uniform on [0,1]^2."""
    return rng.random(n), rng.random(n), rng.random(n), rng.random(n)


def optimal_edges(a, u, b, v, S=2.0):
    """Exact minimizer of the mean Euclidean edge length (Hungarian-type solver).

    Returns row and column indices of the optimal permutation and the cost matrix."""
    C = np.sqrt((S + b[None, :] - a[:, None]) ** 2 + (v[None, :] - u[:, None]) ** 2)
    r, c = linear_sum_assignment(C)
    return r, c, C


def int_G2(u, v):
    """Exact value of int_0^1 G_n(t)^2 dt, G_n = sqrt(n)(F_U - F_V)."""
    n = len(u)
    pts = np.concatenate([u, v]); jump = np.concatenate([np.ones(n), -np.ones(n)])
    o = np.argsort(pts); pts = pts[o]; jump = jump[o]
    level = np.cumsum(jump) / np.sqrt(n)              # value of G_n right after each point
    widths = np.diff(np.concatenate([pts, [1.0]]))
    return float(np.sum(level ** 2 * widths))


def G_at(x, u, v):
    """G_n evaluated at the points x (right-continuous empirical CDFs)."""
    n = len(u)
    return np.sqrt(n) * (np.searchsorted(np.sort(u), x, side="right")
                         - np.searchsorted(np.sort(v), x, side="right")) / n
