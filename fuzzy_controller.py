"""Fuzzy controller from Task 1 (distance to obstacle -> safe robot speed).

Extracted unchanged from the Task 2 and Task 3 notebooks so both scripts can
share it. Mamdani inference, centroid defuzzification.
"""

V = np.linspace(0, 50, 126)           # speed universe (cm/s)

def trap(x, a, b, c, d):
    x = np.asarray(x, float)
    left = np.where(b > a, (x - a) / max(b - a, 1e-9), (x >= a).astype(float))
    right = np.where(d > c, (d - x) / max(d - c, 1e-9), (x <= d).astype(float))
    return np.clip(np.minimum(np.minimum(left, 1), right), 0, 1)

def tri(x, a, b, c):
    return trap(x, a, b, b, c)

# speed sets stay fixed (from Task 1)
SLOW = trap(V, 0, 0, 5, 15); MED = tri(V, 10, 25, 40); FAST = trap(V, 30, 40, 50, 50)

BASE = np.array([15, 35, 20, 50, 80, 65, 85], float)   # Task 1 distance breakpoints

def controller(p, d):
    n1, n2, m1, m2, m3, f1, f2 = p
    mn = trap(d, 0, 0, n1, n2); mm = tri(d, m1, m2, m3); mf = trap(d, f1, f2, 100, 100)
    d = np.atleast_1d(d)
    agg = np.maximum.reduce([np.minimum(mn[:, None], SLOW[None, :]),
                             np.minimum(mm[:, None], MED[None, :]),
                             np.minimum(mf[:, None], FAST[None, :])])
    s = agg.sum(axis=1)
    return np.where(s > 1e-9, (agg * V).sum(axis=1) / np.maximum(s, 1e-9), 25.0)   # centroid
