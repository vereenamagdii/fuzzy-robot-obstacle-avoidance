"""AI312 Computational Intelligence - Task 2
Optimization of the fuzzy controller's distance membership-function parameters
with a Genetic Algorithm, Particle Swarm Optimization and Ant Colony Optimization.

Runs end to end with: python task2_optimization.py
"""

import numpy as np, time
import matplotlib.pyplot as plt


D = np.linspace(0, 100, 101)          # test distances (cm)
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


# decision vector p = [n1, n2, m1, m2, m3, f1, f2]
BASE = np.array([15, 35, 20, 50, 80, 65, 85], float)   # Task 1 values
LB = np.array([2, 15, 5, 30, 55, 40, 60], float)
UB = np.array([40, 60, 40, 70, 95, 80, 99], float)

def repair(p):
    p = np.clip(p, LB, UB).copy()
    p[1] = max(p[1], p[0] + 1)
    p[3] = min(max(p[3], p[2] + 1), p[4] - 1)
    p[6] = max(p[6], p[5] + 1)
    return p

def controller(p, d):
    n1, n2, m1, m2, m3, f1, f2 = p
    mn = trap(d, 0, 0, n1, n2); mm = tri(d, m1, m2, m3); mf = trap(d, f1, f2, 100, 100)
    d = np.atleast_1d(d)
    agg = np.maximum.reduce([np.minimum(mn[:, None], SLOW[None, :]),
                             np.minimum(mm[:, None], MED[None, :]),
                             np.minimum(mf[:, None], FAST[None, :])])
    s = agg.sum(axis=1)
    return np.where(s > 1e-9, (agg * V).sum(axis=1) / np.maximum(s, 1e-9), 25.0)   # centroid


# target safe-speed profile: slow near the obstacle, smoothly faster when far
t = np.clip((D - 10) / 75, 0, 1)
TARGET = 50 * (3 * t**2 - 2 * t**3)

def fitness(p):
    """cost = weighted squared error; going faster than the safe speed is penalised 3x."""
    p = repair(p)
    e = controller(p, D) - TARGET
    w = np.where(e > 0, 3.0, 1.0)
    return float(np.mean(w * e**2))


def run_ga(seed, pop=30, gens=60, pc=0.8, pm=0.15):
    rng = np.random.default_rng(seed)
    P = rng.uniform(LB, UB, (pop, 7)); hist = []
    for g in range(gens):
        f = np.array([fitness(x) for x in P]); hist.append(f.min())
        elite = P[f.argmin()].copy()
        new = [elite]
        while len(new) < pop:
            i = rng.choice(pop, 3); a = P[i[f[i].argmin()]]       # tournament
            j = rng.choice(pop, 3); b = P[j[f[j].argmin()]]
            if rng.random() < pc:                                  # blend crossover
                al = rng.uniform(-0.1, 1.1, 7); c = al * a + (1 - al) * b
            else: c = a.copy()
            m = rng.random(7) < pm
            c[m] += rng.normal(0, 0.1, m.sum()) * (UB - LB)[m]     # mutation
            new.append(np.clip(c, LB, UB))
        P = np.array(new)
    f = np.array([fitness(x) for x in P]); hist.append(f.min())
    return repair(P[f.argmin()]), f.min(), hist


def run_pso(seed, n=30, iters=60, w=0.7, c1=1.5, c2=1.5):
    rng = np.random.default_rng(seed)
    X = rng.uniform(LB, UB, (n, 7)); Vl = np.zeros((n, 7))
    pb = X.copy(); pf = np.array([fitness(x) for x in X])
    gb = pb[pf.argmin()].copy(); gf = pf.min(); hist = []
    for it in range(iters):
        r1, r2 = rng.random((n, 7)), rng.random((n, 7))
        Vl = w * Vl + c1 * r1 * (pb - X) + c2 * r2 * (gb - X)
        X = np.clip(X + Vl, LB, UB)
        f = np.array([fitness(x) for x in X])
        im = f < pf; pb[im] = X[im]; pf[im] = f[im]
        if pf.min() < gf: gf = pf.min(); gb = pb[pf.argmin()].copy()
        hist.append(gf)
    hist.append(gf)
    return repair(gb), gf, hist
def run_aco(seed, ants=30, iters=60, K=25, rho=0.2, q0=0.2):
    rng = np.random.default_rng(seed)
    grid = [np.linspace(LB[i], UB[i], K) for i in range(7)]   # discretised candidates
    tau = np.ones((7, K)); best = None; bf = np.inf; hist = []
    for it in range(iters):
        sols = []
        for a in range(ants):
            idx = np.empty(7, int)
            for i in range(7):
                pr = tau[i] / tau[i].sum()
                idx[i] = tau[i].argmax() if rng.random() < q0 else rng.choice(K, p=pr)
            p = np.array([grid[i][idx[i]] for i in range(7)]); f = fitness(p)
            sols.append((f, idx))
            if f < bf: bf, best = f, p.copy()
        tau *= (1 - rho)                                       # evaporation
        sols.sort(key=lambda s: s[0])
        for f, idx in sols[:5]:                                # best ants deposit
            for i in range(7): tau[i, idx[i]] += 1.0 / (1.0 + f)
        hist.append(bf)
    hist.append(bf)
    return repair(best), bf, hist

res = {}; base_cost = fitness(BASE)
print("Task 1 (original) cost: %.3f" % base_cost)
for name, fn in [("GA", run_ga), ("PSO", run_pso), ("ACO", run_aco)]:
    costs, times, bestp, besth, bestc = [], [], None, None, np.inf
    for sd in range(10):
        t0 = time.time(); p, c, h = fn(sd); times.append(time.time() - t0)
        costs.append(c)
        if c < bestc: bestc, bestp, besth = c, p, h
    res[name] = dict(best=bestc, mean=float(np.mean(costs)), std=float(np.std(costs)),
                     worst=float(np.max(costs)), time=float(np.mean(times)),
                     params=[round(float(x), 2) for x in bestp], hist=[float(x) for x in besth])
print("%-8s %9s %9s %7s %9s %9s" % ("Method","Best","Mean","Std","Worst","Time(s)"))
print("%-8s %9.2f" % ("Task 1", base_cost))
for n in ["GA","PSO","ACO"]:
    x = res[n]; print("%-8s %9.2f %9.2f %7.2f %9.2f %9.2f" % (n, x["best"], x["mean"], x["std"], x["worst"], x["time"]))
print()
print("%-8s %s" % ("", "   n1     n2     m1     m2     m3     f1     f2"))
print("%-8s %s" % ("Task 1", " ".join("%6.2f" % v for v in BASE)))
for n in ["GA","PSO","ACO"]: print("%-8s %s" % (n, " ".join("%6.2f" % v for v in res[n]["params"])))


cols = {"GA": "tab:blue", "PSO": "tab:green", "ACO": "tab:red"}
plt.figure(figsize=(6.5, 4))
for n in cols: plt.plot(res[n]["hist"], label=n, color=cols[n])
plt.axhline(base_cost, ls="--", color="gray", label="Task 1 design")
plt.yscale("log"); plt.xlabel("Iteration / generation"); plt.ylabel("Best cost (log)")
plt.title("Convergence of GA, PSO and ACO (best run)"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.show()


plt.figure(figsize=(6.5, 4))
plt.plot(D, TARGET, "k", lw=2, label="Target safe speed")
plt.plot(D, controller(BASE, D), "--", color="gray", label="Task 1 design")
for n in cols: plt.plot(D, controller(np.array(res[n]["params"]), D), color=cols[n], label=n)
plt.xlabel("Distance to obstacle (cm)"); plt.ylabel("Speed (cm/s)")
plt.title("Speed vs distance before and after optimization"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.show()


fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
for a, (n, p) in zip(ax, [("Task 1", BASE)] + [(k, np.array(res[k]["params"])) for k in cols]):
    n1, n2, m1, m2, m3, f1, f2 = p
    a.plot(D, trap(D, 0, 0, n1, n2), label="Near"); a.plot(D, tri(D, m1, m2, m3), label="Medium"); a.plot(D, trap(D, f1, f2, 100, 100), label="Far")
    a.set_title(n); a.set_xlabel("Distance (cm)"); a.grid(alpha=.3)
ax[0].set_ylabel("Membership"); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
