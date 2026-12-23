"""AI312 Computational Intelligence - Task 3
An MLP is trained on 1000 samples of the fuzzy controller to reproduce its
distance -> speed mapping (system identification).

Runs end to end with: python task3_mlp_system_identification.py
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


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


rng = np.random.default_rng(42)
X = rng.uniform(0, 100, 1000).reshape(-1, 1)     # distance to obstacle (cm)
y = controller(BASE, X.ravel())                  # commanded speed (cm/s)
print('Dataset:', X.shape[0], 'samples | speed range %.2f to %.2f cm/s' % (y.min(), y.max()))

D = np.linspace(0, 100, 401)
true_curve = controller(BASE, D)

plt.figure(figsize=(6, 3.5))
plt.plot(D, true_curve, 'k-', lw=2, label='Fuzzy controller (true mapping)')
plt.scatter(X, y, s=5, alpha=0.4, label='Dataset samples')
plt.xlabel('Distance to obstacle (cm)'); plt.ylabel('Speed (cm/s)')
plt.title('Dataset: distance -> speed from the fuzzy controller')
plt.legend(); plt.grid(alpha=.3); plt.show()


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)


mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation='tanh',
                   solver='adam', learning_rate_init=0.002,
                   early_stopping=True, validation_fraction=0.15,
                   n_iter_no_change=40, max_iter=3000, random_state=42)
mlp.fit(X_train_s, y_train)
print('Training stopped after', mlp.n_iter_, 'iterations')


pred_train = mlp.predict(X_train_s)
pred_test = mlp.predict(X_test_s)

rmse = mean_squared_error(y_test, pred_test) ** 0.5
mae = mean_absolute_error(y_test, pred_test)
r2_test = r2_score(y_test, pred_test)
r2_train = r2_score(y_train, pred_train)
max_err = np.max(np.abs(y_test - pred_test))

print(f'Train R^2 : {r2_train:.5f}')
print(f'Test  R^2 : {r2_test:.5f}')
print(f'Test  RMSE: {rmse:.4f} cm/s')
print(f'Test  MAE : {mae:.4f} cm/s')
print(f'Max error : {max_err:.3f} cm/s')
baseline_rmse = mean_squared_error(y_test, np.full_like(y_test, y_train.mean())) ** 0.5
print(f'Baseline (always predicting the mean) RMSE: {baseline_rmse:.4f} cm/s')


plt.figure(figsize=(6, 3.2))
plt.plot(mlp.loss_curve_)
plt.xlabel('Iteration'); plt.ylabel('Training loss')
plt.title('Training loss per iteration')
plt.grid(alpha=.3); plt.show()


mlp_curve = mlp.predict(scaler.transform(D.reshape(-1, 1)))

plt.figure(figsize=(6, 3.5))
plt.plot(D, true_curve, 'k-', lw=2.2, label='Fuzzy controller (true)')
plt.plot(D, mlp_curve, 'r--', lw=1.4, label='MLP (learned)')
plt.xlabel('Distance to obstacle (cm)'); plt.ylabel('Speed (cm/s)')
plt.title('Learned mapping vs true controller mapping')
plt.legend(); plt.grid(alpha=.3); plt.show()


residuals = y_test - pred_test
order = np.argsort(X_test.ravel())
plt.figure(figsize=(6, 3.2))
plt.scatter(X_test.ravel()[order], residuals[order], s=6, alpha=0.5)
plt.axhline(0, color='black', lw=0.8)
plt.xlabel('Distance to obstacle (cm)'); plt.ylabel('Residual (cm/s)')
plt.title('Prediction error vs distance (test set)')
plt.grid(alpha=.3); plt.show()
