"""Within-panel transformations, selectors and class-balanced prediction."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import sys
import time
import warnings
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3r_engine as V3

clock = time.perf_counter

K_MIN, K_MAX = 4, 16
N_POP = 24
BUDGET = 180
LAM_HINGE = 0.50
LAM_LOGREG = 0.40
K_PEN = 0.005


def rowdot(x, w):
    return np.einsum('ij,j->i', np.ascontiguousarray(x), w, optimize=False)


def sub_transform_raw(raw_sub, mode, fill_sub=None):
    """Strictly self-normalizing test-time transform using ONLY the k selected columns."""
    if mode == 'microbiome_sn':
        lx = np.log(np.maximum(raw_sub, 0.0) + 1e-6)
        return lx - lx.mean(axis=1, keepdims=True)
    x = np.where(np.isfinite(raw_sub), raw_sub, fill_sub) if fill_sub is not None else raw_sub
    return x - x.mean(axis=1, keepdims=True)


def sn_norm_prelogged(x_sub):
    return x_sub - x_sub.mean(axis=1, keepdims=True)


def class_weights(y):
    """Class-balanced sample weights summing to 1.0 (0.5 total positive, 0.5 total negative)."""
    pos = y > 0
    n_pos = max(1, int(pos.sum()))
    n_neg = max(1, len(y) - n_pos)
    return np.where(pos, 0.5 / n_pos, 0.5 / n_neg).astype(np.float64)


def fit_hinge_ridge_bal(xs_std, y, lam=LAM_HINGE):
    """Class-balanced L2 hinge ridge (exact linear solve, unpenalized intercept)."""
    phi = V3.hinge_expand(xs_std)
    sw = class_weights(y)
    b0 = float(sw @ y)
    yc = y - b0
    pm = sw @ phi
    pc = phi - pm
    gram = (pc.T * sw) @ pc + lam * np.eye(phi.shape[1])
    rhs = (pc.T * sw) @ yc
    w = np.linalg.solve(gram, rhs)
    return w, b0 - float(pm @ w)


def fit_logreg_bal(xs_std, y, lam=LAM_LOGREG, max_iter=10):
    """Class-balanced L2 logistic regression (damped Newton / IRLS, unpenalized intercept)."""
    n, k = xs_std.shape
    y01 = (y > 0).astype(np.float64)
    sw = class_weights(y)
    xa = np.hstack([xs_std, np.ones((n, 1), dtype=np.float64)])
    theta = np.zeros(k + 1, dtype=np.float64)
    pen = np.diag(np.concatenate([np.full(k, lam), [1e-8]]))
    for _ in range(max_iter):
        eta = np.clip(xa @ theta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        g = (xa.T * sw) @ (p - y01) + np.concatenate([lam * theta[:-1], [0.0]])
        wt = sw * np.maximum(p * (1.0 - p), 1e-6)
        h = (xa.T * wt) @ xa + pen
        step = np.linalg.solve(h, g)
        theta -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return theta[:-1], float(theta[-1])


def solve_lasso_converged(x, y, alphas):
    """Converged coordinate-descent LASSO path with automatic iteration escalation."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import lasso_path
    xf = np.asfortranarray(x)
    for max_it in (50000, 2000000):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                _, w, gap = lasso_path(xf, y, alphas=alphas, precompute=False, max_iter=max_it, tol=1e-7)
            if np.isfinite(w).all() and np.max(gap) <= 1e-6:
                return w.T
        except ConvergenceWarning:
            if max_it == 2000000:
                raise
    raise ArithmeticError('LASSO path did not converge')
