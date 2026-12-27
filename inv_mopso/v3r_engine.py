"""Inv-MOPSO v3 core engine:
- Adaptive panel capacity K in [4, 32] with within-size FWC normalization
- Pareto-Knee Diversity Ensemble (E=7 non-dominated archive panels, zero extra fits)
- Shift-invariant within-sample preprocessing (CLR for microbiome, per-sample z-norm for RNA-seq)
- Fast Nonlinear Piecewise-Linear Hinge Basis (hinge_ridge) + Linear L2-Logistic (logreg)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import time
import numpy as np

clock = time.perf_counter

K_MIN, K_MAX = 4, 32
N_POP = 24
BUDGET = 600
E_ENS = 7


def rowdot(x,w):
    # One fixed reduction order per row including the final BLAS tail.
    return np.einsum('ij,j->i',np.ascontiguousarray(x),w,optimize=False)


def auc_1d(z, y):
    n_pos = int((y > 0).sum())
    n_neg = len(y) - n_pos
    order = np.argsort(z, kind='mergesort')
    zs = z[order]
    if np.any(np.diff(zs) == 0.0):
        pos = z[y > 0]
        neg = z[y < 0]
        return float(0.5 + 0.5 * np.sign(pos[:, None] - neg[None, :]).mean())
    ranks_sum = float((y[order] > 0) @ np.arange(1, len(y) + 1))
    return (ranks_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def auc_batch(z, y):
    n_pos = int((y > 0).sum())
    n_neg = len(y) - n_pos
    order = np.argsort(z, axis=-1)
    a = ((y[order] > 0) @ np.arange(1, len(y) + 1) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    ties = np.flatnonzero((np.diff(np.take_along_axis(z, order, axis=1), axis=1) == 0.0).any(axis=1))
    for j in ties:
        pos = z[j, y > 0]
        neg = z[j, y < 0]
        a[j] = 0.5 + 0.5 * np.sign(pos[:, None] - neg[None, :]).mean()
    return a


def bal_acc_1d(scores, y, thresh=0.0):
    pred_pos = scores >= thresh
    tpr = float(pred_pos[y > 0].mean())
    tnr = float((~pred_pos[y < 0]).mean())
    return 0.5 * (tpr + tnr)


def clr_transform(x_relab, eps=1e-6):
    # Strictly within-sample Centered Log-Ratio transform (zero leakage across samples)
    lx = np.log(np.maximum(x_relab, 0.0) + eps)
    return lx - lx.mean(axis=1, keepdims=True)


def row_znorm(x):
    # Strictly within-sample z-normalization (eliminates TPM vs FPKM multiplicative/additive shift)
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    return (x - mu) / np.where(sd > 1e-8, sd, 1.0)


def hinge_expand(x_std):
    # Maps (n, p) -> (n, 2p) with [max(0, z), min(0, z)] capturing nonlinear asymmetric thresholds
    return np.concatenate([np.maximum(x_std, 0.0), np.minimum(x_std, 0.0)], axis=1)
