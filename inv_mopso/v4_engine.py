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
