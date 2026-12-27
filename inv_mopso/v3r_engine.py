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


def fit_logreg_sub(xs, y01, lam=0.20, max_iter=8):
    n, k = xs.shape
    xa = np.hstack([xs, np.ones((n, 1), dtype=np.float64)])
    theta = np.zeros(k + 1, dtype=np.float64)
    p_bar = float(np.clip(y01.mean(), 1e-4, 1.0 - 1e-4))
    theta[-1] = np.log(p_bar / (1.0 - p_bar))
    pen = np.diag(np.concatenate([np.full(k, lam), [1e-8]]))
    for _ in range(max_iter):
        eta = np.clip(xa @ theta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        g = (xa.T @ (p - y01)) / n + np.concatenate([lam * theta[:-1], [0.0]])
        wt = np.maximum(p * (1.0 - p), 1e-6)
        h = ((xa.T * wt) @ xa) / n + pen
        step = np.linalg.solve(h, g)
        theta -= step
        if float(np.max(np.abs(step))) < 1e-5:
            break
    return theta[:-1], float(theta[-1])


def fit_hinge_ridge_sub(xs_std, y, lam=0.25):
    phi = hinge_expand(xs_std)
    n, d = phi.shape
    b0 = float(y.mean())
    yc = y - b0
    pm = phi.mean(axis=0)
    pc = phi - pm
    gram = (pc.T @ pc) / n + lam * np.eye(d)
    rhs = (pc.T @ yc) / n
    w = np.linalg.solve(gram, rhs)
    intercept = b0 - float(pm @ w)
    return w, intercept


def prepare_split(blocks_dict, train_block_names, model, mode):
    """mode: 'microbiome_clr', 'rnaseq_znorm', or 'synthetic'."""
    raw_all = np.concatenate([xr for b in train_block_names for _, xr, _ in blocks_dict[b]], axis=0)
    fill = None
    if mode == 'microbiome_clr':
        prev = (raw_all > 0.0).mean(axis=0)
        sd_raw = raw_all.std(axis=0)
        feat_mask = np.flatnonzero((prev >= 0.05) & (sd_raw > 1e-12))
        xform = clr_transform
    elif mode == 'rnaseq_znorm':
        complete = np.isfinite(raw_all).all(axis=0)
        sd_raw = np.zeros(raw_all.shape[1])
        sd_raw[complete] = raw_all[:,complete].std(axis=0)
        nz = np.flatnonzero(sd_raw > 1e-8)
        top_k = min(1000, len(nz))
        feat_mask = np.sort(nz[np.argpartition(sd_raw[nz], -top_k)[-top_k:]])
        if not top_k:
            raise ValueError('No complete nonconstant training genes')
        fill = np.median(raw_all[:,feat_mask],axis=0)
        def xform(a):
            return row_znorm(np.where(np.isfinite(a),a,fill))
    else:
        feat_mask = np.arange(raw_all.shape[1], dtype=np.intp)
        xform = lambda a: a

    p_eff = len(feat_mask)
    tr_blocks = []
    for b in train_block_names:
        subs = [(sn, xform(xr[:, feat_mask]), y) for sn, xr, y in blocks_dict[b]]
        tr_blocks.append((b, subs))

    folds = []
    signed_block = []
    per_block_top = []
    for j, (bname, subs) in enumerate(tr_blocks):
        other_x = np.concatenate([sx for k, (_, osb) in enumerate(tr_blocks) if k != j for _, sx, _ in osb], axis=0)
        other_y = np.concatenate([sy for k, (_, osb) in enumerate(tr_blocks) if k != j for _, _, sy in osb], axis=0)
        mu = other_x.mean(axis=0)
        sd = other_x.std(axis=0)
        safe_sd = np.where(sd > 1e-12, sd, 1.0)
        x_std = (other_x - mu) / safe_sd

        if model == 'hinge_ridge':
            phi = hinge_expand(x_std)
            pm = phi.mean(axis=0)
            pc = phi - pm
            yc = other_y - float(other_y.mean())
            gram = (pc.T @ pc) / len(pc) + 0.25 * np.eye(2 * p_eff)
            rhs = (pc.T @ yc) / len(yc)
            val_subs = [(hinge_expand((sx - mu) / safe_sd) - pm, sy) for _, sx, sy in subs]
            folds.append((gram, rhs, None, None, val_subs))
        else:
            y01 = (other_y > 0).astype(np.float64)
            val_subs = [((sx - mu) / safe_sd, sy) for _, sx, sy in subs]
            folds.append((None, None, x_std.copy(), y01, val_subs))

        sub_sr, sub_abs = [], []
        for _, sx, sy in subs:
            eff = 2.0 * auc_batch(sx.T, sy) - 1.0
            ab = np.abs(eff)
            gt = (ab[:, None] > ab[None, :]).sum(axis=1)
            eq = (ab[:, None] == ab[None, :]).sum(axis=1)
            rk = 1.0 + gt + 0.5 * (eq - 1.0)
            sub_sr.append(rk * np.sign(eff))
            sub_abs.append(ab)
        signed_block.append(np.mean(sub_sr, axis=0))
        per_block_top.append(np.argsort(-np.mean(sub_abs, axis=0), kind='stable'))

    x_tr_full = np.concatenate([sx for _, subs in tr_blocks for _, sx, _ in subs], axis=0)
    y_tr_full = np.concatenate([sy for _, subs in tr_blocks for _, _, sy in subs], axis=0)
    mu_full = x_tr_full.mean(axis=0)
    sd_full = x_tr_full.std(axis=0)
    safe_sd_full = np.where(sd_full > 1e-12, sd_full, 1.0)
    x_all_std = (x_tr_full - mu_full) / safe_sd_full

    corr = np.abs((x_all_std.T @ x_all_std) / len(x_all_std))
    np.fill_diagonal(corr, 0.0)
    partners = []
    for f in range(p_eff):
        row = corr[f]
        cand = np.flatnonzero(row >= 0.45)
        if len(cand) > 0:
            cand = cand[np.argsort(-row[cand], kind='stable')[:8]]
        partners.append(cand)

    ranks = np.argsort(-np.abs(np.mean(signed_block, axis=0)), kind='stable')
    return {
        'fill':fill, 'model': model, 'mode': mode, 'p_eff': p_eff, 'feat_mask': feat_mask,
        'folds': folds, 'ranks': ranks, 'corr': corr, 'partners': partners,
        'per_block_top': per_block_top, 'x_all': x_all_std, 'y_all': y_tr_full,
        'mu_full': mu_full, 'sd_full': safe_sd_full, 'xform': xform,
    }


def eval_panel(prep, panel):
    idx = np.asarray(panel, dtype=np.intp)
    folds = prep['folds']
    model = prep['model']
    p_eff = prep['p_eff']
    m_folds = len(folds)
    k = len(idx)
    aucs = np.empty(m_folds, dtype=np.float64)

    if model == 'hinge_ridge':
        h_idx = np.concatenate([idx, idx + p_eff])
        w_mat = np.empty((m_folds, k, 2), dtype=np.float64)
        for m, (gram, rhs, _, _, val_subs) in enumerate(folds):
            sub_g = gram[h_idx[:, None], h_idx[None, :]]
            w = np.linalg.solve(sub_g, rhs[h_idx])
            w_mat[m, :, 0] = w[:k]
            w_mat[m, :, 1] = w[k:]
            aucs[m] = float(np.mean([auc_1d(rowdot(vp[:, h_idx], w), vy) for vp, vy in val_subs]))
        # Vector-norm Jackknife Fold-Weight Consistency (zero extra fits)
        w_mean = w_mat.mean(axis=0)  # (k, 2)
        mean_norm = np.linalg.norm(w_mean, axis=1)
        se_jack = np.sqrt(((m_folds - 1.0) / m_folds) * np.sum((w_mat - w_mean[None, :, :]) ** 2, axis=(0, 2)))
        t_stat = mean_norm / (se_jack + 0.05)
        stab = t_stat / (1.0 + t_stat)
    else:
        w_mat = np.empty((m_folds, k), dtype=np.float64)
        for m, (_, _, x_tr, y01, val_subs) in enumerate(folds):
            w, _ = fit_logreg_sub(x_tr[:, idx], y01, lam=0.20, max_iter=6)
            w_mat[m] = w
            aucs[m] = float(np.mean([auc_1d(rowdot(vx[:, idx], w), vy) for vx, vy in val_subs]))
        w_mean = w_mat.mean(axis=0)
        se_jack = np.sqrt(((m_folds - 1.0) / m_folds) * np.sum((w_mat - w_mean[None, :]) ** 2, axis=0))
        t_stat = np.abs(w_mean) / (se_jack + 0.05)
        stab = t_stat / (1.0 + t_stat)

    obj = np.array([1.0 - float(aucs.mean()), 1.0 - float(aucs.min()), float(k)], dtype=np.float64)
    return obj, aucs, stab


def predict_single_panel(prep, outer_subs, panel):
    idx = np.asarray(panel, dtype=np.intp)
    xs = prep['x_all'][:, idx]
    y = prep['y_all']
    model = prep['model']
    feat_mask = prep['feat_mask']
    mu, sd, xform = prep['mu_full'], prep['sd_full'], prep['xform']

    if model == 'hinge_ridge':
        w, b0 = fit_hinge_ridge_sub(xs, y, lam=0.25)
        sub_scores = []
        for sn, x_raw, ty in outer_subs:
            xt = (xform(x_raw[:, feat_mask]) - mu) / sd
            sc = rowdot(hinge_expand(xt[:, idx]), w) + b0
            sub_scores.append((sn, sc, ty))
        return sub_scores, w, b0
    else:
        w, b0 = fit_logreg_sub(xs, (y > 0).astype(np.float64), lam=0.20, max_iter=10)
        sub_scores = []
        for sn, x_raw, ty in outer_subs:
            xt = (xform(x_raw[:, feat_mask]) - mu) / sd
            lin = rowdot(xt[:, idx], w) + b0
            # Probability centered at 0 (prob - 0.5) so threshold 0 works identically across ensemble members
            sc = 1.0 / (1.0 + np.exp(-np.clip(lin, -20.0, 20.0))) - 0.5
            sub_scores.append((sn, sc, ty))
        return sub_scores, w, b0


def evaluate_panel_ensemble(prep, outer_subs, panels):
    """Evaluate 1 panel or an ensemble of E panels by averaging predicted scores/probabilities."""
    all_sub = None
    for p in panels:
        sub_sc, _, _ = predict_single_panel(prep, outer_subs, p)
        if all_sub is None:
            all_sub = [[sn, sc.copy(), ty] for sn, sc, ty in sub_sc]
        else:
            for k, (_, sc, _) in enumerate(sub_sc):
                all_sub[k][1] += sc
    m = float(len(panels))
    aucs, baccs, accs = [], [], []
    for _, sc_sum, ty in all_sub:
        sc = sc_sum / m
        aucs.append(auc_1d(sc, ty))
        baccs.append(bal_acc_1d(sc, ty, thresh=0.0))
        accs.append(float((np.where(sc >= 0.0, 1.0, -1.0) == ty).mean()))
    union_size = len(set(int(f) for p in panels for f in p))
    mean_k = float(np.mean([len(p) for p in panels]))
    return {
        'auroc': float(np.mean(aucs)),
        'bal_acc': float(np.mean(baccs)),
        'acc': float(np.mean(accs)),
        'mean_k': mean_k,
        'union_k': union_size,
        'panels':[p.tolist() for p in panels],
        'subgroups': [dict(name=sn,score=(z/m).tolist(),y=y.tolist()) for sn,z,y in all_sub],
    }
