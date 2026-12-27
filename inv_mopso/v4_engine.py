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


def prepare_v4_split(blocks_dict, train_names, model, mode):
    """Strictly training-only eligibility, pre-log, screening statistics, and inner LOCO folds."""
    raw_all = np.concatenate([xr for b in train_names for _, xr, _ in blocks_dict[b]], axis=0)
    fill = None
    if mode == 'microbiome_sn':
        prev = (raw_all > 0.0).mean(axis=0)
        sd_raw = raw_all.std(axis=0)
        feat_mask = np.flatnonzero((prev >= 0.05) & (sd_raw > 1e-12))
    elif mode == 'expr_sn':
        complete = np.isfinite(raw_all).all(axis=0)
        sd_raw = np.zeros(raw_all.shape[1])
        sd_raw[complete] = raw_all[:, complete].std(axis=0)
        nz = np.flatnonzero(sd_raw > 1e-8)
        top_k = min(1000, len(nz))
        feat_mask = np.sort(nz[np.argpartition(sd_raw[nz], -top_k)[-top_k:]])
        fill = np.median(raw_all[:, feat_mask], axis=0)
    else:  # synth_sn (keep all P=1024 features)
        feat_mask = np.arange(raw_all.shape[1], dtype=np.intp)

    p_eff = len(feat_mask)
    tr_blocks = []
    for b in train_names:
        subs = []
        for sn, xr, y in blocks_dict[b]:
            xm = xr[:, feat_mask]
            if mode == 'microbiome_sn':
                xm = np.log(np.maximum(xm, 0.0) + 1e-6)
            elif mode == 'expr_sn':
                xm = np.where(np.isfinite(xm), xm, fill)
            subs.append((sn, xm, y))
        tr_blocks.append((b, subs))

    x_full_raw = np.concatenate([sx for _, subs in tr_blocks for _, sx, _ in subs], axis=0)
    y_full = np.concatenate([sy for _, subs in tr_blocks for _, _, sy in subs], axis=0)

    # Full-profile row-centered matrices (used ONLY for training-time univariate/L1 screening and full_all_oracle)
    x_full_rc = x_full_raw - x_full_raw.mean(axis=1, keepdims=True)
    mu_rc = x_full_rc.mean(axis=0)
    sd_rc = x_full_rc.std(axis=0)
    safe_sd_rc = np.where(sd_rc > 1e-12, sd_rc, 1.0)
    x_all_std = (x_full_rc - mu_rc) / safe_sd_rc
    corr = np.abs((x_all_std.T @ x_all_std) / len(x_all_std))
    np.fill_diagonal(corr, 0.0)

    # Signed block rankings and consistency
    signed_rank_blocks, signed_eff_blocks, block_means = [], [], []
    for _, subs in tr_blocks:
        sub_sr, sub_eff = [], []
        for _, sx, sy in subs:
            z = sx - sx.mean(axis=1, keepdims=True)
            eff = 2.0 * V3.auc_batch(z.T, sy) - 1.0
            ab = np.abs(eff)
            gt = (ab[:, None] > ab[None, :]).sum(axis=1)
            eq = (ab[:, None] == ab[None, :]).sum(axis=1)
            rk = 1.0 + gt + 0.5 * (eq - 1.0)
            sub_sr.append(rk * np.sign(eff))
            sub_eff.append(eff)
        signed_rank_blocks.append(np.mean(sub_sr, axis=0))
        signed_eff_blocks.append(np.mean(sub_eff, axis=0))
        block_means.append(np.concatenate([sx for _, sx, _ in subs], axis=0).mean(axis=0))

    ranks = np.argsort(-np.abs(np.mean(signed_rank_blocks, axis=0)), kind='stable')
    signed_eff_arr = np.array(signed_eff_blocks)
    mean_eff = signed_eff_arr.mean(axis=0)
    std_eff = signed_eff_arr.std(axis=0)
    cons_eff = mean_eff / (std_eff + 0.15)
    pos_ranks = np.argsort(-cons_eff, kind='stable')
    neg_ranks = np.argsort(cons_eff, kind='stable')
    abs_cons_ranks = np.argsort(-np.abs(cons_eff), kind='stable')

    blk_shift = np.std(np.array(block_means), axis=0)
    anchor_score = np.abs(mean_eff) + 0.5 * (blk_shift / (np.median(blk_shift) + 1e-8))
    if mode == 'microbiome_sn':
        prev_m = (raw_all[:, feat_mask] > 0.0).mean(axis=0)
        anchor_score = anchor_score + 2.0 * (1.0 - prev_m)
    anchor_ranks = np.argsort(anchor_score, kind='stable')

    # Raw-scale signed correlation for ratio/suppressor partner discovery
    xm_c = x_full_raw - x_full_raw.mean(axis=0)
    xm_sd = xm_c.std(axis=0)
    xm_std = xm_c / np.where(xm_sd > 1e-12, xm_sd, 1.0)
    raw_corr = (xm_std.T @ xm_std) / len(xm_std)
    np.fill_diagonal(raw_corr, 0.0)
    ratio_partners = []
    for f in range(p_eff):
        row = raw_corr[f]
        cand = np.flatnonzero(row >= 0.40)
        if len(cand) > 0:
            score = row[cand] * (1.0 + np.maximum(0.0, -np.sign(mean_eff[f]) * mean_eff[cand] * 3.0))
            cand = cand[np.argsort(-score, kind='stable')[:8]]
        ratio_partners.append(cand)

    folds = []
    for j, (_, subs) in enumerate(tr_blocks):
        tx = np.concatenate([sx for k, (_, osb) in enumerate(tr_blocks) if k != j for _, sx, _ in osb], axis=0)
        ty = np.concatenate([sy for k, (_, osb) in enumerate(tr_blocks) if k != j for _, _, sy in osb], axis=0)
        folds.append((tx, ty, subs))

    return dict(
        model=model, mode=mode, p_eff=p_eff, feat_mask=feat_mask, fill=fill,
        tr_blocks=tr_blocks, folds=folds, x_full_raw=x_full_raw, y_full=y_full,
        x_all_std=x_all_std, mu_rc=mu_rc, sd_rc=safe_sd_rc, corr=corr,
        ranks=ranks, pos_ranks=pos_ranks, neg_ranks=neg_ranks, abs_cons_ranks=abs_cons_ranks,
        anchor_ranks=anchor_ranks, ratio_partners=ratio_partners, mean_eff=mean_eff,
    )


def eval_sn_panel(prep, panel):
    """Evaluate a self-normalizing panel on inner LOCO folds using smooth cohort-balanced risk + FWC."""
    idx = np.asarray(panel, dtype=np.intp)
    folds = prep['folds']
    model = prep['model']
    m_folds = len(folds)
    k = len(idx)
    aucs = np.empty(m_folds, dtype=np.float64)
    losses = np.empty(m_folds, dtype=np.float64)

    if model == 'hinge_ridge':
        w_mat = np.empty((m_folds, k, 2), dtype=np.float64)
        for m, (tx, ty, val_subs) in enumerate(folds):
            x_sn = sn_norm_prelogged(tx[:, idx])
            mu = x_sn.mean(axis=0); sd = x_sn.std(axis=0)
            safe_sd = np.where(sd > 1e-12, sd, 1.0)
            w, b0 = fit_hinge_ridge_bal((x_sn - mu) / safe_sd, ty, lam=LAM_HINGE)
            w_mat[m, :, 0] = w[:k]; w_mat[m, :, 1] = w[k:]
            sub_a, sub_l = [], []
            for _, vx, vy in val_subs:
                vx_std = (sn_norm_prelogged(vx[:, idx]) - mu) / safe_sd
                sc = rowdot(V3.hinge_expand(vx_std), w) + b0
                sub_a.append(V3.auc_1d(sc, vy))
                p_pos = np.mean((np.clip(sc[vy > 0], -2.0, 2.0) - 1.0) ** 2)
                p_neg = np.mean((np.clip(sc[vy < 0], -2.0, 2.0) + 1.0) ** 2)
                sub_l.append(0.25 * (p_pos + p_neg))
            aucs[m] = float(np.mean(sub_a)); losses[m] = float(np.mean(sub_l))
        w_mean = w_mat.mean(axis=0)
        mean_norm = np.linalg.norm(w_mean, axis=1)
        se_jack = np.sqrt(((m_folds - 1.0) / m_folds) * np.sum((w_mat - w_mean[None, :, :]) ** 2, axis=(0, 2)))
        t_stat = mean_norm / (se_jack + 0.05)
        stab = t_stat / (1.0 + t_stat)
    else:
        w_mat = np.empty((m_folds, k), dtype=np.float64)
        for m, (tx, ty, val_subs) in enumerate(folds):
            x_sn = sn_norm_prelogged(tx[:, idx])
            mu = x_sn.mean(axis=0); sd = x_sn.std(axis=0)
            safe_sd = np.where(sd > 1e-12, sd, 1.0)
            w, b0 = fit_logreg_bal((x_sn - mu) / safe_sd, ty, lam=LAM_LOGREG, max_iter=8)
            w_mat[m] = w
            sub_a, sub_l = [], []
            for _, vx, vy in val_subs:
                vx_std = (sn_norm_prelogged(vx[:, idx]) - mu) / safe_sd
                eta = np.clip(rowdot(vx_std, w) + b0, -15.0, 15.0)
                sub_a.append(V3.auc_1d(eta, vy))
                pr = 1.0 / (1.0 + np.exp(-eta))
                l_pos = -np.mean(np.log(np.clip(pr[vy > 0], 1e-6, 1.0)))
                l_neg = -np.mean(np.log(np.clip(1.0 - pr[vy < 0], 1e-6, 1.0)))
                sub_l.append(0.5 * (l_pos + l_neg) / np.log(2.0))
            aucs[m] = float(np.mean(sub_a)); losses[m] = float(np.mean(sub_l))
        w_mean = w_mat.mean(axis=0)
        se_jack = np.sqrt(((m_folds - 1.0) / m_folds) * np.sum((w_mat - w_mean[None, :]) ** 2, axis=0))
        t_stat = np.abs(w_mean) / (se_jack + 0.05)
        stab = t_stat / (1.0 + t_stat)

    comb = 0.5 * losses + 0.5 * (1.0 - aucs)
    obj = np.array([float(comb.mean()), float(comb.max()), float(k)], dtype=np.float64)
    return obj, aucs, stab


def evaluate_sn_panel_outer(prep, outer_subs, panel):
    """Strictly self-normalizing outer test evaluation (ONLY k selected columns touched!)."""
    idx = np.asarray(panel, dtype=np.intp)
    mode, model = prep['mode'], prep['model']
    feat_mask, fill = prep['feat_mask'], prep['fill']
    x_sn = sn_norm_prelogged(prep['x_full_raw'][:, idx])
    mu = x_sn.mean(axis=0); sd = x_sn.std(axis=0)
    safe_sd = np.where(sd > 1e-12, sd, 1.0)
    x_std = (x_sn - mu) / safe_sd

    if model == 'hinge_ridge':
        w, b0 = fit_hinge_ridge_bal(x_std, prep['y_full'], lam=LAM_HINGE)
    else:
        w, b0 = fit_logreg_bal(x_std, prep['y_full'], lam=LAM_LOGREG, max_iter=12)

    fill_sub = None if fill is None else fill[idx]
    aucs, baccs, accs, subgroups = [], [], [], []
    for sn, xr, ty in outer_subs:
        raw_k = xr[:, feat_mask[idx]]
        xt = (sub_transform_raw(raw_k, mode, fill_sub) - mu) / safe_sd
        if model == 'hinge_ridge':
            sc = rowdot(V3.hinge_expand(xt), w) + b0
        else:
            sc = 1.0 / (1.0 + np.exp(-np.clip(rowdot(xt, w) + b0, -20.0, 20.0))) - 0.5
        aucs.append(V3.auc_1d(sc, ty))
        baccs.append(V3.bal_acc_1d(sc, ty, thresh=0.0))
        accs.append(float((np.where(sc >= 0.0, 1.0, -1.0) == ty).mean()))
        subgroups.append(dict(name=sn, score=sc.tolist(), y=ty.tolist()))

    return dict(
        auroc=float(np.mean(aucs)), bal_acc=float(np.mean(baccs)), acc=float(np.mean(accs)),
        k=int(len(idx)), panel=idx.tolist(), subgroups=subgroups,
    )


def evaluate_full_all_oracle(prep, outer_subs):
    """Unconstrained full-profile oracle (requires measuring ALL p_eff features at test time)."""
    mode, model = prep['mode'], prep['model']
    feat_mask, fill = prep['feat_mask'], prep['fill']
    mu, sd = prep['mu_rc'], prep['sd_rc']
    if model == 'hinge_ridge':
        w, b0 = fit_hinge_ridge_bal(prep['x_all_std'], prep['y_full'], lam=LAM_HINGE)
    else:
        w, b0 = fit_logreg_bal(prep['x_all_std'], prep['y_full'], lam=LAM_LOGREG, max_iter=12)

    aucs, baccs, accs, subgroups = [], [], [], []
    for sn, xr, ty in outer_subs:
        xm = xr[:, feat_mask]
        xt = (sub_transform_raw(xm, mode, fill) - mu) / sd
        if model == 'hinge_ridge':
            sc = rowdot(V3.hinge_expand(xt), w) + b0
        else:
            sc = 1.0 / (1.0 + np.exp(-np.clip(rowdot(xt, w) + b0, -20.0, 20.0))) - 0.5
        aucs.append(V3.auc_1d(sc, ty))
        baccs.append(V3.bal_acc_1d(sc, ty, thresh=0.0))
        accs.append(float((np.where(sc >= 0.0, 1.0, -1.0) == ty).mean()))
        subgroups.append(dict(name=sn, score=sc.tolist(), y=ty.tolist()))
    return dict(
        auroc=float(np.mean(aucs)), bal_acc=float(np.mean(baccs)), acc=float(np.mean(accs)),
        k=int(prep['p_eff']), panel=list(range(prep['p_eff'])), subgroups=subgroups,
    )


def select_knee_v4(archive, use_fwc=True):
    arr = np.array(archive.objs, dtype=np.float64)
    lo = arr.min(axis=0); hi = arr.max(axis=0)
    span = np.where((hi - lo) > 1e-6, hi - lo, 1.0)
    norm = (arr - lo) / span
    dist = norm[:, 0] ** 2 + norm[:, 1] ** 2 + K_PEN * (norm[:, 2] ** 2)
    if use_fwc and len(arr) >= 3:
        ks = arr[:, 2]; ms = np.array(archive.mean_stabs, dtype=np.float64)
        if np.std(ks) > 1e-6:
            slope = np.cov(ks, ms, ddof=0)[0, 1] / np.var(ks)
            resid = ms - (ms.mean() + slope * (ks - ks.mean()))
        else:
            resid = ms - ms.mean()
        r_lo, r_hi = float(resid.min()), float(resid.max())
        r_norm = (resid - r_lo) / ((r_hi - r_lo) if (r_hi - r_lo) > 1e-6 else 1.0)
        dist = dist + 0.05 * ((1.0 - r_norm) ** 2)
    order = np.lexsort((arr[:, 2], arr[:, 0], arr[:, 1], dist))
    i = int(order[0])
    return archive.panels[i].copy(), archive.objs[i].copy()


class SNTracker:
    def __init__(self, prep, budget=BUDGET):
        self.prep = prep; self.budget = budget
        self.cache = {}; self.archive = V3.Archive(cap=72); self.evals = 0

    def evaluate(self, panel):
        p = np.sort(np.unique(np.asarray(panel, dtype=np.int32)))
        key = p.tobytes()
        if key in self.cache:
            return self.cache[key], False
        obj, aucs, stab = eval_sn_panel(self.prep, p)
        self.cache[key] = (obj, aucs, stab)
        self.evals += 1
        self.archive.add(p, obj, stab)
        return (obj, aucs, stab), True

    @property
    def done(self):
        return self.evals >= self.budget


def balanced_signed_panel(prep, k=16):
    corr = prep['corr']
    half = k // 2
    kept = []
    for ranks in (prep['pos_ranks'], prep['neg_ranks']):
        added = 0
        for j in ranks:
            j = int(j)
            if j in kept: continue
            if len(kept) == 0 or (corr[j, kept] < 0.80).all():
                kept.append(j); added += 1
            if added == half: break
    for j in prep['abs_cons_ranks']:
        if len(kept) == k: break
        if int(j) not in kept: kept.append(int(j))
    return np.sort(np.array(kept[:k], dtype=np.int32))


def build_sn_init(prep, rng):
    panels, seen = [], set()
    def add(p):
        p = np.sort(np.unique(np.asarray(p, dtype=np.int32)))
        if len(p) < K_MIN or len(p) > K_MAX: return
        k = p.tobytes()
        if k not in seen: seen.add(k); panels.append(p)
    for k in (6, 10, 14, 16):
        add(balanced_signed_panel(prep, k))
        add(V3.static_prune(prep['ranks'], prep['corr'], k))
    for k in (8, 12, 16):
        b = balanced_signed_panel(prep, k - 2)
        anc = [int(a) for a in prep['anchor_ranks'] if a not in b][:2]
        add(np.concatenate([b, anc]))
    base = balanced_signed_panel(prep, 16)
    pool = np.unique(np.concatenate([prep['pos_ranks'][:45], prep['neg_ranks'][:45], prep['anchor_ranks'][:30]]))
    while len(panels) < N_POP:
        k = int(rng.integers(K_MIN, K_MAX + 1))
        keep_n = min(len(base), max(3, k - 3))
        chosen = list(rng.choice(base, size=keep_n, replace=False))
        while len(chosen) < k:
            f = int(rng.choice(pool))
            if f not in chosen: chosen.append(f)
        add(chosen)
    return panels[:N_POP]


def run_sn_lasso(prep):
    x = prep['x_all_std']
    y = prep['y_full'] - float(prep['y_full'].mean())
    n = len(y)
    a_max = float(np.max(np.abs((x.T @ y) / n)))
    alphas = np.geomspace(max(a_max * 0.90, 1e-3), max(a_max * 0.05, 1e-4), 22)
    tracker = SNTracker(prep, budget=100)
    for w in solve_lasso_converged(x, y, alphas):
        nz = np.flatnonzero(np.abs(w) > 1e-6)
        if len(nz) >= K_MIN:
            if len(nz) > K_MAX:
                nz = nz[np.argsort(-np.abs(w[nz]), kind='stable')[:K_MAX]]
            tracker.evaluate(nz)
    if tracker.evals == 0:
        tracker.evaluate(V3.static_prune(prep['ranks'], prep['corr'], 16))
    p, _ = select_knee_v4(tracker.archive, use_fwc=False)
    return p


def run_sn_stab_sel(prep, rng, n_sub=30):
    x_full = prep['x_all_std']
    y_full = prep['y_full'] - float(prep['y_full'].mean())
    n, p_eff = x_full.shape
    xy_full = np.abs((x_full.T @ y_full) / n)
    m_screen = min(p_eff, 256)
    screen_idx = np.sort(np.argpartition(xy_full, -m_screen)[-m_screen:])
    xs_all = x_full[:, screen_idx]

    sel_counts = np.zeros((10, m_screen), dtype=np.float64)
    half_n = n // 2
    for _ in range(n_sub):
        sub_rows = rng.choice(n, size=half_n, replace=False)
        rw = rng.uniform(0.5, 1.0, size=m_screen)
        xs = xs_all[sub_rows] * rw[None, :]
        xs -= xs.mean(axis=0)
        ys = y_full[sub_rows]
        ys = ys - float(ys.mean())
        a_max = float(np.max(np.abs((xs.T @ ys) / half_n)))
        alphas = np.geomspace(max(a_max * 0.85, 1e-3), max(a_max * 0.12, 1e-4), 10)
        for ai, w in enumerate(solve_lasso_converged(xs, ys, alphas)):
            sel_counts[ai] += (np.abs(w) > 1e-5)

    max_prob = (sel_counts / float(n_sub)).max(axis=0)
    ranked = screen_idx[np.argsort(-max_prob, kind='stable')]
    tracker = SNTracker(prep, budget=100)
    for k in range(K_MIN, min(K_MAX, len(ranked)) + 1, 2):
        tracker.evaluate(ranked[:k])
    p, _ = select_knee_v4(tracker.archive, use_fwc=False)
    return p


def run_sn_greedy(prep):
    """Selbal-style forward greedy self-normalizing builder (k <= 16)."""
    pool = np.unique(np.concatenate([prep['pos_ranks'][:45], prep['neg_ranks'][:45], prep['anchor_ranks'][:30]]))
    cur = list(np.unique(np.concatenate([prep['pos_ranks'][:2], prep['neg_ranks'][:2]])).astype(np.int32))
    o0, _, _ = eval_sn_panel(prep, cur)
    best_p = np.sort(np.array(cur, dtype=np.int32))
    best_sc = 0.6 * o0[0] + 0.4 * o0[1]
    while len(cur) < K_MAX:
        cf, cs = None, 1e9
        for f in pool:
            fi = int(f)
            if fi in cur: continue
            o, _, _ = eval_sn_panel(prep, cur + [fi])
            sc = 0.6 * o[0] + 0.4 * o[1]
            if sc < cs: cs, cf = sc, fi
        if cf is None: break
        cur.append(cf)
        if cs < best_sc - 1e-4:
            best_sc = cs; best_p = np.sort(np.array(cur, dtype=np.int32))
        else: break
    return best_p


def _mutate_sn(panel, rng, prep, balance_aware=True, archive_feats=None, stab=None):
    p = list(panel)
    eff = prep['mean_eff']
    pool = np.unique(np.concatenate([prep['pos_ranks'][:45], prep['neg_ranks'][:45], prep['anchor_ranks'][:20]]))
    partners = prep['ratio_partners']

    def drop_idx(excl=None):
        cands = [i for i, f in enumerate(p) if f != excl]
        if stab is not None and len(stab) == len(p) and rng.random() < 0.70:
            order = np.argsort([stab[i] for i in cands], kind='stable')
            return int(cands[order[0 if (len(order) == 1 or rng.random() < 0.75) else 1]])
        return int(rng.choice(cands))

    if balance_aware:
        sgn_mean = float(np.mean(np.sign(eff[p])))
        if abs(sgn_mean) > 0.50 and rng.random() < 0.45:
            opp_pool = prep['neg_ranks'][:40] if sgn_mean > 0 else prep['pos_ranks'][:40]
            cands = [int(c) for c in opp_pool if c not in p]
            if cands:
                b = int(rng.choice(cands[:20]))
                if len(p) < K_MAX and rng.random() < 0.55: p.append(b)
                else: p[drop_idx()] = b
                return np.sort(np.array(p, dtype=np.int32))
        elif rng.random() < 0.25:
            a = int(rng.choice(p))
            cands = [int(c) for c in partners[a] if c not in p]
            if cands:
                b = int(rng.choice(cands))
                if len(p) < K_MAX and rng.random() < 0.55: p.append(b)
                else: p[drop_idx(excl=a)] = b
                return np.sort(np.array(p, dtype=np.int32))

    act = rng.random()
    if act < 0.25 and len(p) < K_MAX:
        src = archive_feats if (archive_feats is not None and len(archive_feats) > 0 and rng.random() < 0.45) else pool
        for _ in range(10):
            f = int(rng.choice(src))
            if f not in p: p.append(f); break
    elif act < 0.40 and len(p) > K_MIN:
        p.pop(drop_idx())
    else:
        di = drop_idx()
        src = archive_feats if (archive_feats is not None and len(archive_feats) > 0 and rng.random() < 0.45) else pool
        for _ in range(10):
            f = int(rng.choice(src))
            if f not in p: p[di] = f; break
    return np.sort(np.unique(np.array(p, dtype=np.int32)))


def run_sn_vlpso(prep, init_panels, rng, budget=BUDGET):
    """Variable-Length PSO (Tran et al., IEEE TEVC 2019) adapted identically to self-normalizing k <= 16."""
    tracker = SNTracker(prep, budget=budget)
    p_eff = prep['p_eff']
    pool = np.unique(np.concatenate([prep['pos_ranks'][:45], prep['neg_ranks'][:45], prep['anchor_ranks'][:20]]))
    div_caps = [min(p_eff, max(32, int(round(p_eff * f)))) for f in (0.15, 0.35, 0.65, 1.0)]
    order_rank = prep['abs_cons_ranks']

    pos = np.zeros((N_POP, p_eff), dtype=np.float64)
    vel = np.zeros((N_POP, p_eff), dtype=np.float64)
    div_id = np.array([i % len(div_caps) for i in range(N_POP)], dtype=np.int32)
    pbest_pos = np.zeros((N_POP, p_eff), dtype=np.float64)
    pbest_sc = np.full(N_POP, np.inf)
    pbest_p = [None] * N_POP
    gbest_sc = np.inf; gbest_p = None; gbest_pos = None

    def sc_fn(o): return 0.6 * float(o[0]) + 0.4 * float(o[1]) + 0.002 * float(o[2])

    for i, p in enumerate(init_panels):
        (obj, _, _), _ = tracker.evaluate(p)
        pos[i, p] = 0.70 + rng.uniform(-0.10, 0.10, size=len(p))
        sc = sc_fn(obj)
        pbest_pos[i] = pos[i].copy(); pbest_sc[i] = sc; pbest_p[i] = p.copy()
        if sc < gbest_sc:
            gbest_sc = sc; gbest_p = p.copy(); gbest_pos = pos[i].copy()

    while not tracker.done:
        w_in = 0.70 - 0.35 * (tracker.evals / float(budget))
        for i in range(N_POP):
            if tracker.done: break
            cap = div_caps[div_id[i]]
            allowed = order_rank[:cap]
            # Exemplar tournament among particles with at least same division
            a_i, b_i = int(rng.integers(0, N_POP)), int(rng.integers(0, N_POP))
            ex_i = a_i if pbest_sc[a_i] <= pbest_sc[b_i] else b_i
            ex_pos = pbest_pos[ex_i]
            vel[i, allowed] = np.clip(w_in * vel[i, allowed] + 1.494 * rng.random(len(allowed)) * (ex_pos[allowed] - pos[i, allowed]) + 1.494 * rng.random(len(allowed)) * (gbest_pos[allowed] - pos[i, allowed]), -0.8, 0.8)
            pos[i] *= 0.90
            pos[i, allowed] = np.clip(pos[i, allowed] + vel[i, allowed], -0.5, 2.0)
            kt = int(np.clip(len(gbest_p) + int(rng.integers(-2, 3)), K_MIN, K_MAX))
            cand = np.sort(allowed[np.argpartition(pos[i, allowed], -kt)[-kt:]].astype(np.int32))
            if cand.tobytes() in tracker.cache:
                for _ in range(6):
                    cand = _mutate_sn(cand, rng, prep, balance_aware=False)
                    if cand.tobytes() not in tracker.cache: break
            (obj, _, _), _ = tracker.evaluate(cand)
            sc = sc_fn(obj)
            if sc < pbest_sc[i]:
                pbest_sc[i] = sc; pbest_p[i] = cand.copy(); pbest_pos[i] = pos[i].copy()
                if sc < gbest_sc:
                    gbest_sc = sc; gbest_p = cand.copy(); gbest_pos = pos[i].copy()
    return tracker, gbest_p


def run_sn_nsga2(prep, init_panels, rng, budget=BUDGET):
    tracker = SNTracker(prep, budget=budget)
    pop_p, pop_o = [], []
    for p in init_panels:
        (obj, _, _), _ = tracker.evaluate(p)
        pop_p.append(p.copy()); pop_o.append(obj.copy())

    def nds(objs):
        n = len(objs)
        S = [[] for _ in range(n)]; nd = np.zeros(n, dtype=np.int32); rk = np.zeros(n, dtype=np.int32); frs = [[]]
        for i in range(n):
            for j in range(n):
                if i == j: continue
                if V3.dominates(objs[i], objs[j]): S[i].append(j)
                elif V3.dominates(objs[j], objs[i]): nd[i] += 1
            if nd[i] == 0: frs[0].append(i)
        idx = 0
        while frs[idx]:
            nxt = []
            for i in frs[idx]:
                for j in S[i]:
                    nd[j] -= 1
                    if nd[j] == 0: rk[j] = idx + 1; nxt.append(j)
            idx += 1; frs.append(nxt)
        return frs[:-1], rk

    while not tracker.done:
        arr_o = np.array(pop_o)
        frs, rks = nds(arr_o)
        cd = np.zeros(len(pop_p), dtype=np.float64)
        for fr in frs:
            if fr: cd[fr] = V3.crowding_distance(arr_o[fr])
        def tourn():
            a, b = int(rng.integers(0, len(pop_p))), int(rng.integers(0, len(pop_p)))
            return (a if rks[a] < rks[b] else b) if rks[a] != rks[b] else (a if cd[a] >= cd[b] else b)
        off_p, off_o = [], []
        for _ in range(N_POP):
            if tracker.done: break
            pa, pb = pop_p[tourn()], pop_p[tourn()]
            union = np.union1d(pa, pb)
            kt = int(np.clip(round(0.5 * (len(pa) + len(pb))) + int(rng.integers(-2, 3)), K_MIN, K_MAX))
            child = np.sort(rng.choice(union, size=kt, replace=False)) if len(union) >= kt else union.copy()
            child = _mutate_sn(child, rng, prep, balance_aware=False)
            for _ in range(6):
                if child.tobytes() not in tracker.cache: break
                child = _mutate_sn(child, rng, prep, balance_aware=False)
            (obj, _, _), _ = tracker.evaluate(child)
            off_p.append(child); off_o.append(obj)
        comb_p, comb_o = pop_p + off_p, np.array(pop_o + off_o)
        frs, _ = nds(comb_o)
        new_p, new_o = [], []
        for fr in frs:
            if len(new_p) + len(fr) <= N_POP:
                for i in fr: new_p.append(comb_p[i]); new_o.append(comb_o[i])
            else:
                rem = N_POP - len(new_p); fcd = V3.crowding_distance(comb_o[fr])
                for i in np.argsort(-fcd, kind='stable')[:rem]:
                    new_p.append(comb_p[fr[i]]); new_o.append(comb_o[fr[i]])
                break
        pop_p, pop_o = new_p, new_o
    return tracker


def run_sn_inv_mopso_v4(prep, init_panels, rng, budget=BUDGET):
    """Frozen Balance-Adaptive Self-Normalizing Inv-MOPSO v4."""
    tracker = SNTracker(prep, budget=budget)
    p_eff = prep['p_eff']
    eff = prep['mean_eff']
    pool = np.unique(np.concatenate([prep['pos_ranks'][:45], prep['neg_ranks'][:45], prep['anchor_ranks'][:20]]))
    partners = prep['ratio_partners']

    pos = np.zeros((N_POP, p_eff), dtype=np.float64)
    vel = np.zeros((N_POP, p_eff), dtype=np.float64)
    cur_p, cur_stab = [], []
    pbest_pos = np.zeros((N_POP, p_eff), dtype=np.float64)
    pbest_p, pbest_stab = [], []
    pbest_o = np.zeros((N_POP, 3), dtype=np.float64)

    for i, p in enumerate(init_panels):
        (obj, _, stab), _ = tracker.evaluate(p)
        pos[i, p] = 0.40 + 0.60 * stab + rng.uniform(-0.12, 0.12, size=len(p))
        cur_p.append(p.copy()); cur_stab.append(stab.copy())
        pbest_pos[i] = pos[i].copy(); pbest_p.append(p.copy())
        pbest_o[i] = obj; pbest_stab.append(stab.copy())

    while not tracker.done:
        frac = min(1.0, tracker.evals / float(budget))
        w_in = 0.70 - 0.35 * frac
        arch = tracker.archive
        arch_panels = list(arch.panels)
        arch_objs = np.array(arch.objs)
        arch_stabs = list(arch.stabs)
        arch_cd = V3.crowding_distance(arch_objs)
        # Knee-score tournament (gentle K_PEN)
        lo = arch_objs.min(axis=0); hi = arch_objs.max(axis=0)
        span = np.where((hi - lo) > 1e-6, hi - lo, 1.0)
        norm = (arch_objs - lo) / span
        dist_k = norm[:, 0] ** 2 + norm[:, 1] ** 2 + K_PEN * (norm[:, 2] ** 2)
        if len(arch_objs) >= 3:
            ks = arch_objs[:, 2]; ms = np.array(arch.mean_stabs, dtype=np.float64)
            slope = np.cov(ks, ms, ddof=0)[0, 1] / np.var(ks) if np.std(ks) > 1e-6 else 0.0
            resid = ms - (ms.mean() + slope * (ks - ks.mean()))
            r_lo, r_hi = float(resid.min()), float(resid.max())
            r_norm = (resid - r_lo) / ((r_hi - r_lo) if (r_hi - r_lo) > 1e-6 else 1.0)
            dist_k = dist_k + 0.05 * ((1.0 - r_norm) ** 2)
        arch_feats = np.unique(np.concatenate(arch_panels)) if arch_panels else pool

        for i in range(N_POP):
            if tracker.done: break
            na = len(arch_panels)
            if na == 1:
                g_idx = 0
            elif rng.random() < 0.70:
                a_i, b_i = int(rng.integers(0, na)), int(rng.integers(0, na))
                g_idx = a_i if dist_k[a_i] <= dist_k[b_i] else b_i
            else:
                a_i, b_i = int(rng.integers(0, na)), int(rng.integers(0, na))
                g_idx = a_i if arch_cd[a_i] >= arch_cd[b_i] else b_i

            g_panel, g_stab = arch_panels[g_idx], arch_stabs[g_idx]
            active = np.union1d(np.union1d(cur_p[i], pbest_p[i]), g_panel)
            g_vec = np.zeros(len(active), dtype=np.float64)
            g_vec[np.searchsorted(active, g_panel)] = 0.40 + 0.60 * g_stab

            vel[i] *= 0.50
            r1, r2 = rng.random(len(active)), rng.random(len(active))
            v_act = np.clip(w_in * (vel[i, active] * 2.0) + 1.4 * r1 * (pbest_pos[i, active] - pos[i, active]) + 1.4 * r2 * (g_vec - pos[i, active]), -0.80, 0.80)
            vel[i, active] = v_act
            pos[i] *= 0.92
            pos[i, active] = np.clip(pos[i, active] + v_act, -0.50, 2.0)

            if len(cur_p[i]) > K_MIN and rng.random() < 0.30:
                wi = int(np.argmin(cur_stab[i]))
                if cur_stab[i][wi] < 0.40:
                    pos[i, cur_p[i][wi]] *= 0.50

            sgn_mean = float(np.mean(np.sign(eff[cur_p[i]])))
            if abs(sgn_mean) > 0.50 and rng.random() < 0.40:
                opp = prep['neg_ranks'][:25] if sgn_mean > 0 else prep['pos_ranks'][:25]
                fn = int(rng.choice(opp))
                pos[i, fn] = max(pos[i, fn], 0.85 + rng.uniform(0.0, 0.15))
            elif rng.random() < 0.25:
                af = int(rng.choice(cur_p[i]))
                cands = [int(c) for c in partners[af] if c not in cur_p[i]]
                if cands:
                    bf = int(rng.choice(cands))
                    pos[i, af] = max(pos[i, af], 0.80)
                    pos[i, bf] = max(pos[i, bf], 0.85 + rng.uniform(0.0, 0.15))
            elif rng.random() < 0.20:
                src = arch_feats if rng.random() < 0.50 else pool
                fn = int(rng.choice(src))
                pos[i, fn] = max(pos[i, fn], 0.75 + rng.uniform(0.0, 0.25))

            kt = int(np.clip(len(g_panel) + int(rng.integers(-1, 3)), K_MIN, K_MAX))
            cand = np.sort(np.argpartition(pos[i], -kt)[-kt:].astype(np.int32))
            if cand.tobytes() in tracker.cache:
                if na >= 2 and rng.random() < 0.50:
                    other = arch_panels[int(rng.integers(0, na))]
                    u = np.union1d(cand, other)
                    cand = np.sort(rng.choice(u, size=min(kt, len(u)), replace=False).astype(np.int32))
                cs = cur_stab[i] if np.array_equal(cand, cur_p[i]) else None
                for _ in range(8):
                    if cand.tobytes() not in tracker.cache: break
                    cand = _mutate_sn(cand, rng, prep, balance_aware=True, archive_feats=arch_feats, stab=cs)
                if cand.tobytes() not in tracker.cache:
                    pos[i, cand] = np.maximum(pos[i, cand], 0.65)

            (obj, _, stab), _ = tracker.evaluate(cand)
            cur_p[i], cur_stab[i] = cand, stab
            if V3.dominates(obj, pbest_o[i]) or (not V3.dominates(pbest_o[i], obj) and rng.random() < 0.50):
                pbest_o[i], pbest_p[i], pbest_stab[i], pbest_pos[i] = obj, cand.copy(), stab.copy(), pos[i].copy()
                pbest_pos[i, cand] = np.maximum(0.40 + 0.60 * stab, 0.20)
    return tracker
