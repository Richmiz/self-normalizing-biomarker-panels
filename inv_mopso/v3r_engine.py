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


def dominates(a, b):
    return bool(np.all(a <= b) and np.any(a < b))


def crowding_distance(objs):
    m = len(objs)
    if m <= 2:
        return np.full(m, np.inf)
    dist = np.zeros(m, dtype=np.float64)
    for d in range(objs.shape[1]):
        order = np.argsort(objs[:, d], kind='stable')
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = objs[order[-1], d] - objs[order[0], d]
        if span > 1e-12:
            dist[order[1:-1]] += (objs[order[2:], d] - objs[order[:-2], d]) / span
    return dist


def hypervolume_3d(objs, ref=(0.60, 0.60, 33.0)):
    if len(objs) == 0:
        return 0.0
    valid = objs[(objs[:, 0] < ref[0]) & (objs[:, 1] < ref[1]) & (objs[:, 2] < ref[2])]
    if len(valid) == 0:
        return 0.0
    total = 0.0
    for k in range(K_MIN, K_MAX + 1):
        sub = valid[valid[:, 2] <= k + 1e-9]
        if len(sub) == 0:
            continue
        order = np.argsort(sub[:, 0], kind='stable')
        pts = sub[order]
        area = 0.0
        cur_y = ref[1]
        for x_val, y_val, _ in pts:
            if y_val < cur_y:
                area += (ref[0] - x_val) * (cur_y - y_val)
                cur_y = y_val
        total += area
    max_vol = ref[0] * ref[1] * (K_MAX - K_MIN + 1)
    return float(total / max_vol)


def jaccard_arr(a, b):
    sa, sb = set(a.tolist()), set(b.tolist())
    u = len(sa | sb)
    return len(sa & sb) / u if u > 0 else 1.0


class Archive:
    def __init__(self, cap=72):
        self.cap = cap
        self.panels = []
        self.objs = []
        self.stabs = []
        self.mean_stabs = []
        self.keys = set()

    def add(self, panel, obj, stab):
        key = panel.tobytes()
        if key in self.keys:
            return False
        for ex in self.objs:
            if dominates(ex, obj):
                return False
        keep = [i for i, ex in enumerate(self.objs) if not dominates(obj, ex)]
        self.panels = [self.panels[i] for i in keep] + [panel.copy()]
        self.objs = [self.objs[i] for i in keep] + [obj.copy()]
        self.stabs = [self.stabs[i] for i in keep] + [stab.copy()]
        self.mean_stabs = [self.mean_stabs[i] for i in keep] + [float(stab.mean())]
        self.keys = {p.tobytes() for p in self.panels}
        if len(self.panels) > self.cap:
            cd = crowding_distance(np.array(self.objs))
            ki = np.argsort(-cd, kind='stable')[:self.cap]
            self.panels = [self.panels[i] for i in ki]
            self.objs = [self.objs[i] for i in ki]
            self.stabs = [self.stabs[i] for i in ki]
            self.mean_stabs = [self.mean_stabs[i] for i in ki]
            self.keys = {p.tobytes() for p in self.panels}
        return True

    def _knee_scores(self, use_fwc=False):
        arr = np.array(self.objs, dtype=np.float64)
        lo = arr.min(axis=0)
        hi = arr.max(axis=0)
        span = np.where((hi - lo) > 1e-6, hi - lo, 1.0)
        norm = (arr - lo) / span
        # Gentle size regularizer (0.02) so dense diseases don't over-shrink
        dist = norm[:, 0] ** 2 + norm[:, 1] ** 2 + 0.02 * (norm[:, 2] ** 2)
        if use_fwc and len(arr) >= 3:
            # Within-size residualized stability: compare stability against linear trend with k
            ks = arr[:, 2]
            ms = np.array(self.mean_stabs, dtype=np.float64)
            if np.std(ks) > 1e-6:
                slope = np.cov(ks, ms, ddof=0)[0, 1] / np.var(ks)
                resid = ms - (ms.mean() + slope * (ks - ks.mean()))
            else:
                resid = ms - ms.mean()
            r_lo, r_hi = float(resid.min()), float(resid.max())
            r_norm = (resid - r_lo) / ((r_hi - r_lo) if (r_hi - r_lo) > 1e-6 else 1.0)
            dist = dist + 0.08 * ((1.0 - r_norm) ** 2)
        return dist, arr

    def select_knee(self, use_fwc=False):
        dist, arr = self._knee_scores(use_fwc=use_fwc)
        order = np.lexsort((arr[:, 2], arr[:, 0], arr[:, 1], dist))
        i = int(order[0])
        return self.panels[i].copy(), self.objs[i].copy()

    def select_diverse_ensemble(self, e_size=E_ENS, use_fwc=False):
        """Select up to e_size diverse non-dominated panels around the training-only Pareto knee."""
        dist, arr = self._knee_scores(use_fwc=use_fwc)
        n = len(self.panels)
        if n <= 1:
            return [self.panels[0].copy()]
        # Restrict candidate pool to reasonable generalization region (within top 75% of 2D dist)
        order0 = np.lexsort((arr[:, 2], arr[:, 0], arr[:, 1], dist))
        chosen = [int(order0[0])]
        # Normalize dist for combining with Jaccard diversity penalty
        d_min, d_max = float(dist.min()), float(dist.max())
        d_norm = (dist - d_min) / ((d_max - d_min) if (d_max - d_min) > 1e-6 else 1.0)

        target_e = min(e_size, n)
        while len(chosen) < target_e:
            best_c = None
            best_sc = np.inf
            for i in range(n):
                if i in chosen:
                    continue
                max_j = max(jaccard_arr(self.panels[i], self.panels[c]) for c in chosen)
                sc = float(d_norm[i]) + 0.20 * max_j
                if sc < best_sc:
                    best_sc = sc
                    best_c = i
            if best_c is None:
                break
            chosen.append(best_c)
        return [self.panels[i].copy() for i in chosen]

    def hv(self):
        return hypervolume_3d(np.array(self.objs, dtype=np.float64))


class EvalTracker:
    def __init__(self, prep, budget=BUDGET, start_time=None):
        self.prep = prep
        self.budget = budget
        self.cache = {}
        self.archive = Archive(cap=72)
        self.start = clock() if start_time is None else start_time
        self.evals = 0
        self.requests = 0
        self.best_worst = ((np.inf, np.inf), None)

    def evaluate(self, panel):
        p = np.sort(np.unique(np.asarray(panel, dtype=np.int32)))
        key = p.tobytes()
        self.requests += 1
        if key in self.cache:
            return self.cache[key], False
        obj, aucs, stab = eval_panel(self.prep, p)
        self.cache[key] = (obj, aucs, stab)
        self.evals += 1
        self.archive.add(p, obj, stab)
        wk = (float(obj[1]), float(obj[0]))
        if wk < self.best_worst[0]:
            self.best_worst = (wk, p.copy())
        return (obj, aucs, stab), True

    @property
    def done(self):
        return self.evals >= self.budget


def static_prune(ranks, corr, k=16):
    kept = []
    for j in ranks:
        if len(kept) == 0 or (corr[j, kept] < 0.80).all():
            kept.append(int(j))
        if len(kept) == k:
            break
    for j in ranks:
        if len(kept) == k:
            break
        if int(j) not in kept:
            kept.append(int(j))
    return np.sort(np.array(kept, dtype=np.int32))


def build_initial_panels(prep, rng):
    p_eff = prep['p_eff']
    ranks = prep['ranks']
    corr = prep['corr']
    per_block_top = prep['per_block_top']
    panels = []
    seen = set()

    def add_unique(p):
        p = np.sort(np.unique(np.asarray(p, dtype=np.int32)))
        if len(p) < K_MIN or len(p) > K_MAX:
            return
        k = p.tobytes()
        if k not in seen:
            seen.add(k)
            panels.append(p)

    # Span sparse to dense panel sizes across [6, 12, 20, 28]
    for k in (6, 12, 20, 28):
        if k <= p_eff:
            add_unique(ranks[:k])
            add_unique(static_prune(ranks, corr, k))
    for c_ranks in per_block_top:
        add_unique(c_ranks[:min(12, p_eff)])
    base16 = static_prune(ranks, corr, min(16, p_eff))
    top_pool = ranks[:min(120, p_eff)]
    while len(panels) < 19:
        k = int(rng.integers(K_MIN, min(K_MAX, p_eff) + 1))
        keep_n = min(len(base16), max(2, k - 3))
        chosen = list(rng.choice(base16, size=keep_n, replace=False))
        while len(chosen) < k:
            f = int(rng.choice(top_pool))
            if f not in chosen:
                chosen.append(f)
        add_unique(chosen)
    while len(panels) < N_POP:
        k = int(rng.integers(K_MIN, min(K_MAX, p_eff) + 1))
        add_unique(rng.choice(p_eff, size=k, replace=False))
    return panels[:N_POP]


def mutate_panel(panel, rng, p_eff, pool, partners=None, use_corr=False, archive_feats=None, stab=None):
    p = list(panel)
    k_lim = min(K_MAX, p_eff)
    move = rng.random()

    def choose_drop_idx(exclude_feat=None):
        cands = [idx for idx, f in enumerate(p) if f != exclude_feat]
        if stab is not None and len(stab) == len(p) and rng.random() < 0.70:
            sub_s = np.array([stab[idx] for idx in cands])
            order = np.argsort(sub_s, kind='stable')
            pick = order[0] if (len(order) == 1 or rng.random() < 0.75) else order[1]
            return int(cands[pick])
        return int(rng.choice(cands))

    if use_corr and partners is not None and move < 0.35:
        a = int(rng.choice(p))
        cands = [int(c) for c in partners[a] if c not in p]
        if len(cands) > 0:
            b = int(rng.choice(cands))
            if len(p) < k_lim and rng.random() < 0.55:
                p.append(b)
            else:
                p[choose_drop_idx(exclude_feat=a)] = b
            return np.sort(np.array(p, dtype=np.int32))

    action = rng.random()
    if action < 0.25 and len(p) < k_lim:
        src_pool = archive_feats if (archive_feats is not None and len(archive_feats) > 0 and rng.random() < 0.35) else (pool if rng.random() < 0.55 else None)
        for _ in range(10):
            f = int(rng.choice(src_pool)) if src_pool is not None else int(rng.integers(0, p_eff))
            if f not in p:
                p.append(f)
                break
    elif action < 0.45 and len(p) > K_MIN:
        p.pop(choose_drop_idx())
    else:
        n_swaps = 1 if rng.random() < 0.70 else 2
        for _ in range(min(n_swaps, len(p))):
            drop_i = choose_drop_idx()
            src_pool = archive_feats if (archive_feats is not None and len(archive_feats) > 0 and rng.random() < 0.35) else (pool if rng.random() < 0.55 else None)
            for _ in range(10):
                f = int(rng.choice(src_pool)) if src_pool is not None else int(rng.integers(0, p_eff))
                if f not in p:
                    p[drop_i] = f
                    break
    return np.sort(np.unique(np.array(p, dtype=np.int32)))


def run_mopso_v3(prep, init_panels, rng, use_fwc=True, use_corr=True, start_time=None):
    tracker = EvalTracker(prep, budget=BUDGET, start_time=start_time)
    p_eff = prep['p_eff']
    k_lim = min(K_MAX, p_eff)
    pool = prep['ranks'][:min(160, p_eff)]
    partners = prep['partners']

    pos = np.zeros((N_POP, p_eff), dtype=np.float64)
    vel = np.zeros((N_POP, p_eff), dtype=np.float64)
    cur_p, cur_stab = [], []
    pbest_pos = np.zeros((N_POP, p_eff), dtype=np.float64)
    pbest_p, pbest_stab = [], []
    pbest_o = np.zeros((N_POP, 3), dtype=np.float64)

    for i, p in enumerate(init_panels):
        (obj, _, stab), _ = tracker.evaluate(p)
        init_h = (0.40 + 0.60 * stab) if use_fwc else 0.70
        pos[i, p] = init_h + rng.uniform(-0.12, 0.12, size=len(p))
        cur_p.append(p.copy())
        cur_stab.append(stab.copy())
        pbest_pos[i] = pos[i].copy()
        pbest_p.append(p.copy())
        pbest_o[i] = obj
        pbest_stab.append(stab.copy())

    while not tracker.done:
        frac = min(1.0, tracker.evals / float(BUDGET))
        w_in = 0.70 - 0.35 * frac
        c1, c2 = 1.4, 1.4

        arch = tracker.archive
        arch_panels = list(arch.panels)
        arch_objs = np.array(arch.objs)
        arch_stabs = list(arch.stabs)
        arch_cd = crowding_distance(arch_objs)
        # Residualized stability for size-neutral leader tournament
        ks = arch_objs[:, 2]
        ms = np.array(arch.mean_stabs, dtype=np.float64)
        if len(ms) >= 3 and np.std(ks) > 1e-6:
            slope = np.cov(ks, ms, ddof=0)[0, 1] / np.var(ks)
            arch_res_stab = ms - (ms.mean() + slope * (ks - ks.mean()))
        else:
            arch_res_stab = ms
        arch_feats = np.unique(np.concatenate(arch_panels)) if len(arch_panels) > 0 else pool

        for i in range(N_POP):
            if tracker.done:
                break
            n_arch = len(arch_panels)
            if n_arch == 1:
                g_idx = 0
            elif use_fwc and rng.random() < 0.65:
                a_i, b_i = int(rng.integers(0, n_arch)), int(rng.integers(0, n_arch))
                if arch_res_stab[a_i] != arch_res_stab[b_i]:
                    g_idx = a_i if arch_res_stab[a_i] > arch_res_stab[b_i] else b_i
                else:
                    g_idx = a_i if arch_cd[a_i] >= arch_cd[b_i] else b_i
            else:
                a_i, b_i = int(rng.integers(0, n_arch)), int(rng.integers(0, n_arch))
                g_idx = a_i if arch_cd[a_i] >= arch_cd[b_i] else b_i

            g_panel = arch_panels[g_idx]
            g_stab = arch_stabs[g_idx]
            active = np.union1d(np.union1d(cur_p[i], pbest_p[i]), g_panel)

            g_vec = np.zeros(len(active), dtype=np.float64)
            if use_fwc:
                g_pos_map = np.searchsorted(active, g_panel)
                g_vec[g_pos_map] = 0.40 + 0.60 * g_stab
            else:
                g_vec[np.isin(active, g_panel)] = 0.85

            vel[i] *= 0.50
            r1, r2 = rng.random(len(active)), rng.random(len(active))
            v_act = (
                w_in * (vel[i, active] * 2.0)
                + c1 * r1 * (pbest_pos[i, active] - pos[i, active])
                + c2 * r2 * (g_vec - pos[i, active])
            )
            v_act = np.clip(v_act, -0.80, 0.80)
            vel[i, active] = v_act
            pos[i] *= 0.92
            pos[i, active] = np.clip(pos[i, active] + v_act, -0.50, 2.0)

            if use_fwc and len(cur_p[i]) > K_MIN and rng.random() < 0.30:
                weak_idx = int(np.argmin(cur_stab[i]))
                if cur_stab[i][weak_idx] < 0.40:
                    pos[i, cur_p[i][weak_idx]] *= 0.50

            if use_corr and rng.random() < 0.35:
                a_feat = int(rng.choice(cur_p[i]))
                cands = [int(c) for c in partners[a_feat] if c not in cur_p[i]]
                if len(cands) > 0:
                    b_feat = int(rng.choice(cands))
                    pos[i, a_feat] = max(pos[i, a_feat], 0.80)
                    pos[i, b_feat] = max(pos[i, b_feat], 0.85 + rng.uniform(0.0, 0.15))
            elif rng.random() < 0.30:
                src_p = arch_feats if rng.random() < 0.40 else (pool if rng.random() < 0.65 else None)
                f_new = int(rng.choice(src_p)) if src_p is not None else int(rng.integers(0, p_eff))
                pos[i, f_new] = max(pos[i, f_new], 0.75 + rng.uniform(0.0, 0.25))

            k_target = int(np.clip(len(g_panel) + int(rng.integers(-2, 3)), K_MIN, k_lim))
            cand = np.sort(np.argpartition(pos[i], -k_target)[-k_target:].astype(np.int32))

            if cand.tobytes() in tracker.cache:
                cand_stab = cur_stab[i] if (use_fwc and np.array_equal(cand, cur_p[i])) else None
                for _ in range(8):
                    alt = mutate_panel(cand, rng, p_eff, pool, partners, use_corr=use_corr, archive_feats=arch_feats, stab=cand_stab)
                    if alt.tobytes() not in tracker.cache:
                        cand = alt
                        pos[i, cand] = np.maximum(pos[i, cand], 0.65)
                        break

            (obj, _, stab), _ = tracker.evaluate(cand)
            cur_p[i] = cand
            cur_stab[i] = stab

            if dominates(obj, pbest_o[i]) or (not dominates(pbest_o[i], obj) and rng.random() < 0.50):
                pbest_o[i] = obj
                pbest_p[i] = cand.copy()
                pbest_stab[i] = stab.copy()
                pbest_pos[i] = pos[i].copy()
                if use_fwc:
                    pbest_pos[i, cand] = np.maximum(0.40 + 0.60 * stab, 0.20)
    return tracker


def run_nsga2_v3(prep, init_panels, rng, start_time=None):
    tracker = EvalTracker(prep, budget=BUDGET, start_time=start_time)
    p_eff = prep['p_eff']
    k_lim = min(K_MAX, p_eff)
    pool = prep['ranks'][:min(160, p_eff)]
    pop_p, pop_o = [], []
    for p in init_panels:
        (obj, _, _), _ = tracker.evaluate(p)
        pop_p.append(p.copy())
        pop_o.append(obj.copy())

    def nds(objs):
        n = len(objs)
        S = [[] for _ in range(n)]
        nd = np.zeros(n, dtype=np.int32)
        rk = np.zeros(n, dtype=np.int32)
        frs = [[]]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if dominates(objs[i], objs[j]):
                    S[i].append(j)
                elif dominates(objs[j], objs[i]):
                    nd[i] += 1
            if nd[i] == 0:
                frs[0].append(i)
        idx = 0
        while frs[idx]:
            nxt = []
            for i in frs[idx]:
                for j in S[i]:
                    nd[j] -= 1
                    if nd[j] == 0:
                        rk[j] = idx + 1
                        nxt.append(j)
            idx += 1
            frs.append(nxt)
        return frs[:-1], rk

    while not tracker.done:
        arr_o = np.array(pop_o)
        frs, rks = nds(arr_o)
        cd = np.zeros(len(pop_p), dtype=np.float64)
        for fr in frs:
            if fr:
                cd[fr] = crowding_distance(arr_o[fr])

        def tourn():
            a, b = int(rng.integers(0, len(pop_p))), int(rng.integers(0, len(pop_p)))
            return (a if rks[a] < rks[b] else b) if rks[a] != rks[b] else (a if cd[a] >= cd[b] else b)

        off_p, off_o = [], []
        for _ in range(N_POP):
            if tracker.done:
                break
            pa, pb = pop_p[tourn()], pop_p[tourn()]
            union = np.union1d(pa, pb)
            kt = int(np.clip(round(0.5 * (len(pa) + len(pb))) + int(rng.integers(-2, 3)), K_MIN, k_lim))
            child = np.sort(rng.choice(union, size=kt, replace=False)) if len(union) >= kt else union.copy()
            child = mutate_panel(child, rng, p_eff, pool, partners=None, use_corr=False)
            for _ in range(6):
                if child.tobytes() not in tracker.cache:
                    break
                child = mutate_panel(child, rng, p_eff, pool, partners=None, use_corr=False)
            (obj, _, _), _ = tracker.evaluate(child)
            off_p.append(child)
            off_o.append(obj)

        comb_p = pop_p + off_p
        comb_o = np.array(pop_o + off_o)
        frs, _ = nds(comb_o)
        new_p, new_o = [], []
        for fr in frs:
            if len(new_p) + len(fr) <= N_POP:
                for i in fr:
                    new_p.append(comb_p[i]); new_o.append(comb_o[i])
            else:
                rem = N_POP - len(new_p)
                fcd = crowding_distance(comb_o[fr])
                for i in np.argsort(-fcd, kind='stable')[:rem]:
                    new_p.append(comb_p[fr[i]]); new_o.append(comb_o[fr[i]])
                break
        pop_p, pop_o = new_p, new_o
    return tracker


def run_local_worst_corr_v3(prep, init_panels, rng, start_time=None):
    tracker = EvalTracker(prep, budget=BUDGET, start_time=start_time)
    p_eff = prep['p_eff']
    pool = prep['ranks'][:min(160, p_eff)]
    partners = prep['partners']
    inc = None
    inc_k = (np.inf, np.inf, np.inf)
    for p in init_panels:
        (obj, _, _), _ = tracker.evaluate(p)
        k = (float(obj[1]), float(obj[0]), float(obj[2]))
        if k < inc_k:
            inc_k = k; inc = p.copy()
    stale = 0
    while not tracker.done:
        base = tracker.archive.panels[int(rng.integers(0, len(tracker.archive.panels)))] if (rng.random() < 0.10 and stale > 15) else inc
        cand = mutate_panel(base, rng, p_eff, pool, partners, use_corr=True)
        if len(cand) < K_MIN or len(cand) > min(K_MAX, p_eff):
            continue
        (obj, _, _), is_new = tracker.evaluate(cand)
        if is_new:
            k = (float(obj[1]), float(obj[0]), float(obj[2]))
            if k < inc_k:
                inc_k = k; inc = cand.copy(); stale = 0
            else:
                stale += 1
        if not tracker.done and tracker.requests > BUDGET * 8:
            tracker.evaluate(np.sort(rng.choice(p_eff, size=int(rng.integers(K_MIN, min(K_MAX, p_eff) + 1)), replace=False)))
    return tracker


def run_lasso_loco_v3(prep, start_time=None):
    x = prep['x_all']
    y = prep['y_all'] - float(prep['y_all'].mean())
    n, p_eff = x.shape
    xy = (x.T @ y) / n
    a_max = float(np.max(np.abs(xy)))
    alphas = np.geomspace(max(a_max * 0.90, 1e-3), max(a_max * 0.05, 1e-4), 22)
    tracker = EvalTracker(prep, budget=100, start_time=start_time)
    for w in solve_path(x,y,alphas):
        nz = np.flatnonzero(np.abs(w) > 1e-6)
        if len(nz) >= K_MIN:
            if len(nz) > K_MAX:
                nz = nz[np.argsort(-np.abs(w[nz]), kind='stable')[:K_MAX]]
            tracker.evaluate(nz)
    if tracker.evals == 0:
        tracker.evaluate(static_prune(prep['ranks'], prep['corr'], 16))
    panel, _ = tracker.archive.select_knee(use_fwc=False)
    return panel, (clock() - start_time) * 1000.0


def run_stab_sel_v3(prep, rng, start_time=None, n_sub=30):
    x_full = prep['x_all']
    y_full = prep['y_all'] - float(prep['y_all'].mean())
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
        xy = (xs.T @ ys) / half_n
        a_max = float(np.max(np.abs(xy)))
        alphas = np.geomspace(max(a_max * 0.85, 1e-3), max(a_max * 0.12, 1e-4), 10)
        for ai,w in enumerate(solve_path(xs,ys,alphas)):
            sel_counts[ai] += (np.abs(w) > 1e-5)

    max_prob = (sel_counts / float(n_sub)).max(axis=0)
    ranked_global = screen_idx[np.argsort(-max_prob, kind='stable')]
    tracker = EvalTracker(prep, budget=100, start_time=start_time)
    for k in range(K_MIN, min(K_MAX, len(ranked_global)) + 1, 2):
        tracker.evaluate(ranked_global[:k])
    panel, _ = tracker.archive.select_knee(use_fwc=False)
    return panel, (clock() - start_time) * 1000.0


def solve_path(x,y,alphas):
    from sklearn.linear_model import lasso_path
    from sklearn.exceptions import ConvergenceWarning
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        _,w,gap=lasso_path(np.asfortranarray(x),y,alphas=alphas,precompute=False,
                           max_iter=50000,tol=1e-7)
    if not np.isfinite(w).all() or np.max(gap)>1e-6:
        raise ArithmeticError('Invalid LASSO solution')
    return w.T
