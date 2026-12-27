"""Published SOTA related-model comparators for Inv-MOPSO evaluation:
1. VLPSO  (Tran, Xue, & Zhang, IEEE TEVC 2019)
2. COMBPSO (Dhrif et al., 2020)
3. MOEA/D (Zhang & Li, IEEE TEVC 2007) on (f1, f2, f3)
4. Stability Selection (Meinshausen & Buhlmann, JRSS-B 2010)

All methods strictly respect exact distinct evaluation budgets and training-only inputs.
"""
import time
import numpy as np

clock = time.perf_counter


def _das_dennis_24():
    # 21 lattice points on 3D simplex (H=5) + 3 balanced interior vectors = 24 weight vectors
    pts = []
    h = 5
    for i in range(h + 1):
        for j in range(h + 1 - i):
            k = h - i - j
            pts.append([i / h, j / h, k / h])
    pts.extend([
        [0.45, 0.45, 0.10],
        [0.50, 0.35, 0.15],
        [0.35, 0.50, 0.15],
    ])
    w = np.array(pts, dtype=np.float64)
    w = np.maximum(w, 0.02)
    w /= w.sum(axis=1, keepdims=True)
    return w


def _decode_top_k(vec, k, idx_map=None):
    k = int(k)
    top = np.argpartition(vec, -k)[-k:]
    if idx_map is not None:
        top = idx_map[top]
    return np.sort(top.astype(np.int32))


def run_vlpso(mod, prep, init_panels, rng, start_time):
    """Variable-Length PSO (Tran, Xue, & Zhang, IEEE TEVC 2019).
    Uses ranked feature space, 6 variable-length divisions, CLPSO exemplar learning (Pc),
    and stagnation-triggered length-changing mechanism.
    """
    p_eff = prep.get('p_eff', mod.P if hasattr(mod, 'P') else len(prep['ranks']))
    k_min, k_max = mod.K_MIN, mod.K_MAX
    n_pop, budget = mod.N_POP, mod.BUDGET
    ranks = prep['ranks']  # descending relevance order

    tracker = mod.EvalTracker(prep, budget=budget, start_time=start_time)

    # CLPSO learning probabilities Pc_i (Tran et al. 2019 / Liang et al. 2006)
    pc = np.array([
        0.05 + 0.45 * (np.exp(10.0 * i / max(1, n_pop - 1)) - 1.0) / (np.exp(10.0) - 1.0)
        for i in range(n_pop)
    ], dtype=np.float64)

    n_div = 6
    div_size = n_pop // n_div
    max_len = p_eff

    def make_lengths(cur_max):
        lens = np.empty(n_pop, dtype=np.int32)
        for d in range(n_div):
            l_d = max(k_max + 8, int(round(cur_max * (d + 1) / n_div)))
            l_d = min(l_d, p_eff)
            lens[d * div_size:(d + 1) * div_size] = l_d
        return lens

    lengths = make_lengths(max_len)
    # Position/velocity in ranked-feature coordinates (0..p_eff-1 maps to ranks[0..p_eff-1])
    inv_rank = np.empty(p_eff, dtype=np.int32)
    inv_rank[ranks] = np.arange(p_eff, dtype=np.int32)

    pos = rng.uniform(0.0, 0.55, size=(n_pop, p_eff))
    vel = rng.uniform(-0.2, 0.2, size=(n_pop, p_eff))
    pbest_pos = pos.copy()
    pbest_fit = np.full(n_pop, -np.inf, dtype=np.float64)
    pbest_panel = [None] * n_pop
    gbest_fit = -np.inf
    gbest_panel = None
    gbest_len = max_len

    def fitness(obj):
        # Mean LOCO AUROC with small parsimony preference (Tran et al. style)
        return (1.0 - float(obj[0])) - 0.004 * (float(obj[2]) / k_max)

    # Evaluate shared initial 24 panels
    for i, p in enumerate(init_panels):
        (obj, _, _), _ = tracker.evaluate(p)
        f = fitness(obj)
        r_idx = inv_rank[p]
        pos[i, r_idx] = 0.72 + rng.uniform(-0.08, 0.08, size=len(p))
        pbest_pos[i] = pos[i].copy()
        pbest_fit[i] = f
        pbest_panel[i] = p.copy()
        if f > gbest_fit:
            gbest_fit = f
            gbest_panel = p.copy()
            gbest_len = max(int(lengths[i]), int(r_idx.max()) + 1)

    # Exemplar assignments per particle/dimension
    exemplars = np.zeros((n_pop, p_eff), dtype=np.int32)

    def refresh_exemplars(i):
        L_i = int(lengths[i])
        for d in range(L_i):
            if rng.random() < pc[i]:
                elig = np.flatnonzero(lengths > d)
                if len(elig) >= 2:
                    a, b = rng.choice(elig, size=2, replace=False)
                    exemplars[i, d] = a if pbest_fit[a] >= pbest_fit[b] else b
                else:
                    exemplars[i, d] = i
            else:
                exemplars[i, d] = i

    for i in range(n_pop):
        refresh_exemplars(i)

    stagnate = 0
    g_stagnate = 0
    beta_len = 4
    c_acc = 1.49445

    while not tracker.done:
        frac = min(1.0, tracker.evals / float(budget))
        w_in = 0.90 - 0.50 * frac
        improved_g = False

        for i in range(n_pop):
            if tracker.done:
                break
            L_i = int(lengths[i])
            ex_idx = exemplars[i, :L_i]
            ex_vals = pbest_pos[ex_idx, np.arange(L_i)]
            r = rng.random(L_i)
            v_new = w_in * vel[i, :L_i] + c_acc * r * (ex_vals - pos[i, :L_i])
            v_new = np.clip(v_new, -0.60, 0.60)
            vel[i, :L_i] = v_new
            pos[i, :L_i] = np.clip(pos[i, :L_i] + v_new, 0.0, 1.0)

            # Threshold decode (>0.6) clamped to [k_min, k_max]
            sel_r = np.flatnonzero(pos[i, :L_i] > 0.60)
            if len(sel_r) < k_min:
                cand = _decode_top_k(pos[i, :L_i], k_min, idx_map=ranks)
            elif len(sel_r) > k_max:
                cand = _decode_top_k(pos[i, :L_i], k_max, idx_map=ranks)
            else:
                cand = np.sort(ranks[sel_r].astype(np.int32))

            # Avoid burning infinite loops on repeats
            if cand.tobytes() in tracker.cache:
                for _ in range(6):
                    k_alt = int(np.clip(len(cand) + int(rng.integers(-1, 2)), k_min, k_max))
                    alt_r = inv_rank[cand].copy()
                    # Swap 1 rank inside [0, L_i)
                    drop_pos = int(rng.integers(0, len(alt_r)))
                    new_r = int(rng.integers(0, L_i))
                    if new_r not in alt_r:
                        alt_r[drop_pos] = new_r
                        alt_cand = np.sort(ranks[alt_r[:k_alt]].astype(np.int32))
                        if len(alt_cand) >= k_min and alt_cand.tobytes() not in tracker.cache:
                            cand = alt_cand
                            break

            (obj, _, _), is_new = tracker.evaluate(cand)
            f = fitness(obj)
            if f > pbest_fit[i]:
                pbest_fit[i] = f
                pbest_pos[i, :L_i] = pos[i, :L_i]
                pbest_panel[i] = cand.copy()
                if f > gbest_fit:
                    gbest_fit = f
                    gbest_panel = cand.copy()
                    gbest_len = L_i
                    improved_g = True
            else:
                if rng.random() < 0.25:
                    refresh_exemplars(i)

        if improved_g:
            g_stagnate = 0
        else:
            g_stagnate += 1
            if g_stagnate >= beta_len:
                # VLPSO length-changing mechanism
                g_stagnate = 0
                new_max = max(k_max + 16, gbest_len)
                if new_max == max_len:
                    new_max = max(k_max + 16, int(round(max_len * 0.75)))
                max_len = new_max
                lengths = make_lengths(max_len)
                for i in range(n_pop):
                    refresh_exemplars(i)

    return tracker, gbest_panel


def run_combpso(mod, prep, init_panels, rng, start_time):
    """COMBPSO (Dhrif et al., 2020): Combinatorial BPSO with composite 4-pillar fitness
    (classification performance, feature relevance, subset stability, and subset size).
    """
    p_eff = prep.get('p_eff', mod.P if hasattr(mod, 'P') else len(prep['ranks']))
    k_min, k_max = mod.K_MIN, mod.K_MAX
    n_pop, budget = mod.N_POP, mod.BUDGET
    ranks = prep['ranks']

    # Normalized training-only relevance score in [0, 1]
    rel = np.empty(p_eff, dtype=np.float64)
    rel[ranks] = np.linspace(1.0, 0.0, p_eff)

    tracker = mod.EvalTracker(prep, budget=budget, start_time=start_time)

    # Binary particle representation + continuous velocity
    bits = np.zeros((n_pop, p_eff), dtype=np.float64)
    vel = rng.uniform(-0.5, 0.5, size=(n_pop, p_eff))
    pbest_bits = np.zeros_like(bits)
    pbest_sets = []
    pbest_fit = np.full(n_pop, -np.inf, dtype=np.float64)
    gbest_bits = np.zeros(p_eff, dtype=np.float64)
    gbest_fit = -np.inf
    gbest_panel = None

    def jaccard_stability(panel_set, ref_sets):
        if len(ref_sets) == 0:
            return 0.0
        tot = 0.0
        for rs in ref_sets:
            u = len(panel_set | rs)
            tot += (len(panel_set & rs) / u) if u > 0 else 0.0
        return tot / len(ref_sets)

    def comb_fitness(panel, obj, ref_sets):
        auc_mean = 1.0 - float(obj[0])
        rel_mean = float(rel[panel].mean())
        stab = jaccard_stability(set(panel.tolist()), ref_sets)
        size_pen = float(len(panel)) / float(k_max)
        return 0.70 * auc_mean + 0.12 * rel_mean + 0.12 * stab - 0.06 * size_pen

    # Initialize from exact same 24 starting panels
    init_sets = [set(p.tolist()) for p in init_panels]
    for i, p in enumerate(init_panels):
        (obj, _, _), _ = tracker.evaluate(p)
        bits[i, p] = 1.0
        pbest_bits[i] = bits[i].copy()
        pbest_sets.append(set(p.tolist()))
        others = [init_sets[j] for j in range(len(init_sets)) if j != i]
        f = comb_fitness(p, obj, others)
        pbest_fit[i] = f
        if f > gbest_fit:
            gbest_fit = f
            gbest_bits = bits[i].copy()
            gbest_panel = p.copy()

    while not tracker.done:
        frac = min(1.0, tracker.evals / float(budget))
        w_in = 0.90 - 0.50 * frac
        c1 = c2 = 1.5
        for i in range(n_pop):
            if tracker.done:
                break
            r1 = rng.random(p_eff)
            r2 = rng.random(p_eff)
            vel[i] = np.clip(
                w_in * vel[i] + c1 * r1 * (pbest_bits[i] - bits[i]) + c2 * r2 * (gbest_bits - bits[i]),
                -4.0, 4.0
            )
            # Sigmoid transfer probability biased toward sparse cardinality (k ~ 10 / p_eff)
            prob = 1.0 / (1.0 + np.exp(-vel[i]))
            # Score features combining sigmoid probability + stochastic draw, decode top-k
            k_target = int(np.clip(int(pbest_bits[i].sum()) + int(rng.integers(-1, 2)), k_min, k_max))
            score = prob + rng.uniform(-0.18, 0.18, size=p_eff)
            cand = _decode_top_k(score, k_target)

            if cand.tobytes() in tracker.cache:
                for _ in range(6):
                    alt = list(cand)
                    drop_i = int(rng.integers(0, len(alt)))
                    # Pick from high-prob or relevance pool
                    top_p = np.argpartition(prob, -60)[-60:]
                    f_new = int(rng.choice(top_p))
                    if f_new not in alt:
                        alt[drop_i] = f_new
                        alt_arr = np.sort(np.array(alt, dtype=np.int32))
                        if alt_arr.tobytes() not in tracker.cache:
                            cand = alt_arr
                            break

            (obj, _, _), _ = tracker.evaluate(cand)
            bits[i].fill(0.0)
            bits[i, cand] = 1.0
            others = [pbest_sets[j] for j in range(n_pop) if j != i]
            f = comb_fitness(cand, obj, others)
            if f > pbest_fit[i]:
                pbest_fit[i] = f
                pbest_bits[i] = bits[i].copy()
                pbest_sets[i] = set(cand.tolist())
                if f > gbest_fit:
                    gbest_fit = f
                    gbest_bits = bits[i].copy()
                    gbest_panel = cand.copy()

    return tracker, gbest_panel


def run_moead(mod, prep, init_panels, rng, start_time):
    """MOEA/D (Zhang & Li, IEEE TEVC 2007) with Tchebycheff decomposition
    on the exact same 3 objectives (f1, f2, f3) and shared 24 initial panels.
    """
    p_eff = prep.get('p_eff', mod.P if hasattr(mod, 'P') else len(prep['ranks']))
    k_min, k_max = mod.K_MIN, mod.K_MAX
    n_pop, budget = mod.N_POP, mod.BUDGET
    pool = prep['ranks'][:min(140, p_eff)]

    weights = _das_dennis_24()
    dists = np.linalg.norm(weights[:, None, :] - weights[None, :, :], axis=-1)
    T = 6
    neighbors = np.argsort(dists, axis=1)[:, :T]
    scale = np.array([0.50, 0.50, float(k_max - k_min)], dtype=np.float64)

    tracker = mod.EvalTracker(prep, budget=budget, start_time=start_time)
    pop_p = []
    pop_o = []
    z_ideal = np.array([np.inf, np.inf, np.inf], dtype=np.float64)

    for p in init_panels:
        (obj, _, _), _ = tracker.evaluate(p)
        pop_p.append(p.copy())
        pop_o.append(obj.copy())
        z_ideal = np.minimum(z_ideal, obj)

    def tcheb(obj, w_vec):
        return float(np.max(w_vec * np.abs(obj - z_ideal) / scale))

    while not tracker.done:
        for i in range(n_pop):
            if tracker.done:
                break
            if rng.random() < 0.85:
                a_i, b_i = rng.choice(neighbors[i], size=2, replace=False)
            else:
                a_i, b_i = rng.choice(n_pop, size=2, replace=False)
            pa, pb = pop_p[int(a_i)], pop_p[int(b_i)]
            union = np.union1d(pa, pb)
            k_target = int(np.clip(round(0.5 * (len(pa) + len(pb))) + int(rng.integers(-1, 2)), k_min, k_max))
            child = np.sort(rng.choice(union, size=k_target, replace=False)) if len(union) >= k_target else union.copy()

            # Mutate using module's standard non-corr mutation
            if hasattr(mod, 'P'):
                child = mod.mutate_panel(child, rng, pool, partners=None, use_corr=False)
            else:
                child = mod.mutate_panel(child, rng, p_eff, pool, partners=None, use_corr=False)

            for _ in range(6):
                if child.tobytes() not in tracker.cache:
                    break
                if hasattr(mod, 'P'):
                    child = mod.mutate_panel(child, rng, pool, partners=None, use_corr=False)
                else:
                    child = mod.mutate_panel(child, rng, p_eff, pool, partners=None, use_corr=False)

            (obj, _, _), _ = tracker.evaluate(child)
            z_ideal = np.minimum(z_ideal, obj)

            # Update at most nr=2 neighborhood subproblems
            n_upd = 0
            perm_nb = rng.permutation(neighbors[i])
            for nb in perm_nb:
                nb = int(nb)
                if tcheb(obj, weights[nb]) < tcheb(pop_o[nb], weights[nb]):
                    pop_p[nb] = child.copy()
                    pop_o[nb] = obj.copy()
                    n_upd += 1
                    if n_upd >= 2:
                        break

    return tracker


def run_stab_sel(mod, prep, rng, start_time, n_sub=30):
    """Stability Selection (Meinshausen & Buhlmann, JRSS-B 2010) with randomized LASSO
    on 50% subsamples of training data, selecting panel size k in [K_MIN, K_MAX] via inner LOCO knee.
    """
    x_full = prep['x_all']
    y_full = prep['y_all'] - float(prep['y_all'].mean())
    n, p_eff = x_full.shape
    k_min, k_max = mod.K_MIN, mod.K_MAX

    # Pre-screen top 256 by marginal abs correlation for fast coordinate descent when P is huge
    xy_full = np.abs((x_full.T @ y_full) / n)
    m_screen = min(p_eff, 256)
    screen_idx = np.sort(np.argpartition(xy_full, -m_screen)[-m_screen:])
    xs_all = x_full[:, screen_idx]

    # 30 half-samples with randomized feature weights in [0.5, 1.0] (Meinshausen & Buhlmann 2010)
    sel_counts = np.zeros((10, m_screen), dtype=np.float64)
    half_n = n // 2
    for _ in range(n_sub):
        sub_rows = rng.choice(n, size=half_n, replace=False)
        rw = rng.uniform(0.5, 1.0, size=m_screen)
        xs = xs_all[sub_rows] * rw[None, :]
        ys = y_full[sub_rows]
        ys = ys - float(ys.mean())
        xy = (xs.T @ ys) / half_n
        a_max = float(np.max(np.abs(xy)))
        alphas = np.geomspace(max(a_max * 0.85, 1e-3), max(a_max * 0.15, 1e-4), 10)
        w = np.zeros(m_screen, dtype=np.float64)
        r = ys.copy()
        for ai, alpha in enumerate(alphas):
            for _ in range(6):
                max_diff = 0.0
                for j in range(m_screen):
                    old = w[j]
                    rho = (xs[:, j] @ r) / half_n + old
                    new = (rho - alpha) if rho > alpha else ((rho + alpha) if rho < -alpha else 0.0)
                    if new != old:
                        r -= (new - old) * xs[:, j]
                        w[j] = new
                        d = abs(new - old)
                        if d > max_diff:
                            max_diff = d
                if max_diff < 5e-4:
                    break
            sel_counts[ai] += (np.abs(w) > 1e-5)

    max_prob = (sel_counts / float(n_sub)).max(axis=0)
    order_local = np.argsort(-max_prob, kind='stable')
    ranked_global = screen_idx[order_local]

    tracker = mod.EvalTracker(prep, budget=100, start_time=start_time)
    for k in range(k_min, k_max + 1):
        tracker.evaluate(ranked_global[:k])

    panel, obj = tracker.archive.select_knee(use_fwc=False)
    elapsed_ms = (clock() - start_time) * 1000.0
    return panel, obj, tracker.archive.hv(), elapsed_ms, tracker.evals
