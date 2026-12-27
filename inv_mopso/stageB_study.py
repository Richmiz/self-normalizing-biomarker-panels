"""Synthetic cohort generator."""
import numpy as np
P = 1024
K_MIN, K_MAX = 4, 16
N_POP = 24
BUDGET = 600
CHECKPOINTS = (150, 300, 600)
TRAIN_SIZES = (60, 68, 76, 84, 92, 100)
TARGET_SIZE = 400
SCENARIOS = (
    'reversing_redundant',
    'suppressors_shift',
    'heterogeneous_mix',
    'compositional_shift',
    'null_control',
)
N_SIGNAL_REPS = 20
N_NULL_REPS = 12
def dataset_plan():
    plan = []
    idx = 0
    for sc in SCENARIOS:
        reps = N_NULL_REPS if sc == 'null_control' else N_SIGNAL_REPS
        for r in range(reps):
            model = 'ridge' if (r % 2 == 0) else 'logreg'
            plan.append((idx, sc, r, model))
            idx += 1
    return plan


def generate(scenario, rep):
    sc_id = SCENARIOS.index(scenario)
    rng = np.random.default_rng([441923, sc_id, rep])
    order = rng.permutation(P)
    flips = set(rng.choice(len(TRAIN_SIZES), 2, replace=False).tolist())
    n_list = list(TRAIN_SIZES) + [TARGET_SIZE]
    data = []

    if scenario == 'compositional_shift':
        base_mu = rng.uniform(-4.0, 0.0, size=P)
        cohort_shifts = rng.normal(0.0, 0.40, size=(len(n_list), P))
        for j, n in enumerate(n_list):
            y = rng.permutation(np.arange(n) < n // 2) * 2.0 - 1.0
            z = base_mu[None, :] + cohort_shifts[j][None, :] + rng.normal(0.0, 0.80, size=(n, P))
            z[:, 0:4] += y[:, None] * 0.44
            for t in range(4):
                u = rng.normal(0.0, 1.50, size=n)
                z[:, 4 + 2 * t] += u + 0.44 * y
                z[:, 5 + 2 * t] += u - 0.44 * y
            # 24 correlated pure-noise decoy pairs (cols 12..59)
            for t in range(24):
                u = rng.normal(0.0, 1.50, size=n)
                z[:, 12 + 2 * t] += u
                z[:, 13 + 2 * t] += u
            sgn = -1.0 if (j in flips or j == len(TRAIN_SIZES)) else 1.0
            z[:, 60:72] += y[:, None] * (0.62 * sgn)
            drop_prob = np.full(P, 0.55)
            drop_prob[:72] = 0.15
            mask_nonzero = rng.random((n, P)) >= drop_prob[None, :]
            counts = np.where(mask_nonzero, np.exp(np.clip(z, -10.0, 10.0)), 0.0)
            row_sum = counts.sum(axis=1, keepdims=True)
            row_sum = np.where(row_sum > 0.0, row_sum, 1.0)
            x = np.log1p(1e6 * (counts / row_sum))
            data.append((x[:, order], y))
        return data[:-1], data[-1], order

    drop_map = [set(rng.choice(len(TRAIN_SIZES), 2, replace=False).tolist()) for _ in range(6)]
    for j, n in enumerate(n_list):
        y = rng.permutation(np.arange(n) < n // 2) * 2.0 - 1.0
        x = rng.normal(size=(n, P))
        sgn = -1.0 if (j in flips or j == len(TRAIN_SIZES)) else 1.0

        if scenario == 'reversing_redundant':
            latent = rng.normal(size=(n, 6)) + y[:, None] * np.linspace(0.20, 0.34, 6)
            x[:, :24] = np.repeat(latent, 4, axis=1) * np.sqrt(0.85) + np.sqrt(0.15) * rng.normal(size=(n, 24))
            x[:, 24:38] += y[:, None] * (0.50 * sgn)
            nlat = rng.normal(size=(n, 10))
            x[:, 38:78] = np.repeat(nlat, 4, axis=1) * np.sqrt(0.85) + np.sqrt(0.15) * rng.normal(size=(n, 40))

        elif scenario == 'suppressors_shift':
            for t in range(5):
                u = rng.normal(0.0, 1.25, size=n)
                x[:, 2 * t] = u + 0.25 * y + rng.normal(0.0, 0.35, size=n)
                x[:, 2 * t + 1] = u - 0.25 * y + rng.normal(0.0, 0.35, size=n)
            for t in range(30):
                u = rng.normal(0.0, 1.25, size=n)
                x[:, 10 + 2 * t] = u + rng.normal(0.0, 0.35, size=n)
                x[:, 11 + 2 * t] = u + rng.normal(0.0, 0.35, size=n)
            x[:, 70:82] += y[:, None] * (0.50 * sgn)

        elif scenario == 'heterogeneous_mix':
            x[:, 0:3] += y[:, None] * 0.26
            for c_idx in range(6):
                if j == len(TRAIN_SIZES) or (j not in drop_map[c_idx]):
                    x[:, 3 + c_idx] += y * 0.36
            for t in range(2):
                u = rng.normal(0.0, 1.20, size=n)
                x[:, 9 + 2 * t] = u + 0.24 * y + rng.normal(0.0, 0.35, size=n)
                x[:, 10 + 2 * t] = u - 0.24 * y + rng.normal(0.0, 0.35, size=n)
            for t in range(20):
                u = rng.normal(0.0, 1.20, size=n)
                x[:, 13 + 2 * t] = u + rng.normal(0.0, 0.35, size=n)
                x[:, 14 + 2 * t] = u + rng.normal(0.0, 0.35, size=n)
            x[:, 53:65] += y[:, None] * (0.52 * sgn)

        elif scenario == 'null_control':
            pass

        x += rng.normal(0.0, 0.35, size=(1, P))
        data.append((x[:, order], y))
    return data[:-1], data[-1], order
