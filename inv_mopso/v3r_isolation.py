"""Leakage, determinism, and ensemble unit tests for Inv-MOPSO v3."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import v3r_engine as V3


def test_v3_isolation():
    rng = np.random.default_rng(777)
    p = 120
    blocks = {}
    for b in ('B0', 'B1', 'B2', 'B3', 'B4'):
        n = 48
        y = np.concatenate([np.ones(24), -np.ones(24)])
        x = np.exp(rng.normal(-3.0, 1.0, size=(n, p)))
        x *= (rng.random((n, p)) > 0.30)
        x[:, :6] += np.where(y[:, None] > 0, 0.05, 0.0)
        x /= x.sum(axis=1, keepdims=True)
        blocks[b] = [(b, x, y)]

    # Mutate held-out block B4 aggressively
    mut = {k: list(v) for k, v in blocks.items()}
    sn, xb, yb = blocks['B4'][0]
    mut['B4'] = [(sn, xb * 5.0 + 0.01, -yb.copy())]

    for model in ('hinge_ridge', 'logreg'):
        for mode in ('microbiome_clr', 'rnaseq_znorm'):
            prep1 = V3.prepare_split(blocks, ['B0', 'B1', 'B2', 'B3'], model, mode)
            prep2 = V3.prepare_split(mut, ['B0', 'B1', 'B2', 'B3'], model, mode)
            assert np.array_equal(prep1['feat_mask'], prep2['feat_mask'])
            assert np.allclose(prep1['x_all'], prep2['x_all'], atol=1e-12)
            init1 = V3.build_initial_panels(prep1, np.random.default_rng(11))
            init2 = V3.build_initial_panels(prep2, np.random.default_rng(11))
            tr1 = V3.run_mopso_v3(prep1, init1, np.random.default_rng(13), True, True, V3.clock())
            tr2 = V3.run_mopso_v3(prep2, init2, np.random.default_rng(13), True, True, V3.clock())
            ens1 = tr1.archive.select_diverse_ensemble(e_size=V3.E_ENS, use_fwc=True)
            ens2 = tr2.archive.select_diverse_ensemble(e_size=V3.E_ENS, use_fwc=True)
            assert len(ens1) == len(ens2) >= 1
            for a, b in zip(ens1, ens2):
                assert np.array_equal(a, b)
            assert tr1.evals == V3.BUDGET
    print('PASS: Inv-MOPSO v3 outer-cohort isolation, CLR, row_znorm, hinge_ridge, logreg, Pareto-Knee Ensemble')


if __name__ == '__main__':
    test_v3_isolation()
