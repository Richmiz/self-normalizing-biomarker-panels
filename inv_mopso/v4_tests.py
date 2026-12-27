"""Check held-out isolation, unused columns and response to scale changes."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_engine as V4


def test_isolation_and_invariance():
    rng = np.random.default_rng(2026)
    p = 120
    for mode in ('microbiome_sn', 'expr_sn'):
        blocks = {}
        for b in ('B0', 'B1', 'B2', 'B3', 'B4'):
            n = 48
            y = np.concatenate([np.ones(24), -np.ones(24)])
            if mode == 'microbiome_sn':
                x = np.exp(rng.normal(-2.0, 1.0, size=(n, p)))
                x[:, :4] *= np.where(y[:, None] > 0, 2.5, 0.5)
                x[:, 4:8] *= np.where(y[:, None] > 0, 0.4, 2.0)
                x /= x.sum(axis=1, keepdims=True)
            else:
                x = rng.normal(6.0, 1.5, size=(n, p))
                x[:, :4] += np.where(y[:, None] > 0, 1.2, -1.2)
                x[:, 4:8] += np.where(y[:, None] > 0, -1.2, 1.2)
            blocks[b] = [(b, x, y)]

        # Aggressive mutation of held-out B4
        mut = {k: list(v) for k, v in blocks.items()}
        sn, xb, yb = blocks['B4'][0]
        mut['B4'] = [(sn, xb * 17.0 + 3.0, -yb.copy())]

        for model in ('hinge_ridge', 'logreg'):
            p1 = V4.prepare_v4_split(blocks, ['B0', 'B1', 'B2', 'B3'], model, mode)
            p2 = V4.prepare_v4_split(mut, ['B0', 'B1', 'B2', 'B3'], model, mode)
            assert np.array_equal(p1['feat_mask'], p2['feat_mask'])
            assert np.array_equal(p1['x_full_raw'], p2['x_full_raw'])

            init1 = V4.build_sn_init(p1, np.random.default_rng(11))
            init2 = V4.build_sn_init(p2, np.random.default_rng(11))
            tr1 = V4.run_sn_inv_mopso_v4(p1, init1, np.random.default_rng(13), budget=60)
            tr2 = V4.run_sn_inv_mopso_v4(p2, init2, np.random.default_rng(13), budget=60)
            k1, _ = V4.select_knee_v4(tr1.archive, use_fwc=True)
            k2, _ = V4.select_knee_v4(tr2.archive, use_fwc=True)
            assert np.array_equal(k1, k2) and 4 <= len(k1) <= 16

            # 1) Assay-level sparsity test: corrupt ALL P - k unselected test columns to NaN!
            r_clean = V4.evaluate_sn_panel_outer(p1, blocks['B4'], k1)
            xb_nan = xb.copy()
            unselected = np.ones(p, dtype=bool)
            unselected[p1['feat_mask'][k1]] = False
            xb_nan[:, unselected] = np.nan
            r_nan = V4.evaluate_sn_panel_outer(p1, [(sn, xb_nan, yb)], k1)
            assert np.array_equal(r_clean['subgroups'][0]['score'], r_nan['subgroups'][0]['score'])

            # 2) Shift response test: arbitrary per-patient platform offset / scaling!
            if mode == 'expr_sn':
                offsets = rng.uniform(-10.0, 10.0, size=(len(yb), 1))
                r_shift = V4.evaluate_sn_panel_outer(p1, [(sn, xb + offsets, yb)], k1)
                assert np.allclose(r_clean['subgroups'][0]['score'], r_shift['subgroups'][0]['score'], atol=1e-12)
            else:
                # Strictly positive microbiome abundances scaled by arbitrary per-patient depth c_i (>> eps=1e-6)
                xb_pos = np.maximum(xb, 1e-2)
                scales = np.exp(rng.uniform(-2.0, 2.0, size=(len(yb), 1)))
                r_pos = V4.evaluate_sn_panel_outer(p1, [(sn, xb_pos, yb)], k1)
                r_sc = V4.evaluate_sn_panel_outer(p1, [(sn, xb_pos * scales, yb)], k1)
                assert np.allclose(r_pos['subgroups'][0]['score'], r_sc['subgroups'][0]['score'], atol=2e-3)

    print('PASS: V4 outer-cohort isolation, unused features, additive offsets and approximate scaling with positive inputs.')


if __name__ == '__main__':
    test_isolation_and_invariance()
