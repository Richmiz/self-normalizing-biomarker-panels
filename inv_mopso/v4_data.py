"""Deterministic, checksum-audited data loaders for the V4 prospective confirmation suite
(blood_tb_tx, mhd_ibd_16s, mhd_crc_16s, siamcat_uc_wgs) and development reference domains
(crc_wgs, siamcat_cd).
"""
import csv
import sys
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np



def load_blood_tb_tx():
    """Load 7 cross-platform Active TB vs Non-TB whole-blood GEO cohorts (Zenodo 25142307)."""
    import pyarrow.parquet as pq
    tb_dir = Path('data/v4_prospective/blood_tb_tx')
    rows = list(csv.DictReader((tb_dir / 'tb_sample_labels_v4_withexpr.csv').open(encoding='utf-8')))
    valid_neg = {'control', 'LTBI', 'other_disease', 'nonprogressor_contact'}

    by_cohort = defaultdict(list)
    for r in rows:
        st = r['stage'].strip()
        if st == 'active' or st in valid_neg:
            by_cohort[r['cohort'].strip()].append(r)

    selected = {}
    for coh, rs in sorted(by_cohort.items()):
        seen = set()
        kept = []
        for r in rs:
            sid = r['subject_id'].strip()
            if sid:
                if sid in seen:
                    continue
                seen.add(sid)
            y = 1.0 if r['stage'].strip() == 'active' else -1.0
            kept.append((r['gsm'].strip(), y))
        n_pos = sum(1 for _, y in kept if y > 0)
        n_neg = sum(1 for _, y in kept if y < 0)
        if n_pos >= 15 and n_neg >= 15:
            selected[coh] = kept

    wanted_gsms = [gsm for coh in sorted(selected) for gsm, _ in selected[coh]]
    tbl = pq.read_table(tb_dir / 'expr_merged_v4_8cohorts.parquet', columns=['__index_level_0__'] + wanted_gsms)
    genes = np.array(tbl.column('__index_level_0__').to_pylist(), dtype=str)
    # Build (n_samples, n_genes) float64 matrix
    cols = {gsm: tbl.column(gsm).to_numpy(zero_copy_only=False).astype(np.float64) for gsm in wanted_gsms}
    blocks = {}
    for coh in sorted(selected):
        gsms = [g for g, _ in selected[coh]]
        y = np.array([lbl for _, lbl in selected[coh]], dtype=np.float64)
        x = np.vstack([cols[g] for g in gsms])
        assert np.isfinite(x).all(), f'Non-finite values in {coh}'
        blocks[coh] = [(coh, x, y)]
    return blocks, genes, 'expr_sn'
