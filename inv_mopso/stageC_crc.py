"""Colorectal cancer metagenomes grouped by study."""
import csv
from pathlib import Path
import numpy as np
BLOCKS = (
    'FengQ_2015',
    'HanniganGD_2018',
    'Thomas',
    'VogtmannE_2016',
    'YachidaS_2019',
    'YangY_2021c',
    'ZellerG_2014',
)
def load_crc_blocks():
    review_path = Path('data/audit/review.csv')
    relab_path = Path('data/Relab.all.samples.tsv')
    meta = {}
    with review_path.open('r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            blk = r['candidate_block'].strip()
            if blk:
                meta[r['id']] = (blk, r['cohort'].strip(), 1.0 if r['condition'].strip() == 'CRC' else -1.0)

    with relab_path.open('r', encoding='utf-8') as f:
        header = f.readline().rstrip('\n').split('\t')
        kept_ids = [h for h in header if h in meta]
        kept_cols = [i + 1 for i, h in enumerate(header) if h in meta]
        genera = []
        rows = []
        for line in f:
            parts = line.rstrip('\n').split('\t')
            genera.append(parts[0])
            rows.append([float(parts[c]) for c in kept_cols])

    mat = np.array(rows, dtype=np.float64).T  # (n_samples, n_genera)
    genera = np.array(genera)

    # Group by block, preserving sub-cohort arrays inside each block
    blocks = {}
    for blk in BLOCKS:
        sub_names = sorted({meta[sid][1] for sid in kept_ids if meta[sid][0] == blk})
        subs = []
        for sn in sub_names:
            idxs = [i for i, sid in enumerate(kept_ids) if meta[sid][0] == blk and meta[sid][1] == sn]
            x_raw = mat[idxs]
            y = np.array([meta[kept_ids[i]][2] for i in idxs], dtype=np.float64)
            subs.append((sn, x_raw, y))
        blocks[blk] = subs
    return blocks, genera
