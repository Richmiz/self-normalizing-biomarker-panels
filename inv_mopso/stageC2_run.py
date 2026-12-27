"""Crohn disease metagenomes."""
import csv, io, zipfile
import numpy as np
def load_siamcat_cd():
    zmeta = zipfile.ZipFile('data/stageC2/siamcat_cd/metadata.zip')
    zmot = zipfile.ZipFile('data/stageC2/siamcat_cd/motus.zip')
    studies = [
        ('Franzosa_2019', 'meta_Franzosa_2019.tsv', 'Franzosa_2019_motus.tsv', None, None),
        ('HMP2', 'meta_HMP2.tsv', 'HMP2_motus.tsv', 'Individual_ID', 'Timepoint'),
        ('He_2017', 'meta_He_2017.tsv', 'He_2017_motus.tsv', None, None),
        ('Lewis_2015', 'meta_Lewis_2015.tsv', 'Lewis_2015_motus.tsv', 'Subject', 'Time'),
        ('metaHIT', 'meta_metaHIT.tsv', 'metaHIT_motus.tsv', 'Individual_ID', 'Sampling_day'),
    ]
    blocks = {}
    feat_names = None

    for name, mfn, motfn, id_col, t_col in studies:
        rows = list(csv.DictReader(io.StringIO(zmeta.read(mfn).decode('utf-8', errors='replace')), delimiter='\t'))
        cd_rows = [r for r in rows if r.get('Group') in ('CD', 'CTR')]
        if id_col:
            def t_key(r):
                val = r.get(t_col, '')
                try:
                    return (0, float(val), r['Sample_ID'])
                except Exception:
                    return (1, str(val), r['Sample_ID'])
            cd_rows.sort(key=t_key)
            seen = set()
            dedup = []
            for r in cd_rows:
                uid = r[id_col]
                if uid not in seen:
                    seen.add(uid)
                    dedup.append(r)
            cd_rows = dedup

        label_map = {r['Sample_ID']: (1.0 if r['Group'] == 'CD' else -1.0) for r in cd_rows}
        mlines = zmot.read(motfn).decode('utf-8', errors='replace').splitlines()
        hdr = mlines[0].split('\t')
        kept_ids = [h for h in hdr if h in label_map]
        kept_cols = [i + 1 for i, h in enumerate(hdr) if h in label_map]

        names = []
        vals = []
        for line in mlines[1:]:
            parts = line.split('\t')
            fname = parts[0]
            if fname in ('-1', 'unassigned', 'unmapped'):
                continue
            names.append(fname)
            vals.append([float(parts[c]) for c in kept_cols])
        if feat_names is None:
            feat_names = np.array(names)
        else:
            assert len(names) == len(feat_names) and names[0] == feat_names[0], f'Feature mismatch in {name}'

        counts = np.array(vals, dtype=np.float64).T  # (n_samples, n_features)
        rsum = counts.sum(axis=1, keepdims=True)
        # Keep only samples with positive mapped counts
        valid = (rsum[:, 0] > 0.0)
        relab = counts[valid] / rsum[valid]
        y = np.array([label_map[kept_ids[i]] for i in range(len(kept_ids)) if valid[i]], dtype=np.float64)
        blocks[name] = [(name, relab, y)]

    return blocks, feat_names, 'microbiome'
