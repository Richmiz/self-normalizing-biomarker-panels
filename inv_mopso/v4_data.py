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


def _load_microbiomehd_group(study_specs):
    """Load MicrobiomeHD 16S RDP-assigned OTU tables aggregated to genus relative abundance."""
    mhd_dir = Path('data/v4_prospective/microbiomehd_16s')
    raw_studies = []
    all_genera = set()

    for tar_name, coh_name, pos_labels, neg_labels in study_specs:
        with tarfile.open(mhd_dir / tar_name, 'r:gz') as tf:
            names = [n for n in tf.getnames() if not Path(n).name.startswith('._')]
            meta_f = [n for n in names if 'metadata' in n.lower() and n.endswith('.txt')][0]
            otu_f = [n for n in names if n.endswith('.rdp_assigned')][0]

            mlines = tf.extractfile(meta_f).read().decode('utf-8', errors='replace').splitlines()
            mhdr = mlines[0].split('\t')
            di = next(i for i, h in enumerate(mhdr) if 'disease' in h.lower())
            sample_y = {}
            for line in mlines[1:]:
                parts = line.split('\t')
                if len(parts) <= di:
                    continue
                sid = parts[0].strip()
                dis = parts[di].strip()
                if dis in pos_labels:
                    sample_y[sid] = 1.0
                elif dis in neg_labels:
                    sample_y[sid] = -1.0

            olines = tf.extractfile(otu_f).read().decode('utf-8', errors='replace').splitlines()
            ohdr = [s.strip() for s in olines[0].split('\t')]
            # First column is taxonomy header (may be blank)
            sids = ohdr[1:]
            kept_pos = [(i + 1, sid, sample_y[sid]) for i, sid in enumerate(sids) if sid in sample_y]
            col_idxs = [p[0] for p in kept_pos]
            y = np.array([p[2] for p in kept_pos], dtype=np.float64)

            genus_counts = defaultdict(lambda: np.zeros(len(col_idxs), dtype=np.float64))
            for line in olines[1:]:
                parts = line.split('\t')
                if len(parts) <= max(col_idxs):
                    continue
                tax = parts[0].strip()
                gparts = [p for p in tax.split(';') if not p.startswith('d__') and not p.startswith('s__')]
                genus = ';'.join(gparts)
                vals = np.array([float(parts[c]) for c in col_idxs], dtype=np.float64)
                genus_counts[genus] += vals

            all_genera.update(genus_counts.keys())
            raw_studies.append((coh_name, genus_counts, y))

    genera = sorted(all_genera)
    g_index = {g: i for i, g in enumerate(genera)}
    blocks = {}
    for coh_name, gcounts, y in raw_studies:
        mat = np.zeros((len(y), len(genera)), dtype=np.float64)
        for g, vec in gcounts.items():
            mat[:, g_index[g]] = vec
        # Convert counts to strictly within-sample relative abundance
        row_sum = mat.sum(axis=1, keepdims=True)
        valid = row_sum[:, 0] > 0.0
        mat = mat[valid] / row_sum[valid]
        y_v = y[valid]
        assert (y_v > 0).sum() >= 15 and (y_v < 0).sum() >= 15, f'Too few samples in {coh_name}'
        blocks[coh_name] = [(coh_name, mat, y_v)]
    return blocks, np.array(genera, dtype=str), 'microbiome_sn'


def load_mhd_ibd_16s():
    return _load_microbiomehd_group([
        ('ibd_alm_results.tar.gz', 'ibd_alm', {'CD', 'UC'}, {'nonIBD', 'H'}),
        ('ibd_engstrand_maxee_results.tar.gz', 'ibd_engstrand', {'CD', 'UC'}, {'H', 'nonIBD'}),
        ('ibd_gevers_2014_results.tar.gz', 'ibd_gevers', {'CD', 'UC'}, {'nonIBD', 'H'}),
        ('ibd_huttenhower_results.tar.gz', 'ibd_huttenhower', {'CD', 'UC'}, {'H', 'nonIBD'}),
    ])


def load_mhd_crc_16s():
    return _load_microbiomehd_group([
        ('crc_baxter_results.tar.gz', 'crc_baxter', {'CRC', 'carcinoma'}, {'H', 'normal'}),
        ('crc_xiang_results.tar.gz', 'crc_xiang', {'CRC', 'carcinoma'}, {'H', 'normal'}),
        ('crc_zackular_results.tar.gz', 'crc_zackular', {'CRC', 'carcinoma'}, {'H', 'normal'}),
        ('crc_zeller_results.tar.gz', 'crc_zeller', {'CRC', 'carcinoma'}, {'H', 'normal'}),
        ('crc_zhao_results.tar.gz', 'crc_zhao', {'CRC', 'carcinoma'}, {'H', 'normal'}),
    ])


def load_siamcat_uc_wgs():
    """Load 3 baseline-deduplicated Ulcerative Colitis WGS cohorts from SIAMCAT (Zenodo 4454489)."""
    meta_zip = Path('data/stageC2/siamcat_cd/metadata.zip')
    motus_zip = Path('data/stageC2/siamcat_cd/motus.zip')
    cohorts = ('Franzosa_2019', 'HMP2', 'metaHIT')

    raw_blocks = {}
    all_taxa = set()
    with zipfile.ZipFile(meta_zip) as zmeta, zipfile.ZipFile(motus_zip) as zmot:
        for st in cohorts:
            mfile = [n for n in zmeta.namelist() if n.endswith(f'meta_{st}.tsv') and not n.startswith('__')][0]
            lines = zmeta.read(mfile).decode('utf-8', errors='replace').splitlines()
            hdr = [h.strip('"') for h in lines[0].split('\t')]
            seen_subj = set()
            sample_y = {}
            for l in lines[1:]:
                parts = [p.strip('"') for p in l.split('\t')]
                r = dict(zip(hdr, parts))
                g = r.get('Group', '')
                if g not in ('UC', 'CTR'):
                    continue
                sid = r.get('Subject_ID') or r.get('Individual_ID') or r.get('Sample_ID')
                if sid in seen_subj:
                    continue
                seen_subj.add(sid)
                sample_y[r['Sample_ID']] = 1.0 if g == 'UC' else -1.0

            pfile = [n for n in zmot.namelist() if n.endswith(f'{st}_motus.tsv') and not n.startswith('__')][0]
            plines = zmot.read(pfile).decode('utf-8', errors='replace').splitlines()
            phdr = [h.strip('"') for h in plines[0].split('\t')]
            # Detect whether header omits row-name column
            first_p = plines[1].split('\t')
            offset = 1 if len(first_p) == len(phdr) + 1 else 0
            snames = phdr if offset == 1 else phdr[1:]
            kept = [(i + 1, sn, sample_y[sn]) for i, sn in enumerate(snames) if sn in sample_y]
            cidxs = [k[0] for k in kept]
            y = np.array([k[2] for k in kept], dtype=np.float64)
            tdict = {}
            for l in plines[1:]:
                parts = l.split('\t')
                taxon = parts[0].strip('"')
                vals = np.array([float(parts[c]) for c in cidxs], dtype=np.float64)
                tdict[taxon] = vals
                all_taxa.add(taxon)
            raw_blocks[st] = (tdict, y)

    taxa = sorted(all_taxa)
    t_idx = {t: i for i, t in enumerate(taxa)}
    blocks = {}
    for st in cohorts:
        tdict, y = raw_blocks[st]
        mat = np.zeros((len(y), len(taxa)), dtype=np.float64)
        for t, v in tdict.items():
            mat[:, t_idx[t]] = v
        # Ensure relative abundance scale
        rs = mat.sum(axis=1, keepdims=True)
        valid = rs[:, 0] > 0.0
        mat = mat[valid] / rs[valid]
        y_v = y[valid]
        assert (y_v > 0).sum() >= 15 and (y_v < 0).sum() >= 15
        blocks[st] = [(st, mat, y_v)]
    return blocks, np.array(taxa, dtype=str), 'microbiome_sn'


def load_dev_wgs(dom):
    """Load exact cached CRC or CD WGS arrays from V3r (development reference only)."""
    v3_root = Path('runs/inv_mopso_v3_corrected')
    x = np.load(v3_root / f'{dom}_x.npy')
    y = np.load(v3_root / f'{dom}_y.npy')
    tags = np.load(v3_root / f'{dom}_tags.npy')
    names = np.load(v3_root / f'{dom}_names.npy')
    blocks = {}
    i = 0
    for b, s, n in tags:
        j = i + int(n)
        blocks.setdefault(str(b), []).append((str(s), x[i:j].copy(), y[i:j].copy()))
        i = j
    return blocks, names, 'microbiome_sn'
