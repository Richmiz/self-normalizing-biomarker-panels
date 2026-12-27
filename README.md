# Self-normalizing biomarker panels

**Selecting self-normalizing biomarker panels across blood transcriptomic and gut microbiome studies**

Richmond Ampah-Mensah · Universitas Muhammadiyah Semarang

How well can a classifier score a new sample when only the selected features are available for centering? This repository compares eight ways to select 4–16 inputs for blood expression and gut microbiome profiles. The full-profile reference uses all eligible inputs. The four disease tasks are trained separately.

![Within-panel centering and multiobjective selection](figures/fig1_overview.png)

The diagram illustrates the prediction step. A common additive offset cancels under centering. A fixed pseudocount limits scale invariance for small microbial proportions. These experiments use previously processed profiles and do not validate a targeted laboratory assay.

## Study at a glance

| Evaluation | Design |
|---|---|
| Primary | 19 held-out cohorts, 3,531 samples, five paired seeds |
| Development | 12 shotgun metagenomic cohorts, analyzed separately |
| Synthetic | 80 signal datasets and 12 null datasets |
| Classifiers | Hinge ridge and logistic regression |
| Main outcome | Mean cohort AUROC after averaging seeds within each cohort |

Lasso had the highest mean AUROC among sparse methods with both classifiers. None of the 14 primary comparisons against Inv-MOPSO reached significance after Holm adjustment. The full-profile comparison had no prespecified equivalence margin.

Of 304 ulcerative colitis controls, 287 matched development controls. The primary analysis retains the 19 cohorts. A post hoc sensitivity analysis excludes the three ulcerative colitis cohorts. Training sets overlap across folds, and the results describe selection procedures rather than a single clinically validated panel.

## Quick start

Use Python 3.14 in a new virtual environment. The reference environment was Windows with Python 3.14.6. Run commands from the repository root with assertions enabled. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/study.py test
python scripts/demo.py 0
```

The demo runs one simulation without downloading data. Index 1 uses logistic regression. Indices 0–79 contain signal and 80–91 are null controls. For an interactive introduction open [Reproduce_Study.ipynb](notebooks/Reproduce_Study.ipynb) with a Jupyter kernel using the same environment.

## Source data

Read the source terms before downloading. The [input manifest](configs/sources.json) pins 17 files by record, size and SHA-256. Each record links to its authors and citation information.

| Input | Repository | Source license |
|---|---|---|
| Blood expression | [Syed et al.](https://doi.org/10.5281/zenodo.25142307) | CC BY 4.0 |
| MicrobiomeHD 16S | [Duvallet et al.](https://doi.org/10.5281/zenodo.840333) | CC BY-NC 4.0 |
| SIAMCAT metagenomes | [Wirbel et al.](https://doi.org/10.5281/zenodo.4454489) | CC BY 4.0 |
| Colorectal cancer metagenomes | [Pekel et al.](https://doi.org/10.5281/zenodo.20310630) | CC BY 4.0 |
| Immunotherapy RNA for the full-profile comparison | [Zenodo 7459023](https://doi.org/10.5281/zenodo.7459023) | CC BY 4.0 |

```bash
python scripts/prepare_data.py --download
python scripts/study.py prepare
```

The download is approximately 648 MB before processing. A verified file is reused. If a download fails, retry the command. To use existing files, place them at the manifest paths and run only the prepare stage. The preparation script checks the pinned metadata before reconstructing the colorectal cancer mapping. Two Feng records excluded by the original concordance review are identified by row position in this specific version. Both Thomas subcohorts remain in one holdout group.

## Reproduce the study

The following stages are computationally intensive. Run one command at a time and stop on errors. Leave the data, environment and study code unchanged during a run. The default is two worker processes. Set the STUDY_WORKERS environment variable before starting to change concurrency.

```bash
python scripts/study.py reference
python scripts/study.py reference-analysis
python scripts/study.py panel
python scripts/study.py panel-analysis
python scripts/study.py figures
```

- **Reference** reproduces the earlier full-profile analysis used in Figures 2 and 4. It uses 600 search evaluations and a maximum panel size of 32. The panel study needs the development inputs prepared by this pipeline. Its model fits do not depend on the reference results.
- **Panel** runs the primary, development and simulation tasks. Population methods use 180 distinct evaluations and 24 starting panels. The three population methods, lasso, stability selection, greedy search, signed ranking and balanced ranking share the same scoring constraint.
- **Analysis** checks stored predictions and computes the cohort-level summaries. Review the verification files and check that AUROC changes are zero. The reference analysis covers 148 jobs and 372 seeds. The panel analysis covers 154 jobs and 402 seeds.
- **Figures** regenerates Figures 2–4 in results/figures. Figure 1 is the supplied schematic. The original files in [figures](figures/) are never overwritten.

The panel analysis writes table1.csv, table2.csv and table3.csv under results/panel. Table 1 summarizes sample counts and eligible features. Table 2 includes the 16-cohort sensitivity analysis. Table 3 reports pooled signal comparisons. In filenames, v3r identifies the full-profile comparison and v4 the within-panel study.

## Recovery and privacy

Each study stores local input hashes, cached arrays, seed outputs and checksum receipts under runs/. Repeating a run command rechecks completed seeds and skips valid work. An unfinished seed may repeat. Preserve the run directory and investigate any hash mismatch. Never combine runs with different input or code hashes. Local checkpoints need persistent storage and an independent backup if the machine is temporary.

The original full-profile Braun logistic split required a longer solver iteration limit. Only for that convergence failure, after workers exit, preserve all completed outputs and run:

```bash
python inv_mopso/v3r_recover.py icb_full__Braun__logreg
python scripts/study.py reference
```

The retry keeps the same penalties, tolerance, seeds and search budget. Numerical differences can occur across environments.

Keep data/, runs/, results/ and supplementary/ private. They are ignored by Git. The source datasets, individual predictions, fitted models and derived tables are excluded from this code release.

## Citation and license

Use [CITATION.cff](CITATION.cff) for software attribution. The [MIT license](LICENSE) applies to the original software. Source data retain their own terms, including the noncommercial condition for MicrobiomeHD. The software license does not grant reuse rights for third-party material.

Contact: richmond.a.m@unimus.ac.id
