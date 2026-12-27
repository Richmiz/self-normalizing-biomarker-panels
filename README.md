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
