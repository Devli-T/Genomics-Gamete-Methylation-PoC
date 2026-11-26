# Parental Gamete DNA Methylation — Proof-of-Concept Benchmark

Minimal, reproducible computational proof-of-concept evaluating cross-platform alignment and predictive modelling for preconception smoking–associated gamete DNA methylation and offspring cardiovascular health.

## Overview

No public dataset currently measures paternal sperm methylation, maternal first polar body (`PB1`) methylation, clinical smoking history, and longitudinal child blood pressure within the same family trios. This repository therefore separates **real public data checks** from a **semi-synthetic pipeline stress-test**:

1. **Cross-platform CpG-island alignment (100% real GEO data):** Aggregates maternal-origin single-embryo `scBS-seq` counts (`GSE133855`, `n = 10` parthenogenetic libraries) onto shared Illumina 450K autosomal `CpG Island ± 2 kb` windows (`GPL13534`, `25,737` regions).
2. **Sperm smoking classifier (100% real GEO data):** Evaluates strict in-fold 5-fold stratified CV Elastic Net classification (`GSE114753`, `N = 154` QC-passed sperm 450K arrays: `77` smokers vs. `77` controls) plus tissue-specificity contrast against cord-blood smoking probes.
3. **Horizontal trio pipeline testbed (`N = 300`, 10 seeds):** Tests a uniform `4 × 3` model matrix (`OLS`, `Elastic Net`, `MLP` across `M1` Clinical, `M2` +Paternal, `M3` +Maternal, and `M4` +Both gametes) under balanced `2 × 2` parental smoking using real sperm CGI profiles (`GSE114753`) and `GSE133855`-calibrated single-cell noise.

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
└── scripts/
    ├── fetch_and_prepare_geo.py   # Downloads GPL13534, GSE114753, GSE133855 & builds .npz caches
    └── run_benchmark.py           # Runs Experiments 1–3 & writes outputs/metrics.json + figures
```

## Public Data Sources

- **Paternal sperm 450K arrays:** NCBI GEO [`GSE114753`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114753) (Jenkins et al., 2017)
- **Maternal-origin `scBS-seq` proxy:** NCBI GEO [`GSE133855`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133855) (`PG_2C`–`PG_8C` parthenogenetic embryos; Leng et al., 2019)
- **Array manifest (`hg19`):** NCBI GEO [`GPL13534`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL13534)

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Download public GEO matrices and build preprocessed .npz caches (~3.5 GB raw files)
python scripts/fetch_and_prepare_geo.py --data-dir ./data

# 2. Run real-data validation + N=300 4x3 trio stress-test
python scripts/run_benchmark.py --data-dir ./data --out-dir ./outputs
```

## Outputs Summary

`run_benchmark.py` writes `outputs/metrics.json` and figures in `outputs/figures/`:

| Figure | Experiment | Key Observed Result |
| :--- | :--- | :--- |
| `fig1_coverage_only.png` | Real GEO CGI coverage rescue | Maternal `>=5x` coverage: `21.6% -> 94.4%` (`n = 10` PG libraries) |
| `fig2_sperm_smoking_roc.png` | Real sperm smoking CV | Out-of-fold `ROC AUC = 0.849` (`N = 154` real sperm) |
| `fig3_trio_mvp_benchmark.png` | Semi-synthetic `4 × 3` MVP | `M4 Elastic Net R² = 0.087` (`RMSE 9.65 mmHg`) vs. `M1 OLS = 0.048` |
| `fig4_sperm_vs_blood_cpgs.png` | Real sperm tissue specificity | Fold-stable sperm CpGs (`5/5` folds, e.g. *OSMR*, *BCR*) vs. cord-blood loci (`p > 0.37`) |
