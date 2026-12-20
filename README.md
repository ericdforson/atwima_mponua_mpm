# Atwima Mponua MPM: evaluating learners that need no negative labels

Code for the manuscript *Evaluating prospectivity learners that need no negative labels, with
cluster-zone, anomaly-premise and host-domain transfer tests for Birimian gold in Ghana*
(Atwima Mponua District, Ghana).

Seven learners trained without negative labels (one-class SVM, Gaussian-mixture density,
Bagging-PU, Elkan and Noto PU classifier, MaxEnt, isolation forest, autoencoder) are compared
with random-forest and decision-tree benchmarks on shared spatial block folds, with paired
block-bootstrap tests and a non-inferiority criterion. Three diagnostics are added to the
whole-area AUC: a cluster-zone AUC, a model-free test of the anomaly premise and a transfer
gap between two gold-bearing host domains.

> **Data.** The airborne magnetic and radiometric grids are held by the **Ghana Geological
> Survey Authority** and the gold-occurrence database by **Adek Resources Limited**. They are
> **not** distributed here and can be requested from these organisations. Landsat 8 and 9
> surface reflectance is freely available from the USGS. This repository reproduces the
> **workflow**, and can generate a **synthetic** dataset for demonstration (see below).

## Files
- `aux_func.py`: every setting of the published run (read from `.env` where given) and the
  evaluation helpers that do not depend on the data (area percentiles, Boyce index, spatial
  block bootstrap, bootstrap p values, Benjamini and Hochberg and Holm corrections).
- `atwima_mpm.py`: the workflow, one function per stage (data loading, learner definitions,
  nested spatial cross-validation, maps, targets, robustness checks, cluster-zone AUC, anomaly
  premise, transfer), plus `reproduce_all()`, `check_against_paper()` and `make_synthetic()`.
- `figures.py`: every figure of the manuscript and supplementary material, and TIFF export.
- `make_synthetic_data.py`: writes a synthetic dataset with the same files and fields.
- `.env.example`: paths and settings to copy into `.env`.

## Install
```bash
pip install -r requirements.txt
```

## Configure
Copy `.env.example` to `.env` and edit the paths:
```bash
cp .env.example .env
```
A `.env` file **must** exist in the folder you run from. Any setting listed in `aux_func.py`
can be overridden there as `NAME=value`.

Expected inputs:

| Input | Default path | Content |
|---|---|---|
| Evidential layers | `data/Rasters/<name>.tif` | 16 GeoTIFFs on one grid (projected CRS), names as in `PREDICTORS` |
| Labels | `data/New_Known_Occurrences/merged_au_non_au_occ.shp` | points with `Target` = 1 (occurrence) or 0 (non-occurrence) |
| Geology | `data/Geology/Geology_Atwima_Mponua_District.shp` | polygons with `GEO_SYMBOL` (unit code) and `TECTONIC_D` (tectonic domain) |

## Reproduce the published results
```python
import atwima_mpm as mpm
mpm.reproduce_all()            # all stages, tables, rasters and figures, then the check below
```
or from the command line:
```bash
python atwima_mpm.py           # add --no-figures for tables and rasters only
```
`reproduce_all()` ends with `check_against_paper()`, which compares the output tables with the
values reported in the manuscript (presence-background AUC of every model, cluster-zone AUC,
transfer gaps and the number of targets) and marks each as `OK` or `REVIEW`. All random
operations use one fixed seed (`RANDOM_STATE=42`). Runtime grows with the number of grid cells
and with `N_BOOT`. No GPU is needed.

## Demonstration without the proprietary data
```bash
python make_synthetic_data.py          # writes data/Rasters, data/Geology, data/New_Known_Occurrences
cp .env.example .env
python atwima_mpm.py
```
**The synthetic data are randomly generated and are NOT representative of the study data.**
They reproduce the pipeline, not the results, so `check_against_paper()` reports `REVIEW` rows.
For a quick test set `N_BOOT=300` and `FIG_DPI=120` in `.env` (about 30 minutes on two cores).

## Stages
| Stage | Function(s) | Output |
|---|---|---|
| 0 to 1 | `stage_0_2_setup` to `stage_1_3_...` | layers, labels, background samples, spatial folds |
| 3 | `stage_3_1_spatial_cross_validation` to `stage_3_3b_...` | nested spatial CV and paired tests |
| 4 | `stage_4_1_...` to `stage_4_7h_...` | maps, classes, importance, MESS, geology of prospective ground |
| 5 | `stage_5_1_...`, `stage_5_2_...` | exploration targets and tiers |
| 6 | `stage_6_1_...` to `stage_6_7_anomaly_premise` | block size, non-occurrence check, geology-only baseline, within-unit AUC, Landsat rerun, cluster-zone AUC, anomaly premise |
| 7 | `stage_7_1_...` to `stage_7_4_transfer_gap_by_family` | transfer between host domains and its diagnostics |
| 8 | `figures.make_figures()` | figures and TIFFs |
| 9 | `stage_9_1_...` to `stage_9_3_...` | package versions, run summary, list of outputs |

## Outputs and the manuscript
Everything is written to `OUT_DIR` (`tables/`, `rasters/`, `figures/`, `figures_tiff_submission/`).

| Manuscript | Output |
|---|---|
| Table 2 | `T3_performance_spatialCV.csv` |
| Table 3 | `T4_paired_vs_benchmarks.csv` |
| Table 4 | `T21_terrane_transfer.csv` |
| Table 5 | `T25_transfer_gap_differences.csv` |
| Table S2 | `T14_exploration_targets.csv` |
| Table S3 | `T22_transfer_paired_vs_benchmarks.csv` |
| Table S4 | `T23a_transfer_envelope_shift.csv` |
| Table S5 | `T23b_occurrence_signature_by_terrane.csv` |
| Table S6 | `T10_geology_vs_prospectivity.csv` |
| Table S7 | `T17_validation_held_out_negatives.csv` |
| Table S8 | `T26_geology_only_null.csv` |
| Table S9 | `T27_within_unit_AUC.csv` |
| Table S10 | `T2_nested_selected_hyperparameters.csv`, `T2a_...`, `T2b_...` |
| Table S11 | `T16_block_size_sensitivity.csv` |
| Table S12 | `T28_landsat_sensitivity.csv` |
| Table S13 | `T29_cluster_zone_AUC.csv` |
| Table S14 | agreement fraction, extrapolation share and host-unit columns of `T14_exploration_targets.csv` |
| Figs 3 to 9, S1 to S12 | `figures_tiff_submission/Fig_<number>.tif` |

Figs 1 (study area) and 2 (workflow) are not produced by the code.

## Licence and citation
MIT licence (see `LICENSE`). Please cite the article and the archived release (see
`CITATION.cff`).
