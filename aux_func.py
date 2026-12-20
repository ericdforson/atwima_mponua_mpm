"""
aux_func.py
===========
Configuration and shared helper functions for the negative-free prospectivity
evaluation of the Atwima Mponua District, Ghana (one-class, PU, presence-background
and unsupervised learners against random-forest and decision-tree benchmarks).

Every setting used by the workflow is declared here with the value used for the
published run. Any setting can be overridden from the ``.env`` file in the working
directory by writing ``NAME=value`` with the same NAME as below. Lists, numbers,
dictionaries and None are read as Python literals (for example
``OCSVM_NU=[0.05, 0.1, 0.2]`` or ``LOW_QUERY=None``). ``PREDICTORS`` may be given
as a comma-separated list of layer names, each read from ``<name>.tif``.

This module also holds the evaluation helpers that do not depend on the study
data: area percentiles, the continuous Boyce index, the spatial block bootstrap,
bootstrap p values and the summary of one model.
"""

from __future__ import annotations
import ast
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

if not Path(".env").exists():
    raise FileNotFoundError("Missing .env file in the current directory. Copy .env.example to .env "
                            "and edit the paths before importing the workflow.")
try:
    from dotenv import dotenv_values
    _ENV = {k: v for k, v in dotenv_values(".env").items() if v is not None}
except ImportError as exc:                                   # pragma: no cover
    raise ImportError("python-dotenv is required (pip install python-dotenv).") from exc


def _parse(value: str):
    """Read a .env value as a Python literal where possible, otherwise as text."""
    v = value.strip()
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def _setting(name, default):
    return _parse(_ENV[name]) if name in _ENV else default


# =============================================================================
# 1. Paths and point sets
# =============================================================================
AREA_NAME  = _setting("AREA_NAME", "Atwima Mponua District")
AREA_SLUG  = _setting("AREA_SLUG", "atwima_mponua")
RASTER_DIR = _setting("RASTER_DIR", "./data/Rasters/")         # folder holding the 16 predictor GeoTIFFs

# Sixteen layers (6 Landsat, 10 airborne geophysics), {name: file}. The first file defines the reference grid.
_DEFAULT_PREDICTORS = {
    "RMI_negRTE":     "RMI_negRTE.tif",
    # remote sensing
    "B4_B3":          "B4_B3.tif",
    "B4_B7":          "B4_B7.tif",
    "B6_B2":          "B6_B2.tif",
    "B6_B7":          "B6_B7.tif",
    "FeO_Cr1":        "FeO_Cr1.tif",
    "OH_Cr1":         "OH_Cr1.tif",
    # geophysics
    "RMI_negRTE_1VD": "RMI_negRTE_1VD.tif",
    "RMI_negRTE_LD":  "RMI_negRTE_LD.tif",
    "K":              "K.tif",
    "K_Th":           "K_Th.tif",
    "Th":             "Th.tif",
    "RMI_AS":         "RMI_AS.tif",
    "RMI_negRTE_TD":  "RMI_negRTE_TD.tif",
    "U_Th":           "U_Th.tif",
    "U":              "U.tif",
}
if "PREDICTORS" in _ENV:
    _p = _parse(_ENV["PREDICTORS"])
    PREDICTORS = _p if isinstance(_p, dict) else {n.strip(): n.strip() + ".tif"
                                                  for n in str(_ENV["PREDICTORS"]).split(",") if n.strip()}
else:
    PREDICTORS = _DEFAULT_PREDICTORS
RESAMPLE_FACTOR = _setting("RESAMPLE_FACTOR", 1)

GEOCHEM_FILE   = _setting("GEOCHEM_FILE", "./data/New_Known_Occurrences/merged_au_non_au_occ.shp")
POSITIVE_QUERY = _setting("POSITIVE_QUERY", "Target == 1")    # gold occurrences
LOW_QUERY      = _setting("LOW_QUERY", None)                   # only if GEOCHEM_FILE holds measured low values
STERILE_FILE   = _setting("STERILE_FILE", GEOCHEM_FILE)
STERILE_QUERY  = _setting("STERILE_QUERY", "Target == 0")      # non-occurrence points, or None
NEG_LABEL      = _setting("NEG_LABEL", "Non-occurrence points")
LABEL_X        = _setting("LABEL_X", None)                     # coordinate columns, only for a CSV label file
LABEL_Y        = _setting("LABEL_Y", None)
LABEL_CRS      = _setting("LABEL_CRS", None)
BOUNDARY_FILE  = _setting("BOUNDARY_FILE", None)
BLOCK_SIZE_M   = _setting("BLOCK_SIZE_M", 5000)                # side of the square spatial blocks
NEG_BUFFER_M   = _setting("NEG_BUFFER_M", 500)
OUT_DIR        = _setting("OUT_DIR", "./outputs/")             # every table, raster and figure is written here
LINEAMENT_FILE = _setting("LINEAMENT_FILE", None)
LD_NAME        = _setting("LD_NAME", "RMI_negRTE_LD")          # lineament density layer
TARGET_MIN_AREA_KM2 = _setting("TARGET_MIN_AREA_KM2", 0.25)
NEAR_KNOWN_KM  = _setting("NEAR_KNOWN_KM", 2.0)
LEAD_MODELS    = _setting("LEAD_MODELS", ["OC-SVM", "Bagging-PU", "MaxEnt", "Isolation Forest",
                                          "RF benchmark", "DT benchmark"])
BASELINE       = _setting("BASELINE", "RF benchmark")
HOST_UNITS     = _setting("HOST_UNITS", None)                  # None = the two units with most occurrences

# Benchmark settings
DT_PARAMS      = _setting("DT_PARAMS", dict(max_depth=5, min_samples_leaf=3))

# =============================================================================
# 2. Geology and host domains for the transfer test
# =============================================================================
GEOLOGY_DIR    = _setting("GEOLOGY_DIR", "./data/Geology/")
GEOLOGY_FILE   = _setting("GEOLOGY_FILE", os.path.join(GEOLOGY_DIR, "Geology_Atwima_Mponua_District.shp"))
GEOLOGY_FIELD  = _setting("GEOLOGY_FIELD", "GEO_SYMBOL")       # unit codes, e.g. bsa, bmf
GEOLOGY_LABELS = _setting("GEOLOGY_LABELS", {
    "bsa":   "Argillitic/pelitic sediment (bsa)",
    "gsb":   "Biotite granitoid (gsb)",
    "bsv":   "Volcaniclastic sediment (bsv)",
    "bvm":   "Basaltic flow/subvolcanic rock (bvm)",
    "bmf":   "Metamorphosed sediment/volcano-sediment (bmf)",
    "gvbm":  "Biotite granitoid, mostly granodioritic (gvbm)",
    "bsw":   "Wacke sediment (bsw)",
    "gvhr":  "Hornblende-biotite granodiorite (gvhr)",
    "gvh":   "Hornblende-biotite granitoid (gvh)",
    "bvf":   "Dacitic to rhyolitic flow/subvolcanic rock (bvf)",
    "msd":   "Mafic dyke, dolerite (msd)",
    "bma":   "Amphibolite (bma)",
    "tcq":   "Detrital sandstone and conglomerate (tcq)",
    "gvg":   "Gabbro, norite (gvg)",
    "gsbkp": "Biotite granite, K-feldspar porphyritic (gsbkp)",
})
TERRANE_FILE   = _setting("TERRANE_FILE", GEOLOGY_FILE)        # domains are read from the geology polygons
TERRANE_FIELD  = _setting("TERRANE_FIELD", "TECTONIC_D")       # field naming the domain of each polygon
TERRANE_MERGE_PREFIXES = _setting("TERRANE_MERGE_PREFIXES",
                                  {"Sedimentary": "Sedimentary basin", "Plutonic": "Plutonic suite"})
TERRANE_UNITS  = _setting("TERRANE_UNITS", {})                 # alternative: {"domain": ["unit codes"]}
TERRANE_SPLIT_X = _setting("TERRANE_SPLIT_X", None)            # alternative: easting of a dividing line
TERRANE_SPLIT_NAMES = _setting("TERRANE_SPLIT_NAMES", ("West", "East"))
MIN_OCC_PER_TERRANE = _setting("MIN_OCC_PER_TERRANE", 10)
TRANSFER_MAP_MODELS = _setting("TRANSFER_MAP_MODELS", ["Bagging-PU", "MaxEnt", "RF benchmark"])

# =============================================================================
# 3. Modelling settings
# =============================================================================
N_FOLDS        = _setting("N_FOLDS", 5)            # outer spatial folds
N_INNER        = _setting("N_INNER", 3)            # inner spatial folds for tuning OC-SVM and MaxEnt
N_BG_TRAIN     = _setting("N_BG_TRAIN", 20000)     # training background (PU, MaxEnt, unsupervised)
N_BG_EVAL      = _setting("N_BG_EVAL", 20000)      # evaluation background (ranking reference only)
OCSVM_NU       = _setting("OCSVM_NU", [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
OCSVM_GAMMA    = _setting("OCSVM_GAMMA", [0.03, 0.1, 0.3, 1.0, 3.0, 10.0])   # gamma = value / number of layers
OCSVM_PCA_VAR  = _setting("OCSVM_PCA_VAR", None)
GMM_MAX_COMPONENTS = _setting("GMM_MAX_COMPONENTS", 3)
PU_BAGS        = _setting("PU_BAGS", 200)
EN_UNLABELED   = _setting("EN_UNLABELED", 5000)
MAXENT_BG      = _setting("MAXENT_BG", 10000)
MAXENT_BETA    = _setting("MAXENT_BETA", [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
MAXENT_FEATURES = _setting("MAXENT_FEATURES", ["linear", "quadratic", "hinge"])
N_BOOT         = _setting("N_BOOT", 2000)          # block-bootstrap replicates
CLASS_BREAKS   = _setting("CLASS_BREAKS", [0.60, 0.80, 0.90, 0.95])   # VL, L, M, H, VH = 60/20/10/5/5 % of area
AGREE_TOP      = _setting("AGREE_TOP", 0.90)
PI_BG          = _setting("PI_BG", 5000)
PI_REPEATS     = _setting("PI_REPEATS", 10)
CHUNK          = _setting("CHUNK", 250000)         # cells per prediction chunk
CMAP           = _setting("CMAP", "Spectral_r")
FIG_DPI        = _setting("FIG_DPI", 600)
RANDOM_STATE   = _setting("RANDOM_STATE", 42)

# Targets
TARGET_MAP     = _setting("TARGET_MAP", "Consensus")
TARGET_MIN_PCT = _setting("TARGET_MIN_PCT", 0.90)
HIGH_LD_PCT    = _setting("HIGH_LD_PCT", 0.75)
LINEAMENT_BUFFER_M = _setting("LINEAMENT_BUFFER_M", 250)
BLOCK_SENS_FACTORS = _setting("BLOCK_SENS_FACTORS", [0.5, 2.0])
GEO_CMAP       = _setting("GEO_CMAP", "tab20")

_unknown = sorted(set(_ENV) - set(globals()))
if _unknown:
    print("WARNING: these .env entries match no setting and are ignored:", _unknown)


def check_inputs():
    """Print whether the rasters, the label file and the geology file are found."""
    print("Geology file found:", Path(GEOLOGY_FILE).exists() if GEOLOGY_FILE else "not set")
    if GEOLOGY_FILE and not Path(GEOLOGY_FILE).exists():
        print("  Shapefiles in GEOLOGY_DIR:", sorted(p.name for p in Path(GEOLOGY_DIR).glob("*.shp")))
    print("Label file found:  ", Path(GEOCHEM_FILE).exists())
    missing = [f for f in PREDICTORS.values() if not (Path(RASTER_DIR) / f).exists()]
    print("Predictor rasters found:", len(PREDICTORS) - len(missing), "of", len(PREDICTORS),
          "| missing:", missing if missing else "none")
    return not missing and Path(GEOCHEM_FILE).exists()


def display(obj):
    """Print a table (stands in for the notebook display function)."""
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        with pd.option_context("display.max_rows", 60, "display.max_columns", 40, "display.width", 200):
            print(obj.to_string() if len(obj) <= 60 else obj)
    else:
        print(obj)


# =============================================================================
# 4. Evaluation helpers that do not depend on the study data
# =============================================================================
def percentile_vs(s_pts, s_ref_sorted):
    """Area percentile of each score against a sorted reference sample (mid-rank for ties)."""
    lo = np.searchsorted(s_ref_sorted, s_pts, "left")
    hi = np.searchsorted(s_ref_sorted, s_pts, "right")
    return (lo + hi) / 2.0 / len(s_ref_sorted)


def boyce(p, width=0.1, step=0.01):
    """Continuous Boyce index (Hirzel et al. 2006) on percentiles. Expected frequency of a window is
    its width because area percentiles are uniform by construction."""
    lo = np.arange(0, 1 - width + 1e-9, step)
    ratio = np.array([np.mean((p >= a) & (p < a + width)) / width for a in lo])
    ok = np.isfinite(ratio)
    return spearmanr(lo[ok] + width / 2, ratio[ok])[0] if ok.sum() > 2 else np.nan


def block_boot(values, groups, func, n=N_BOOT, seed=RANDOM_STATE, return_dist=False):
    """Spatial block bootstrap: resample whole blocks with replacement and apply func."""
    r = np.random.default_rng(seed); ug = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    out = []
    for _ in range(n):
        pick = np.concatenate([idx_by[g] for g in r.choice(ug, size=len(ug), replace=True)])
        out.append(func(values[pick]))
    out = np.asarray(out)
    return out if return_dist else np.nanpercentile(out, [2.5, 97.5])


def boot_p(dist):
    """Two-sided bootstrap p-value for a mean difference of zero (percentile method)."""
    dist = dist[np.isfinite(dist)]
    return float(min(1.0, 2 * min(np.mean(dist <= 0), np.mean(dist >= 0))))


def summarise(p, groups):
    """Presence-background AUC with block-bootstrap interval, Boyce index and capture rates."""
    a = 1 - p
    ci = block_boot(p, groups, np.mean)
    return {"AUC (presence-bg)": p.mean(), "AUC 95% CI low": ci[0], "AUC 95% CI high": ci[1],
            "Boyce index": boyce(p), "Captured in top 5% area": np.mean(a <= 0.05),
            "Captured in top 10% area": np.mean(a <= 0.10), "Captured in top 20% area": np.mean(a <= 0.20),
            "Area for 80% capture": np.quantile(a, 0.80)}


def bh(p):
    """Benjamini and Hochberg adjusted p values."""
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


def holm(p):
    """Holm adjusted p values."""
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    a = np.maximum.accumulate(p[o] * (n - np.arange(n))); out = np.empty(n); out[o] = np.minimum(a, 1); return out
