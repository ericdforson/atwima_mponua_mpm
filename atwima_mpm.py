"""
atwima_mpm.py
=============
Workflow for evaluating gold prospectivity learners that need no negative labels,
Atwima Mponua District, Ghana. Seven negative-free learners (one-class SVM,
Gaussian-mixture density, Bagging-PU, Elkan and Noto PU, MaxEnt, isolation forest,
autoencoder) are compared with random-forest and decision-tree benchmarks on shared
spatial block folds. The workflow adds a cluster-zone AUC, a model-free test of the
anomaly premise and a transfer gap between host-rock domains.

The code is the analysis behind the manuscript, arranged as one function per stage
with the same logic, settings and random seed. Stage functions share their results
as module-level variables, so they must run in the order listed in ANALYSIS_STAGES
(``reproduce_all`` does this). Settings are in aux_func.py and can be overridden in
the ``.env`` file.

Typical use
-----------
    import atwima_mpm as mpm
    mpm.reproduce_all()                 # every stage, all tables, rasters and figures
    mpm.reproduce_all(figures=False)    # tables and rasters only
    mpm.check_against_paper()           # compare the outputs with the published values

    # demonstration without the proprietary data
    mpm.make_synthetic("data")          # writes data/Rasters, data/Geology, data/New_Known_Occurrences

NOTE ON DATA: the airborne geophysical grids are held by the Ghana Geological Survey
Authority and the occurrence database by Adek Resources Limited. Neither is
distributed with this code. make_synthetic() writes a synthetic dataset with the same
files and fields so that every stage can be run. Synthetic results are NOT the
published results.
"""

from __future__ import annotations


import os, glob, json, time, warnings
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.features import rasterize
import geopandas as gpd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon, rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.svm import OneClassSVM
from sklearn.mixture import GaussianMixture
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score
try:
    import elapid
    HAVE_ELAPID = True
except ImportError:
    HAVE_ELAPID = False
    print("elapid not installed (pip install elapid). MaxEnt falls back to the "
          "infinitely weighted logistic regression formulation.")


from aux_func import *          # settings and data-independent helpers
from aux_func import bh, holm, display, check_inputs


# =============================================================================
# STAGE 2.1  MODEL DEFINITIONS
# What it does : defines the nine model classes and the search grids for tuning.
# Produces     : MODELS (name -> class and grid), BENCH (the two benchmarks), POS_ONLY (the seven negative-free models)
#                and LABEL_MODELS (the five negative-free models that use the occurrences).
# =============================================================================
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

class OCSVM:
    way, uses_labels = "1. One-class", True
    def __init__(self, nu=0.2, gamma_mult=1.0):
        self.nu, self.gamma_mult = nu, gamma_mult
    def fit(self, Xp, Xbg, ctx=None):
        self.pca = PCA(n_components=OCSVM_PCA_VAR, random_state=RANDOM_STATE).fit(Xbg) if OCSVM_PCA_VAR else None
        Z = self.pca.transform(Xp) if self.pca else Xp
        self.m = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma_mult / Z.shape[1]).fit(Z)
        return self
    def score(self, X):
        return self.m.decision_function(self.pca.transform(X) if self.pca else X)

class GMMDensity:
    way, uses_labels = "1. One-class", True
    def fit(self, Xp, Xbg, ctx=None):
        best = None
        for k in range(1, min(GMM_MAX_COMPONENTS, max(1, len(Xp) // 15)) + 1):
            g = GaussianMixture(k, covariance_type="diag", reg_covar=1e-2, n_init=3,
                                random_state=RANDOM_STATE).fit(Xp)
            if best is None or g.bic(Xp) < best.bic(Xp):
                best = g
        self.m = best
        return self
    def score(self, X):
        return self.m.score_samples(X)

class BaggingPU:
    """Mordelet and Vert style bagging. Each bag trains a tree on all positives versus an equal-sized
    random draw of unlabeled cells. The score is the mean positive-class probability over bags."""
    way, uses_labels = "2. PU learning", True
    def fit(self, Xp, Xbg, ctx=None):
        r = np.random.default_rng(RANDOM_STATE)
        self.trees = []
        for t in range(PU_BAGS):
            u = Xbg[r.choice(len(Xbg), size=len(Xp), replace=True)]
            p = Xp[r.choice(len(Xp), size=len(Xp), replace=True)]
            tree = DecisionTreeClassifier(max_features="sqrt", min_samples_leaf=2,
                                          random_state=int(r.integers(1e9)))
            self.trees.append(tree.fit(np.r_[p, u], np.r_[np.ones(len(p)), np.zeros(len(u))]))
        return self
    def score(self, X):
        return np.mean([t.predict_proba(X)[:, 1] for t in self.trees], axis=0)

class ElkanNotoRF:
    """Elkan and Noto (2008). g(x)=P(labelled|x) from a random forest of positives versus unlabeled cells,
    Platt-calibrated on out-of-bag scores. c = mean g over positives (out-of-bag). P(y=1|x) = g(x)/c."""
    way, uses_labels = "2. PU learning", True
    def fit(self, Xp, Xbg, ctx=None):
        r = np.random.default_rng(RANDOM_STATE)
        U = Xbg[r.choice(len(Xbg), size=min(EN_UNLABELED, len(Xbg)), replace=False)]
        X = np.r_[Xp, U]; s = np.r_[np.ones(len(Xp)), np.zeros(len(U))]
        self.rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, oob_score=True,
                                         n_jobs=-1, random_state=RANDOM_STATE).fit(X, s)
        oob = np.nan_to_num(self.rf.oob_decision_function_[:, 1], nan=0.0)
        self.cal = LogisticRegression(C=1e6).fit(oob.reshape(-1, 1), s)
        g_oob = self.cal.predict_proba(oob.reshape(-1, 1))[:, 1]
        self.c = float(np.clip(g_oob[s == 1].mean(), 1e-6, 1.0))
        self.n_p, self.n_u = len(Xp), len(U)
        self.prior_area = self.n_p * (1 - self.c) / (self.c * self.n_u)   # deposit-like share of area
        return self
    def score(self, X):
        g = self.cal.predict_proba(self.rf.predict_proba(X)[:, 1].reshape(-1, 1))[:, 1]
        return np.clip(g / self.c, 0, 1)

class MaxEnt:
    way, uses_labels = "3. Presence-background", True
    def __init__(self, beta=1.0):
        self.beta = beta
    def fit(self, Xp, Xbg, ctx=None):
        r = np.random.default_rng(RANDOM_STATE)
        Bk = Xbg[r.choice(len(Xbg), size=min(MAXENT_BG, len(Xbg)), replace=False)]
        X = np.r_[Xp, Bk]; y = np.r_[np.ones(len(Xp)), np.zeros(len(Bk))]
        if HAVE_ELAPID:
            self.m = elapid.MaxentModel(feature_types=MAXENT_FEATURES, beta_multiplier=self.beta,
                                        n_cpus=max(1, (os.cpu_count() or 2) - 1),
                                        random_state=RANDOM_STATE).fit(X, y)
        else:   # IWLR equivalent (Fithian and Hastie 2013): linear + quadratic terms, heavy background weight
            self.lo, self.hi = X.min(0), X.max(0)
            self.m = LogisticRegression(penalty="l1", C=1.0 / self.beta, solver="liblinear", max_iter=2000)
            self.m.fit(self._f(X), y, sample_weight=np.r_[np.ones(len(Xp)), np.full(len(Bk), 100.0)])
        return self
    def _f(self, X):
        X = np.clip(X, self.lo, self.hi)
        return np.c_[X, X ** 2]
    def score(self, X):
        if HAVE_ELAPID:
            return np.asarray(self.m.predict(X)).ravel()
        return self.m.decision_function(self._f(X))

class IForest:
    way, uses_labels = "4. Unsupervised", False
    def fit(self, Xp, Xbg, ctx=None):
        self.m = IsolationForest(n_estimators=300, max_samples=256, n_jobs=-1,
                                 random_state=RANDOM_STATE).fit(Xbg)
        return self
    def score(self, X):
        return -self.m.score_samples(X)          # higher = more anomalous

class AutoEncoder:
    way, uses_labels = "4. Unsupervised", False
    def fit(self, Xp, Xbg, ctx=None):
        b = Xbg.shape[1]; z = max(2, b // 3); hdim = max(4, 2 * b)
        self.m = MLPRegressor(hidden_layer_sizes=(hdim, z, hdim), activation="tanh", alpha=1e-4,
                              max_iter=400, early_stopping=True, random_state=RANDOM_STATE).fit(Xbg, Xbg)
        return self
    def score(self, X):
        return np.mean((self.m.predict(X) - X) ** 2, axis=1)   # higher = poorly reconstructed

def _bench_negatives(Xp, Xbg, ctx):
    """Training-fold non-occurrence points when available, otherwise random cells farther than NEG_BUFFER_M
    from any training occurrence (one per occurrence)."""
    if ctx.get("Xneg") is not None:
        return ctx["Xneg"]
    if ctx.get("Xn") is not None and len(ctx["Xn"]) >= 5:
        return ctx["Xn"]
    d, _ = cKDTree(ctx["pos_xy"]).query(bg_train_xy)
    far = np.flatnonzero(d * M_PER_UNIT > NEG_BUFFER_M)
    r = np.random.default_rng(RANDOM_STATE)
    return Xbg[r.choice(far, size=min(len(Xp), len(far)), replace=False)]

class RFBenchmark:
    """Conventional supervised RF on occurrences versus the non-occurrence points."""
    way, uses_labels = "Benchmark", True
    def fit(self, Xp, Xbg, ctx):
        Xneg = _bench_negatives(Xp, Xbg, ctx)
        self.m = RandomForestClassifier(n_estimators=500, min_samples_leaf=1, n_jobs=-1,
                                        random_state=RANDOM_STATE)
        self.m.fit(np.r_[Xp, Xneg], np.r_[np.ones(len(Xp)), np.zeros(len(Xneg))])
        return self
    def score(self, X):
        return self.m.predict_proba(X)[:, 1]

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

class _TreeBenchmark:
    """Supervised benchmark on occurrences versus the non-occurrence points of the training folds."""
    way, uses_labels = "Benchmark", True
    def fit(self, Xp, Xbg, ctx):
        Xneg = _bench_negatives(Xp, Xbg, ctx)
        self.m = self._make().fit(np.r_[Xp, Xneg], np.r_[np.ones(len(Xp)), np.zeros(len(Xneg))])
        return self
    def score(self, X):
        return self.m.predict_proba(X)[:, 1]

class DTBenchmark(_TreeBenchmark):
    def _make(self):
        return DecisionTreeClassifier(random_state=RANDOM_STATE, **DT_PARAMS)

MODELS = {   # name: (class, hyper-parameter grid or None)
    "OC-SVM":        (OCSVM, [{"nu": n, "gamma_mult": g} for n in OCSVM_NU for g in OCSVM_GAMMA]),
    "GMM density":   (GMMDensity, None),
    "Bagging-PU":    (BaggingPU, None),
    "Elkan-Noto RF": (ElkanNotoRF, None),
    "MaxEnt":        (MaxEnt, [{"beta": b} for b in MAXENT_BETA]),
    "Isolation Forest": (IForest, None),
    "Autoencoder":   (AutoEncoder, None),
    "DT benchmark":  (DTBenchmark, None),
    "RF benchmark":  (RFBenchmark, None),
}
LABEL_MODELS = [n for n, (c, _) in MODELS.items() if c.uses_labels and c.way != "Benchmark"]
BENCH        = [n for n, (c, _) in MODELS.items() if c.way == "Benchmark"]
POS_ONLY     = [n for n in MODELS if n not in BENCH]          # the seven negative-free models
assert BASELINE in BENCH


# =============================================================================
# STAGE 2.2  EVALUATION TOOLS THAT USE THE STUDY DATA
# What it does : tune (inner spatial cross-validation used to choose model settings) and cv_eval (spatial
#                cross-validation of a subset of models and layers). percentile_vs, boyce, block_boot,
#                boot_p, summarise, bh and holm are in aux_func.py.
# =============================================================================
def tune(cls, grid, Xp_, g_, label, Xbg_=None, Xev_=None):
    """Inner spatial CV on the training occurrences only. Returns best params and the full table."""
    Xbg_ = Xbg if Xbg_ is None else Xbg_
    Xev_ = Xev if Xev_ is None else Xev_
    k = min(N_INNER, len(np.unique(g_)))
    inner = list(GroupKFold(n_splits=k).split(Xp_, groups=g_))
    rows = []
    for prm in grid:
        aucs = []
        for tr, te in inner:
            m = cls(**prm).fit(Xp_[tr], Xbg_)
            ref = np.sort(m.score(Xev_))
            aucs.append(percentile_vs(m.score(Xp_[te]), ref).mean())
        rows.append({**prm, "inner CV AUC": np.mean(aucs), "sd": np.std(aucs)})
    tab = pd.DataFrame(rows)
    best = grid[int(tab["inner CV AUC"].values.argmax())]
    return best, tab

def cv_eval(model_names, cols=None, fold_set=None, neg_override=None):
    """Spatial CV for a subset of models and predictor columns (same protocol as Stage 3).
    fold_set = (folds, g_pos, fold_neg) to use other blocks. neg_override(k, tr) returns scaled negatives
    (all columns) for the benchmarks in fold k. Returns OOF percentiles of occurrences, negatives
    and measured lows."""
    cols = np.arange(B) if cols is None else np.asarray(cols)
    fl, gp, fn, flo = fold_set if fold_set is not None else (folds, g_pos, fold_neg, fold_low)
    Xp_, Xbg_, Xev_ = Xp[:, cols], Xbg[:, cols], Xev[:, cols]
    Xn_ = Xn[:, cols] if N_NEG else Xn
    Xl_ = Xl[:, cols] if N_LOW else Xl
    o = {n: np.full(N_POS, np.nan) for n in model_names}
    on = {n: np.full(N_NEG, np.nan) for n in model_names}
    ol = {n: np.full(N_LOW, np.nan) for n in model_names}
    cache = {}
    for k, (tr, te) in enumerate(fl):
        te_neg = np.flatnonzero(fn == k) if N_NEG else np.array([], int)
        te_low = np.flatnonzero(flo == k) if N_LOW else np.array([], int)
        ctx = {"pos_xy": pos_xy[tr], "Xn": Xn_[fn != k] if N_NEG else None}
        if neg_override is not None:
            ctx["Xneg"] = neg_override(k, tr)[:, cols]
        for n in model_names:
            cls, grid = MODELS[n]
            if not cls.uses_labels:
                if n not in cache:
                    cache[n] = cls().fit(Xp_, Xbg_)
                m = cache[n]
            else:
                prm = tune(cls, grid, Xp_[tr], gp[tr], n, Xbg_, Xev_)[0] if grid else {}
                m = cls(**prm).fit(Xp_[tr], Xbg_, ctx)
            ref = np.sort(m.score(Xev_))
            o[n][te] = percentile_vs(m.score(Xp_[te]), ref)
            if len(te_neg):
                on[n][te_neg] = percentile_vs(m.score(Xn_[te_neg]), ref)
            if len(te_low):
                ol[n][te_low] = percentile_vs(m.score(Xl_[te_low]), ref)
    return o, on, ol


# =============================================================================
# STAGES
# =============================================================================

def stage_0_2_setup():
    """STAGE 0.2  PLOT STYLE, OUTPUT FOLDERS AND RANDOM GENERATOR
    What it does : creates OUT_DIR with its tables/, figures/ and rasters/ subfolders, and sets the random
                   seed and figure style.
    Produces     : the shared random generator `rng` and the output path `OUT`.
    """
    global OUT, T0, rng, sub
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 8, "figure.dpi": 110, "savefig.dpi": FIG_DPI,
        "axes.edgecolor": "black", "axes.linewidth": 0.8,
    })
    OUT = Path(OUT_DIR)
    for sub in ["figures", "tables", "rasters"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)
    T0 = time.time()
    print("Output folder:", OUT.resolve())


def stage_1_1_load_the_evidential_layers():
    """STAGE 1.1  LOAD THE EVIDENTIAL LAYERS
    What it does : reads every raster in PREDICTORS, aligns it to the reference grid and keeps cells where all layers
                   have data.
    Produces     : X_all (one row per valid cell, one column per layer), the grid geometry (transform, crs, H, W)
                   and the index of valid cells (flat_idx).
    Check        : the printed number of valid cells and the list of layer names.
    """
    global B, CELL_AREA_KM2, H, M_PER_UNIT, N_CELLS, W, X_all, _clean
    global bnd, cell_xy, cols_all, crs, desc, flat_idx, inside, lat0
    global load_stack, mask, names, rows_all, stack, transform
    def _clean(a, nodata):
        a = a.astype("float32")
        if nodata is not None and np.isfinite(nodata):
            a[a == nodata] = np.nan
        a[~np.isfinite(a)] = np.nan
        a[np.abs(a) > 1e29] = np.nan          # Geosoft and ArcGIS dummy values
        return a

    def load_stack(raster_dir, predictors, factor=1):
        if predictors is None:
            files = sorted(glob.glob(os.path.join(raster_dir, "*.tif")) +
                           glob.glob(os.path.join(raster_dir, "*.tiff")))
            names = [Path(f).stem for f in files]
        else:
            names = list(predictors.keys())
            files = [os.path.join(raster_dir, predictors[n]) for n in names]
        missing = [f for f in files if not os.path.exists(f)]
        if missing or not files:
            raise FileNotFoundError(f"Missing raster files: {missing or raster_dir}")
        with rasterio.open(files[0]) as ref:
            crs = ref.crs
            h, w = ref.height // factor, ref.width // factor
            transform = ref.transform * ref.transform.scale(ref.width / w, ref.height / h)
        arrs = []
        for f in files:
            with rasterio.open(f) as src:
                same = (src.crs == crs and src.width // factor == w and src.height // factor == h and
                        np.allclose(tuple(src.transform * src.transform.scale(src.width / w, src.height / h)),
                                    tuple(transform)))
                if same:
                    a = src.read(1, out_shape=(h, w),
                                 resampling=Resampling.average if factor > 1 else Resampling.nearest)
                    a = _clean(a, src.nodata)
                else:
                    srcarr = _clean(src.read(1), src.nodata)
                    a = np.full((h, w), np.nan, dtype="float32")
                    reproject(srcarr, a, src_transform=src.transform, src_crs=src.crs,
                              dst_transform=transform, dst_crs=crs, src_nodata=np.nan,
                              dst_nodata=np.nan, resampling=Resampling.bilinear)
                    print(f"  {Path(f).name}: resampled onto the reference grid")
            arrs.append(a)
        return names, np.stack(arrs), transform, crs

    names, stack, transform, crs = load_stack(RASTER_DIR, PREDICTORS, RESAMPLE_FACTOR)
    B, H, W = stack.shape
    mask = np.all(np.isfinite(stack), axis=0)

    if BOUNDARY_FILE:
        bnd = gpd.read_file(BOUNDARY_FILE).to_crs(crs)
        inside = rasterize([(g, 1) for g in bnd.geometry], out_shape=(H, W),
                           transform=transform, fill=0, dtype="uint8").astype(bool)
        mask &= inside

    if crs is None:
        raise ValueError("The rasters have no CRS. Assign one in ArcGIS or Oasis Montaj before running.")
    if crs.is_geographic:
        lat0 = transform.f + transform.e * H / 2
        M_PER_UNIT = 111320.0 * np.cos(np.deg2rad(lat0))
        print("WARNING: geographic CRS. Distances and areas use a flat-earth approximation. "
              "A projected CRS (e.g. EPSG:32630) is recommended.")
    else:
        M_PER_UNIT = 1.0
    CELL_AREA_KM2 = abs(transform.a * transform.e - transform.b * transform.d) * M_PER_UNIT ** 2 / 1e6

    flat_idx = np.flatnonzero(mask.ravel())          # sorted flat indices of valid cells
    X_all = stack.reshape(B, -1)[:, flat_idx].T.astype("float32")
    rows_all, cols_all = np.divmod(flat_idx, W)
    def cell_xy(r, c):
        return (transform.c + (c + 0.5) * transform.a + (r + 0.5) * transform.b,
                transform.f + (c + 0.5) * transform.d + (r + 0.5) * transform.e)
    N_CELLS = len(flat_idx)
    del stack

    print(f"{B} predictors: {names}")
    print(f"Grid {H} x {W}, CRS {crs.to_string()}, cell area {CELL_AREA_KM2*1e6:.1f} m2")
    print(f"Valid cells: {N_CELLS:,}  ({N_CELLS*CELL_AREA_KM2:.1f} km2)")
    desc = pd.DataFrame(X_all, columns=names).describe(percentiles=[.05, .5, .95]).T
    desc.to_csv(OUT / "tables" / "T0_predictor_summary.csv")
    display(desc.round(3))


def stage_1_2_load_the_points():
    """STAGE 1.2  LOAD THE POINTS
    What it does : reads the label file, splits it into occurrences and non-occurrence points, and maps each point to its
                   grid cell (duplicates in one cell are merged).
    Produces     : pos_ids (occurrence cells), neg_ids (non-occurrence cells), their coordinates pos_xy and neg_xy,
                   and the layer values Xp (occurrences) and Xn (non-occurrence points).
    """
    global N_LOW, N_NEG, N_POS, d_low_occ, geo_pts, low_ids, low_xy, neg_ids
    global neg_xy, points_to_cells, pos_ids, pos_xy, read_points, select
    def read_points(path):
        if str(path).lower().endswith(".csv"):
            df = pd.read_csv(path)
            g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[LABEL_X], df[LABEL_Y]),
                                 crs=LABEL_CRS)
        else:
            g = gpd.read_file(path)
        if g.crs is None:
            if LABEL_CRS is None:
                print("WARNING: label file has no CRS. Assuming the raster CRS.")
                g = g.set_crs(crs)
            else:
                g = g.set_crs(LABEL_CRS)
        return g.to_crs(crs)

    def select(g, query, what):
        if query is None:
            return g
        try:
            return g.query(query)
        except Exception as e:
            raise ValueError(f"{what} query '{query}' failed ({e}). Columns are {list(g.columns)}")

    def points_to_cells(g, label):
        x = g.geometry.x.values / 1.0
        y = g.geometry.y.values / 1.0
        r, c = rasterio.transform.rowcol(transform, x, y)
        r, c = np.asarray(r), np.asarray(c)
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        ok[ok] = mask[r[ok], c[ok]]
        if (~ok).sum():
            print(f"  {label}: {(~ok).sum()} of {len(ok)} points fall outside the valid raster area "
                  f"and are dropped. Check the label CRS if this number is large.")
        flat = np.unique(r[ok] * W + c[ok])
        if len(flat) < ok.sum():
            print(f"  {label}: {ok.sum() - len(flat)} points share a cell with another point (merged).")
        return np.searchsorted(flat_idx, flat)        # positions into X_all

    geo_pts = read_points(GEOCHEM_FILE)
    print(f"Geochemical sites in {Path(GEOCHEM_FILE).name}: {len(geo_pts)}")
    pos_ids = points_to_cells(select(geo_pts, POSITIVE_QUERY, "Positive"), "Gold occurrences")
    neg_ids = (points_to_cells(select(read_points(STERILE_FILE), STERILE_QUERY, "Non-occurrence"), NEG_LABEL)
               if STERILE_FILE and STERILE_QUERY else np.array([], dtype=int))
    neg_ids = np.setdiff1d(neg_ids, pos_ids)
    neg_ids = np.sort(np.random.default_rng(RANDOM_STATE).choice(neg_ids, size=min(len(neg_ids), len(pos_ids)), replace=False))
    low_ids = (points_to_cells(select(geo_pts, LOW_QUERY, "Measured low"), "Measured gold lows")
               if LOW_QUERY else np.array([], dtype=int))
    low_ids = np.setdiff1d(low_ids, pos_ids)          # a cell holding any occurrence counts as positive
    N_POS, N_NEG, N_LOW = len(pos_ids), len(neg_ids), len(low_ids)
    print(f"Gold-occurrence cells used: {N_POS}")
    print(f"{NEG_LABEL} (benchmark negatives and held-out validation): {N_NEG} cells")
    print(f"Measured-low cells (independent validation only): {N_LOW}")
    if N_POS < 15:
        raise ValueError("Fewer than 15 occurrence cells. One-class evaluation would be unreliable.")

    pos_xy = np.c_[cell_xy(rows_all[pos_ids], cols_all[pos_ids])]
    neg_xy = np.c_[cell_xy(rows_all[neg_ids], cols_all[neg_ids])] if N_NEG else np.empty((0, 2))
    low_xy = np.c_[cell_xy(rows_all[low_ids], cols_all[low_ids])] if N_LOW else np.empty((0, 2))
    d_low_occ = cKDTree(pos_xy).query(low_xy)[0] * M_PER_UNIT if N_LOW else np.array([])


def stage_1_3_background_scaling_and_spatial_blocks():
    """STAGE 1.3  BACKGROUND, SCALING AND SPATIAL BLOCKS
    What it does : draws the two background samples, standardises all layers and builds the five spatial folds.
    Produces     : Xbg, Xev (scaled background samples), the scaler S, the block id of every occurrence (g_pos) and
                   the list of folds. The fold map itself is drawn in Stage 8 (Fig. S1).
    Check        : the printed number of occurrence cells per fold (17, 13, 11, 12 and 10 in the published run).
    """
    global K, S, Xbg, Xev, Xl, Xn, Xp, _
    global bg_eval, bg_train, bg_train_xy, cand, fold_low, fold_neg, folds, g_low
    global g_neg, g_pos, make_folds, n_blocks, n_tr, perm, res, scaler
    global x0, y0
    cand = np.setdiff1d(np.arange(N_CELLS), np.r_[pos_ids, neg_ids, low_ids])
    perm = rng.permutation(cand)
    n_tr = min(N_BG_TRAIN, len(perm) // 2)
    bg_train = perm[:n_tr]
    bg_eval = perm[n_tr:n_tr + min(N_BG_EVAL, len(perm) - n_tr)]
    bg_train_xy = np.c_[cell_xy(rows_all[bg_train], cols_all[bg_train])]

    scaler = StandardScaler().fit(X_all[bg_train])
    S = lambda A: scaler.transform(A).astype("float32")
    Xp = S(X_all[pos_ids]); Xn = S(X_all[neg_ids]) if N_NEG else np.empty((0, B), "float32")
    Xbg = S(X_all[bg_train]); Xev = S(X_all[bg_eval])
    Xl = S(X_all[low_ids]) if N_LOW else np.empty((0, B), "float32")

    x0, y0 = cell_xy(rows_all.min(), cols_all.min())
    def make_folds(block_m):
        """Spatial folds from square blocks of side block_m. Negatives and measured lows follow the fold
        of their block, blocks without occurrences are assigned round-robin. Returns None if fewer than 3
        occupied blocks. Output: folds, block of each occurrence, negative and low, fold of each
        negative and low, number of occupied blocks."""
        b = block_m / M_PER_UNIT
        bid = lambda xy: (np.floor((xy[:, 0] - x0) / b).astype(int) * 100000 +
                          np.floor((xy[:, 1] - y0) / b).astype(int))
        gp = bid(pos_xy); gn = bid(neg_xy) if N_NEG else np.array([], dtype=int)
        gl = bid(low_xy) if N_LOW else np.array([], dtype=int)
        nb = len(np.unique(gp)); k = min(N_FOLDS, nb)
        if k < 3:
            return None
        fl = list(GroupKFold(n_splits=k).split(gp, groups=gp))
        b2f = {bb: i for i, (_, te) in enumerate(fl) for bb in np.unique(gp[te])}
        for i, bb in enumerate([bb for bb in np.unique(np.r_[gn, gl]) if bb not in b2f]):
            b2f[bb] = i % k
        fn = np.array([b2f[bb] for bb in gn], dtype=int)
        flo = np.array([b2f[bb] for bb in gl], dtype=int)
        return fl, gp, gn, fn, nb, gl, flo

    res = make_folds(BLOCK_SIZE_M)
    if res is None:
        raise ValueError("Fewer than 3 occupied blocks. Reduce BLOCK_SIZE_M.")
    folds, g_pos, g_neg, fold_neg, n_blocks, g_low, fold_low = res
    K = len(folds)
    if K < N_FOLDS:
        print(f"WARNING: only {n_blocks} occupied blocks, using {K} folds. Consider a smaller BLOCK_SIZE_M.")

    print(f"{n_blocks} occupied blocks of {BLOCK_SIZE_M/1000:.1f} km, {K} spatial folds")
    print("Held-out occurrences per fold:", [len(te) for _, te in folds])
    if N_NEG:
        print(f"Held-out {NEG_LABEL.lower()} per fold:", [int((fold_neg == k).sum()) for k in range(K)])
    if N_LOW:
        print("Held-out measured lows per fold:", [int((fold_low == k).sum()) for k in range(K)])

    # The original version of this cell drew a random sample of cells here for a plot. The draw is kept
    # (and its result discarded) so that every later random sample, and therefore every published number,
    # is reproduced exactly when the workflow is rerun.
    _ = rng.choice(N_CELLS, size=min(60000, N_CELLS), replace=False)


def stage_3_1_spatial_cross_validation():
    """STAGE 3.1  SPATIAL CROSS-VALIDATION
    What it does : trains and scores every model in each of the five spatial folds.
    Produces     : oof (held-out percentile of every occurrence for every model), oof_neg (the same for the non-occurrence
                   points), fold AUCs (T1) and the settings chosen in each fold (T2).
    Time         : the slowest cell of the core analysis (several minutes).
    """
    global _, chosen, cls, cons_ev, cons_low, cons_neg, cons_te, ctx
    global fold_rows, fold_tab, grid, k, m, n, oof, oof_low
    global oof_neg, p_te, prm, ref, s_ev, t, t_fold, te
    global te_low, te_neg, tr, unsup
    oof = {n: np.full(N_POS, np.nan) for n in list(MODELS) + ["Consensus"]}
    oof_neg = {n: np.full(N_NEG, np.nan) for n in oof}
    oof_low = {n: np.full(N_LOW, np.nan) for n in oof}
    fold_rows, chosen = [], []
    unsup = {}
    for n, (cls, grid) in MODELS.items():
        if not cls.uses_labels:
            t = time.time(); unsup[n] = cls().fit(Xp, Xbg)
            print(f"{n} fitted once ({time.time()-t:.1f}s)")

    for k, (tr, te) in enumerate(folds):
        t_fold = time.time()
        ctx = {"pos_xy": pos_xy[tr], "Xn": Xn[fold_neg != k] if N_NEG else None}
        te_neg = np.flatnonzero(fold_neg == k) if N_NEG else np.array([], int)
        te_low = np.flatnonzero(fold_low == k) if N_LOW else np.array([], int)
        cons_te, cons_ev, cons_neg, cons_low = [], [], [], []
        for n, (cls, grid) in MODELS.items():
            if not cls.uses_labels:
                m = unsup[n]
            else:
                prm = {}
                if grid:
                    prm, _ = tune(cls, grid, Xp[tr], g_pos[tr], n)
                    chosen.append({"fold": k + 1, "model": n, **prm})
                m = cls(**prm).fit(Xp[tr], Xbg, ctx)
            s_ev = m.score(Xev); ref = np.sort(s_ev)
            p_te = percentile_vs(m.score(Xp[te]), ref)
            oof[n][te] = p_te
            if len(te_neg):
                oof_neg[n][te_neg] = percentile_vs(m.score(Xn[te_neg]), ref)
            if len(te_low):
                oof_low[n][te_low] = percentile_vs(m.score(Xl[te_low]), ref)
            fold_rows.append({"fold": k + 1, "model": n, "n held out": len(te), "AUC": p_te.mean()})
            if n in LABEL_MODELS:
                cons_te.append(p_te); cons_ev.append(percentile_vs(s_ev, ref))
                if len(te_neg): cons_neg.append(oof_neg[n][te_neg])
                if len(te_low): cons_low.append(oof_low[n][te_low])
        ref = np.sort(np.mean(cons_ev, axis=0))
        oof["Consensus"][te] = percentile_vs(np.mean(cons_te, axis=0), ref)
        if len(te_neg):
            oof_neg["Consensus"][te_neg] = percentile_vs(np.mean(cons_neg, axis=0), ref)
        if len(te_low):
            oof_low["Consensus"][te_low] = percentile_vs(np.mean(cons_low, axis=0), ref)
        fold_rows.append({"fold": k + 1, "model": "Consensus", "n held out": len(te),
                          "AUC": oof["Consensus"][te].mean()})
        print(f"Fold {k+1}/{K} done in {time.time()-t_fold:.0f}s")

    fold_tab = pd.DataFrame(fold_rows)
    fold_tab.to_csv(OUT / "tables" / "T1_fold_AUC.csv", index=False)
    if chosen:
        pd.DataFrame(chosen).to_csv(OUT / "tables" / "T2_nested_selected_hyperparameters.csv", index=False)
        display(pd.DataFrame(chosen))
    pd.DataFrame(oof).assign(x=pos_xy[:, 0], y=pos_xy[:, 1], block=g_pos).to_csv(
        OUT / "tables" / "oof_occurrence_percentiles.csv", index=False)


def stage_3_2a_maxent_setting_sensitivity():
    """STAGE 3.2a  MAXENT SETTING SENSITIVITY
    What it does : repeats the inner spatial cross-validation of MaxEnt for every regularisation value beta.
    """
    global _, tab_me, tab_oc
    _, tab_me = tune(MaxEnt, MODELS["MaxEnt"][1], Xp, g_pos, "MaxEnt")
    _, tab_oc = tune(OCSVM, MODELS["OC-SVM"][1], Xp, g_pos, "OC-SVM")
    display(tab_me.round(4))
    display(tab_oc.pivot(index="nu", columns="gamma_mult", values="inner CV AUC").round(3))


def stage_3_2b_save_the_sensitivity_tables():
    """STAGE 3.2b  SAVE THE SENSITIVITY TABLES
    What it does : repeats the check for the one-class SVM (every nu and kernel width) and saves both tables.
    Produces     : T2a_MaxEnt_beta_sensitivity.csv and T2b_OCSVM_nu_gamma_sensitivity.csv.
    Hyper-parameter sensitivity on all occurrence cells (inner spatial CV, widened grids)
    """
    global _, oc_grid, tab_me, tab_oc
    _, tab_me = tune(MaxEnt, MODELS["MaxEnt"][1], Xp, g_pos, "MaxEnt")
    _, tab_oc = tune(OCSVM, MODELS["OC-SVM"][1], Xp, g_pos, "OC-SVM")
    oc_grid = tab_oc.pivot(index="nu", columns="gamma_mult", values="inner CV AUC")

    tab_me.to_csv(OUT / "tables" / "T2a_MaxEnt_beta_sensitivity.csv", index=False)
    oc_grid.to_csv(OUT / "tables" / "T2b_OCSVM_nu_gamma_sensitivity.csv")

    print("MaxEnt: inner spatial-CV AUC by regularisation multiplier (beta)")
    display(tab_me.round(4))
    print("OC-SVM: inner spatial-CV AUC by nu (rows) and kernel width multiplier (columns)")
    display(oc_grid.round(3))


def stage_3_3a_performance_table_and_paired_tests():
    """STAGE 3.3a  PERFORMANCE TABLE AND PAIRED TESTS
    What it does : summarises the held-out results of every model and compares each model with each benchmark.
    Produces     : perf and T3_performance_spatialCV.csv, T4_paired_vs_benchmarks.csv.
    """
    global base, bname, d, dist, n, p, paired, perf
    global prow, rows, way_of
    way_of = {n: MODELS[n][0].way for n in MODELS}; way_of["Consensus"] = "Consensus"
    rows = []
    for n, p in oof.items():
        d = {"Way": way_of[n], "Model": n, **summarise(p, g_pos)}
        if N_LOW:
            d["AUC vs measured lows"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_LOW)], np.r_[p, oof_low[n]])
        if N_NEG:
            d[f"AUC vs {NEG_LABEL.lower()}"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_NEG)], np.r_[p, oof_neg[n]])
        d["Fold AUC sd"] = fold_tab.query("model == @n")["AUC"].std()
        rows.append(d)
    perf = pd.DataFrame(rows)
    perf.to_csv(OUT / "tables" / "T3_performance_spatialCV.csv", index=False)

    prow = []
    for bname in BENCH:
        base = oof[bname]
        for n, p in oof.items():
            if n == bname:
                continue
            dist = block_boot(p - base, g_pos, np.mean, return_dist=True)
            prow.append({"Benchmark": bname, "Model": n, "AUC difference": (p - base).mean(),
                         "95% CI low": np.nanpercentile(dist, 2.5), "95% CI high": np.nanpercentile(dist, 97.5),
                         "Bootstrap p": boot_p(dist)})
    paired = pd.DataFrame(prow)
    paired.to_csv(OUT / "tables" / "T4_paired_vs_benchmarks.csv", index=False)
    display(perf.round(3))
    display(paired[paired.Benchmark == BASELINE].round(3))
    print(f"Full paired table (all {len(BENCH)} benchmarks) saved to T4. {len(prow)} comparisons in total, "
          f"so read individual p-values with care.")


def stage_3_3b_multiple_testing_correction():
    """STAGE 3.3b  MULTIPLE-TESTING CORRECTION
    What it does : defines bh and holm (Benjamini and Hochberg, and Holm corrections for multiple tests) and adds the
                   adjusted values to the paired comparisons (T4). Later stages reuse bh and holm.
    Multiplicity adjustment of the paired bootstrap p values across all comparisons in T4
    """
    global pmin
    pmin = 1.0 / N_BOOT                       # a bootstrap p of 0 is reported as below 1 / N_BOOT
    paired["BH q"] = bh(paired["Bootstrap p"].clip(lower=pmin))
    paired["Holm p"] = holm(paired["Bootstrap p"].clip(lower=pmin))
    paired.to_csv(OUT / "tables" / "T4_paired_vs_benchmarks.csv", index=False)
    display(paired.round(3))


def stage_3_4a_measured_lows():
    """STAGE 3.4a  WHERE DO MEASURED LOWS SIT? (optional, skipped when LOW_QUERY is None)
    """
    global bins, cat, lab, res, roc_auc_score, show_m
    if N_LOW:
        from sklearn.metrics import roc_auc_score
        show_m = ["Bagging-PU", "MaxEnt"] + BENCH + ["Consensus", "Isolation Forest"]

        # 1. Where do the measured lows sit in the area ranking? (0.5 = typical cell, 1 = top of the map)
        print("Mean area percentile (held out)")
        display(pd.DataFrame({n: {"Occurrences": np.mean(oof[n]),
                                  "Measured lows": np.nanmean(oof_low[n]),
                                  NEG_LABEL: np.nanmean(oof_neg[n])} for n in show_m}).T.round(3))

        # 2. Does discrimination improve for lows farther from any occurrence?
        bins = [0, 500, 1000, 2000, 5000, 1e9]
        lab = ["<0.5 km", "0.5-1 km", "1-2 km", "2-5 km", ">5 km"]
        cat = pd.cut(d_low_occ, bins, labels=lab, right=False)
        print("Measured-low cells per distance band:", pd.Series(cat).value_counts().reindex(lab).to_dict())
        res = {n: {b: roc_auc_score(np.r_[np.ones(N_POS), np.zeros((cat == b).sum())],
                                    np.r_[oof[n], oof_low[n][cat == b]])
                   for b in lab if (cat == b).sum() >= 10} for n in show_m}
        print("AUC vs measured lows, by distance of the low from the nearest occurrence")
        display(pd.DataFrame(res).round(3))
    else:
        print("Skipped: N_LOW is false.")


def stage_3_4b_measured_lows_summary():
    """STAGE 3.4b  SUMMARY OF MEASURED LOWS (optional, skipped when LOW_QUERY is None)
    """
    if N_LOW:
        pd.DataFrame({n: {"Occurrences": np.mean(oof[n]), "Measured lows": np.nanmean(oof_low[n]),
                          NEG_LABEL: np.nanmean(oof_neg[n])} for n in show_m}).T.to_csv(
            OUT / "tables" / "T3a_mean_area_percentile_by_point_set.csv")
        pd.DataFrame(res).to_csv(OUT / "tables" / "T3b_AUC_vs_measured_lows_by_distance.csv")
    else:
        print("Skipped: N_LOW is false.")


def stage_4_1_final_models_and_map_export():
    """STAGE 4.1  FINAL MODELS AND MAP EXPORT
    What it does : refits every model on all occurrences, predicts every cell, converts scores to area percentiles and
                   writes the GeoTIFFs to OUT/rasters.
    Produces     : final (fitted models), pct_full (percentile of every cell for every model), agree (agreement count)
                   and the helper functions to_grid and write_tif.
    """
    global agree, cls, ctx_all, final, grid, n, pct_full, predict_full
    global prm, s, slug, t, tab, to_grid, tune_tabs, write_tif
    def predict_full(m):
        out = np.empty(N_CELLS, dtype="float32")
        for i in range(0, N_CELLS, CHUNK):
            out[i:i + CHUNK] = m.score(S(X_all[i:i + CHUNK]))
        return out

    def to_grid(v):
        g = np.full(H * W, np.nan, dtype="float32"); g[flat_idx] = v
        return g.reshape(H, W)

    def write_tif(path, v):
        prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=crs,
                    transform=transform, nodata=np.nan, compress="deflate")
        with rasterio.open(path, "w", **prof) as dst:
            dst.write(to_grid(v), 1)

    final, pct_full, tune_tabs = {}, {}, {}
    ctx_all = {"pos_xy": pos_xy, "Xn": Xn if N_NEG else None}
    for n, (cls, grid) in MODELS.items():
        t = time.time(); prm = {}
        if grid:
            prm, tab = tune(cls, grid, Xp, g_pos, n)
            tune_tabs[n] = tab; tab.to_csv(OUT / "tables" / f"T5_sensitivity_{n.replace(' ', '_')}.csv", index=False)
        final[n] = unsup[n] if n in unsup else cls(**prm).fit(Xp, Xbg, ctx_all)
        s = predict_full(final[n])
        pct_full[n] = (rankdata(s, method="average") / N_CELLS).astype("float32")
        slug = n.replace(" ", "_").replace("-", "")
        write_tif(OUT / "rasters" / f"{AREA_SLUG}_{slug}_score.tif", s)
        write_tif(OUT / "rasters" / f"{AREA_SLUG}_{slug}_percentile.tif", pct_full[n])
        print(f"{n:17s} {json.dumps(prm):40s} mapped in {time.time()-t:.0f}s")

    pct_full["Consensus"] = (rankdata(np.mean([pct_full[n] for n in LABEL_MODELS], axis=0)) / N_CELLS).astype("float32")
    agree = np.sum([pct_full[n] >= AGREE_TOP for n in POS_ONLY], axis=0).astype("float32")
    write_tif(OUT / "rasters" / f"{AREA_SLUG}_Consensus_percentile.tif", pct_full["Consensus"])
    display(write_tif(OUT / "rasters" / f"{AREA_SLUG}_agreement_count_top{int(round((1-AGREE_TOP)*100))}pct.tif", agree))


def stage_4_2_map_extent_and_correlation_between_maps():
    """STAGE 4.2  MAP EXTENT AND CORRELATION BETWEEN MAPS
    What it does : stores the map extent (ext) and the list of maps (show), then computes the rank correlation between
                   every pair of maps.
    Produces     : T6_map_correlation_spearman.csv.
    """
    global corr, ext, show, sub
    ext = [transform.c, transform.c + transform.a * W, transform.f + transform.e * H, transform.f]
    show = list(MODELS) + ["Consensus"]

    sub = rng.choice(N_CELLS, size=min(50000, N_CELLS), replace=False)
    corr = pd.DataFrame({n: pct_full[n][sub] for n in show}).corr(method="spearman")
    corr.to_csv(OUT / "tables" / "T6_map_correlation_spearman.csv")


def stage_4_3_fixed_area_classes():
    """STAGE 4.3  FIXED-AREA CLASSES
    What it does : classifies every map into the five area classes and counts the occurrences in each.
    Produces     : T7_class_capture.csv.
    """
    global area_cls, c, classify, cls_tab, crow, edges, fit, ho
    global labels, n
    labels = ["Very low", "Low", "Moderate", "High", "Very high"]
    edges = [0] + list(CLASS_BREAKS) + [1.0000001]
    def classify(p):
        return np.digitize(p, edges[1:-1])
    area_cls = np.bincount(classify(pct_full["OC-SVM"]), minlength=5) * CELL_AREA_KM2
    crow = []
    for n in show:
        ho = np.bincount(classify(oof[n]), minlength=5)
        fit = np.bincount(classify(pct_full[n][pos_ids]), minlength=5)
        for c in range(5):
            crow.append({"Model": n, "Class": labels[c],
                         "Area share (%)": round((min(edges[c + 1], 1.0) - edges[c]) * 100, 1),
                         "Area (km2)": area_cls[c], "Held-out occurrences": ho[c],
                         "Held-out %": 100 * ho[c] / N_POS, "Fit occurrences": fit[c]})
    cls_tab = pd.DataFrame(crow)
    cls_tab.to_csv(OUT / "tables" / "T7_class_capture.csv", index=False)
    display(cls_tab.pivot(index="Model", columns="Class", values="Held-out %")[labels].round(1))


def stage_4_4_permutation_importance():
    """STAGE 4.4  PERMUTATION IMPORTANCE
    What it does : measures how much each model's AUC falls when each layer is shuffled.
    Produces     : imp and T8_permutation_importance.csv (drawn in Stage 8, Fig. S5).
    """
    global Xc, Xcomb, auc_of, base_auc, d, drops, ev_sub, imp
    global j, m, n, rpt
    ev_sub = Xev[rng.choice(len(Xev), size=min(PI_BG, len(Xev)), replace=False)]
    Xcomb = np.r_[Xp, ev_sub]
    def auc_of(m, Xc):
        s = m.score(Xc); return percentile_vs(s[:N_POS], np.sort(s[N_POS:])).mean()
    imp = {}
    for n, m in final.items():
        base_auc = auc_of(m, Xcomb); drops = []
        for j in range(B):
            d = []
            for rpt in range(PI_REPEATS):
                Xc = Xcomb.copy(); Xc[:, j] = rng.permutation(Xc[:, j]); d.append(base_auc - auc_of(m, Xc))
            drops.append(np.mean(d))
        imp[n] = drops
    imp = pd.DataFrame(imp, index=names)
    imp.to_csv(OUT / "tables" / "T8_permutation_importance.csv")
    display(imp.round(3))


def stage_4_5_label_frequency():
    """STAGE 4.5  LABEL FREQUENCY AND IMPLIED SHARE OF PROSPECTIVE GROUND
    What it does : prints c and the implied upper bound on the share of the map that resembles the occurrences.
    """
    global en
    en = final["Elkan-Noto RF"]
    print(f"Label frequency c = P(labelled | deposit-like cell) = {en.c:.3f}")
    print(f"Implied deposit-like share of the study area (upper bound) = {en.prior_area*100:.2f}% "
          f"(about {en.prior_area*N_CELLS*CELL_AREA_KM2:.1f} km2)")
    print("Caveats. (1) When occurrences and background overlap in feature space, the out-of-bag mean of g over "
          "occurrences underestimates c, so this share is an upper bound rather than an estimate. "
          "(2) It assumes known occurrences are a random sample of all deposit-like cells (the SCAR assumption), "
          "which exploration bias usually violates. Report c and the ranking, not the share, as results.")


def stage_4_6a_uncertainty_and_mess():
    """STAGE 4.6a  UNCERTAINTY AND MESS
    What it does : computes the cross-method standard deviation (unc) and the MESS surface (mess), writes both as
                   GeoTIFFs and records which layer is most often out of range.
    Produces     : T9_MESS_most_dissimilar_variable.csv (maps drawn in Stage 8, Fig. S6).
    """
    global _mean, f, i, j, mess, mn, mod_tab, mod_var
    global mx, n, novel, ref_occ, rj, s_, seg, segv
    global sim, unc, unc_models, upd, v
    unc_models = list(POS_ONLY)
    _mean = np.zeros(N_CELLS, "float64")
    for n in unc_models:
        _mean += pct_full[n]
    _mean /= len(unc_models)
    unc = np.zeros(N_CELLS, "float64")
    for n in unc_models:
        unc += (pct_full[n] - _mean) ** 2
    unc = np.sqrt(unc / len(unc_models)).astype("float32"); del _mean
    write_tif(OUT / "rasters" / f"{AREA_SLUG}_crossmethod_SD.tif", unc)

    ref_occ = X_all[pos_ids]
    mess = np.full(N_CELLS, np.inf, dtype="float32")
    mod_var = np.zeros(N_CELLS, dtype="int16")          # most dissimilar variable
    for j in range(B):
        s_ = np.sort(ref_occ[:, j]); mn, mx = s_[0], s_[-1]; rj = (mx - mn) if mx > mn else 1.0
        for i in range(0, N_CELLS, CHUNK):
            v = X_all[i:i + CHUNK, j]
            f = 100.0 * np.searchsorted(s_, v, "left") / len(s_)
            sim = np.where(f == 0, (v - mn) / rj * 100, np.where(f <= 50, 2 * f,
                  np.where(f < 100, 2 * (100 - f), (mx - v) / rj * 100))).astype("float32")
            seg = mess[i:i + CHUNK]; segv = mod_var[i:i + CHUNK]
            upd = sim < seg
            seg[upd] = sim[upd]; segv[upd] = j
    write_tif(OUT / "rasters" / f"{AREA_SLUG}_MESS.tif", mess)
    novel = mess < 0
    print(f"Cells outside the occurrence envelope (MESS < 0): {novel.mean()*100:.1f}% of the area")
    mod_tab = (pd.Series(np.array(names)[mod_var[novel]]).value_counts(normalize=True) * 100).round(1)
    mod_tab.rename("Share of novel cells (%)").to_csv(OUT / "tables" / "T9_MESS_most_dissimilar_variable.csv")
    print("Most dissimilar variable in novel cells (%):"); print(mod_tab.to_string())


def stage_4_6b_extrapolation_by_prospectivity_class():
    """STAGE 4.6b  EXTRAPOLATION BY PROSPECTIVITY CLASS
    What it does : prints the share of each consensus class that lies outside the occurrence envelope.
    """
    global hi, lab, lo, pc, sel
    pc = pct_full["Consensus"]
    for lab, lo, hi in [("Very low", 0, .60), ("Low", .60, .80), ("Moderate", .80, .90),
                        ("High", .90, .95), ("Very high", .95, 1.01)]:
        sel = (pc >= lo) & (pc < hi)
        print(f"{lab:10s} {100 * novel[sel].mean():5.1f}% of the class lies outside the occurrence envelope")


def stage_4_7a_geology_of_the_prospective_ground():
    """STAGE 4.7a  GEOLOGY OF THE PROSPECTIVE GROUND
    What it does : rasterises the geology onto the grid, cross-tabulates units against prospectivity classes and computes
                   enrichment and Cramer's V.
    Produces     : geo_full (unit code of every cell), unit_names, cls_full (consensus class of every cell), geo_tab
                   and T10_geology_vs_prospectivity.csv
                   (drawn in Stage 8, Fig. S7).
    """
    global AREA_KM2, _labels, _nolab, chi2, chi2_contingency, cls_full, code, codes
    global cramer_v, ct, g, gdf_, gdst, geo, geo_full, geo_tab
    global ggrid, gnod, gs, gsrc, hv, idx_u, kruskal, lut
    global mannwhitneyu, n_un, occ_u, remap, shapes, sub, t_, unit_names
    global units, vat, vh
    from scipy.stats import chi2_contingency, kruskal, mannwhitneyu
    cls_full = np.digitize(pct_full[TARGET_MAP], CLASS_BREAKS).astype("int8")      # 0 VL ... 4 VH
    hv = cls_full >= 3; vh = cls_full == 4
    AREA_KM2 = N_CELLS * CELL_AREA_KM2
    geo_full, unit_names = None, None
    _labels = globals().get("GEOLOGY_LABELS", {}) or {}                           # optional display names

    if GEOLOGY_FILE and str(GEOLOGY_FILE).lower().endswith((".tif", ".tiff")):
        # ---- classified geology RASTER: majority (mode) resampling onto the predictor grid ----
        with rasterio.open(GEOLOGY_FILE) as gs:
            gsrc = gs.read(1).astype("int32")
            gnod = gs.nodata if gs.nodata is not None else -9999
            gdst = np.zeros((H, W), dtype="int32")
            reproject(gsrc, gdst, src_transform=gs.transform, src_crs=gs.crs, dst_transform=transform,
                      dst_crs=crs, src_nodata=gnod, dst_nodata=0, resampling=Resampling.mode)
        vat = Path(str(GEOLOGY_FILE) + ".vat.dbf")                                # ArcGIS attribute table
        lut = {}
        if vat.exists():
            t_ = gpd.read_file(vat)
            if GEOLOGY_FIELD in t_.columns:
                lut = dict(zip(t_["Value"].astype(int), t_[GEOLOGY_FIELD].astype(str).str.strip()))
            else:
                print(f"GEOLOGY_FIELD '{GEOLOGY_FIELD}' not in the raster attribute table {list(t_.columns)}. Codes used.")
        else:
            print("No .vat.dbf attribute table beside the raster. Unit codes are shown as numbers.")
        codes = sorted(int(v) for v in np.unique(gdst) if v > 0)
        units = [lut.get(c, str(c)) for c in codes]
        remap = np.zeros(max(codes) + 1, dtype=int); remap[codes] = np.arange(1, len(codes) + 1)
        geo_full = remap[gdst.ravel()[flat_idx]]
        del gdst, gsrc

    elif GEOLOGY_FILE:
        # ---- geology POLYGONS (shapefile, GeoPackage, GeoJSON): each cell takes the unit at its centre ----
        geo = gpd.read_file(GEOLOGY_FILE).to_crs(crs)
        if GEOLOGY_FIELD not in geo.columns:
            raise ValueError(f"GEOLOGY_FIELD '{GEOLOGY_FIELD}' not found. Columns are {list(geo.columns)}")
        units = sorted(geo[GEOLOGY_FIELD].dropna().astype(str).str.strip().unique())
        code = {u: i + 1 for i, u in enumerate(units)}
        shapes = [(g, code[str(u).strip()]) for g, u in zip(geo.geometry, geo[GEOLOGY_FIELD])
                  if g is not None and pd.notna(u)]
        ggrid = rasterize(shapes, out_shape=(H, W), transform=transform, fill=0, dtype="int32")
        geo_full = ggrid.ravel()[flat_idx]
        del ggrid

    if geo_full is not None:
        unit_names = np.array(["Unmapped"] + [_labels.get(u, u) for u in units], dtype=object)
        _nolab = [u for u in units if u not in _labels]
        print("GEO_SYMBOL codes without a display name:", _nolab if _nolab else "none")
        n_un = int((geo_full == 0).sum())
        print("Geological units on the grid (cells):",
              dict(zip(unit_names[1:], np.bincount(geo_full, minlength=len(unit_names))[1:].tolist())))
        if n_un:
            print(f"  {n_un} valid cells ({100 * n_un / N_CELLS:.1f}%) fall outside the geology and are 'Unmapped'.")

        gdf_ = pd.DataFrame({"u": geo_full, "hv": hv, "vh": vh, "p": pct_full[TARGET_MAP]})
        g = gdf_.groupby("u")
        idx_u = g.size().index.values
        occ_u = np.bincount(geo_full[pos_ids], minlength=len(unit_names))
        geo_tab = pd.DataFrame({
            "Geological unit": unit_names[idx_u],
            "Area (km2)": g.size().values * CELL_AREA_KM2,
            "Area share (%)": 100 * g.size().values / N_CELLS,
            "H+VH area (km2)": g.hv.sum().values * CELL_AREA_KM2,
            "Unit share of all H+VH (%)": 100 * g.hv.sum().values / max(hv.sum(), 1),
            "H+VH share of unit (%)": 100 * g.hv.mean().values,
            "Enrichment H+VH": g.hv.mean().values / hv.mean(),
            "Enrichment VH": g.vh.mean().values / vh.mean(),
            "Occurrences": occ_u[idx_u],
            "Occurrences per 100 km2": 100 * occ_u[idx_u] / (g.size().values * CELL_AREA_KM2),
            "Mean percentile": g.p.mean().values,
        }).sort_values("Enrichment H+VH", ascending=False)
        geo_tab.to_csv(OUT / "tables" / "T10_geology_vs_prospectivity.csv", index=False)
        sub = rng.choice(N_CELLS, size=min(100000, N_CELLS), replace=False)
        ct = pd.crosstab(cls_full[sub], geo_full[sub])
        chi2 = chi2_contingency(ct)[0]
        cramer_v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        print(f"Cramér's V (prospectivity class vs geological unit, {len(sub):,} cells): {cramer_v:.3f}")
        display(geo_tab.round(2))
    else:
        print("GEOLOGY_FILE not set: geological-domain analysis skipped.")


def stage_4_7b_sampling_by_geological_unit():
    """STAGE 4.7b  SAMPLING BY GEOLOGICAL UNIT
    What it does : counts occurrence and non-occurrence cells on every unit.
    Produces     : T10a_sampling_by_geological_unit.csv.
    """
    global low_u, neg_u, smp
    if geo_full is not None:
        low_u = np.bincount(geo_full[low_ids], minlength=len(unit_names)) if N_LOW else np.zeros(len(unit_names), int)
        neg_u = np.bincount(geo_full[neg_ids], minlength=len(unit_names)) if N_NEG else np.zeros(len(unit_names), int)
        smp = pd.DataFrame({"Geological unit": unit_names, "Occurrence cells": occ_u,
                            "Measured-low cells": low_u, f"{NEG_LABEL} cells": neg_u}).iloc[1:]
        smp["Sampled cells"] = smp["Occurrence cells"] + smp["Measured-low cells"]
        smp["Occurrence share of sampled cells (%)"] = (100 * smp["Occurrence cells"] / smp["Sampled cells"].replace(0, np.nan)).round(1)
        smp.to_csv(OUT / "tables" / "T10a_sampling_by_geological_unit.csv", index=False)
        display(smp)
    else:
        print("Skipped: geo_full is not None is false.")


def stage_4_7c_lineament_density_by_class():
    """STAGE 4.7c  LINEAMENT DENSITY BY CLASS
    What it does : compares lineament density across prospectivity classes and at the occurrences.
    Produces     : T11_LD_by_class.csv.
    """
    global both, c, d_, gb, high_ld, kw, ld, ld_geo
    global ld_pct, ld_tab, m_, mw, rows_, sub
    ld_tab = None
    if LD_NAME in names:
        ld = X_all[:, names.index(LD_NAME)]
        ld_pct = (rankdata(ld) / N_CELLS).astype("float32")
        high_ld = ld_pct >= HIGH_LD_PCT
        rows_ = []
        for c in range(5):
            m_ = cls_full == c
            rows_.append({"Class": labels[c], "Area (km2)": m_.sum() * CELL_AREA_KM2,
                          "Median LD": np.median(ld[m_]), "Mean LD percentile": ld_pct[m_].mean(),
                          "High-LD share of class (%)": 100 * high_ld[m_].mean()})
        ld_tab = pd.DataFrame(rows_)
        ld_tab.to_csv(OUT / "tables" / "T11_LD_by_class.csv", index=False)
        both = hv & high_ld
        sub = rng.choice(N_CELLS, size=min(50000, N_CELLS), replace=False)
        kw = kruskal(*[ld[sub][cls_full[sub] == c] for c in range(5) if (cls_full[sub] == c).sum() > 5])
        mw = mannwhitneyu(ld[pos_ids], ld[bg_eval], alternative="two-sided")
        print(f"High-LD cells: LD >= area percentile {HIGH_LD_PCT:.2f}")
        print(f"H+VH ground with high LD: {both.sum()*CELL_AREA_KM2:.1f} km2 "
              f"({100*both.sum()/max(hv.sum(),1):.1f}% of H+VH, expected {100*(1-HIGH_LD_PCT):.0f}% if unrelated)")
        print(f"Kruskal-Wallis LD across classes: H = {kw.statistic:.1f}, p = {kw.pvalue:.2e}")
        print(f"LD at occurrences vs area: median {np.median(ld[pos_ids]):.3g} vs {np.median(ld[bg_eval]):.3g}, "
              f"Mann-Whitney p = {mw.pvalue:.2e}")
        display(ld_tab.round(3))
        if geo_full is not None:
            d_ = pd.DataFrame({"u": geo_full, "both": both, "hv": hv})
            gb = d_.groupby("u")
            ld_geo = pd.DataFrame({"Geological unit": unit_names[gb.size().index.values],
                                   "H+VH and high-LD area (km2)": gb.both.sum().values * CELL_AREA_KM2,
                                   "H+VH area (km2)": gb.hv.sum().values * CELL_AREA_KM2})
            ld_geo["High-LD share of unit H+VH (%)"] = 100 * ld_geo["H+VH and high-LD area (km2)"] / ld_geo["H+VH area (km2)"].replace(0, np.nan)
            ld_geo["Share of all H+VH high-LD ground (%)"] = 100 * ld_geo["H+VH and high-LD area (km2)"] / max(both.sum() * CELL_AREA_KM2, 1e-9)
            ld_geo = ld_geo.sort_values("H+VH and high-LD area (km2)", ascending=False)
            ld_geo.to_csv(OUT / "tables" / "T12_highLD_prospective_by_geology.csv", index=False)
            display(ld_geo.round(2))
    else:
        print(f"LD_NAME '{LD_NAME}' is not among the predictors: lineament-density analysis skipped.")


def stage_4_7d_high_ld_ground_by_unit():
    """STAGE 4.7d  HIGH-LINEAMENT-DENSITY PROSPECTIVE GROUND BY UNIT
    What it does : reports on which geological units the prospective, high-lineament-density ground lies.
    Produces     : T12_highLD_prospective_by_geology.csv.
    """
    global hosts, ld_df, occ_units
    if geo_full is not None and LD_NAME in names:
        ld_df = pd.DataFrame({"Unit": unit_names[geo_full], "LD": ld, "H+VH": hv})
        print("Median LD by geological unit (whole area)")
        display(ld_df.groupby("Unit")["LD"].median().round(1).sort_values())
        occ_units = pd.Series(unit_names[geo_full[pos_ids]]).value_counts()
        hosts = list(HOST_UNITS) if HOST_UNITS else list(occ_units.index[:2])
        print("Host units compared:", hosts)
        print("Median LD inside the host units, prospective (True) versus not (False)")
        display(ld_df[ld_df.Unit.isin(hosts)].groupby(["Unit", "H+VH"])["LD"].median().unstack().round(1))
        print(f"Median LD at occurrence cells versus {NEG_LABEL.lower()}, by host unit")
        display(pd.DataFrame({u: {"Occurrences": np.median(ld[pos_ids][unit_names[geo_full[pos_ids]] == u]),
                                  f"{NEG_LABEL}": np.median(ld[neg_ids][unit_names[geo_full[neg_ids]] == u])}
                              for u in hosts}).round(1))
    else:
        print("Skipped: geo_full is not None and LD_NAME in names is false.")


def stage_4_7e_ld_occurrences_vs_non_occurrences():
    """STAGE 4.7e  LINEAMENT DENSITY, OCCURRENCES VERSUS NON-OCCURRENCE POINTS
    What it does : Mann-Whitney test of lineament density between the two point sets, unit by unit.
    """
    global a, b, mannwhitneyu, r, u
    if geo_full is not None and LD_NAME in names and N_NEG:
        from scipy.stats import mannwhitneyu
        for u in hosts:
            a = ld[pos_ids][unit_names[geo_full[pos_ids]] == u]
            b = ld[neg_ids][unit_names[geo_full[neg_ids]] == u]
            r = mannwhitneyu(a, b, alternative="two-sided")
            print(f"{u:14s} occurrences n={len(a):3d}  non-occurrence n={len(b):3d}  "
                  f"median {np.median(a):.1f} vs {np.median(b):.1f}  Mann-Whitney p = {r.pvalue:.4f}")
    else:
        print("Skipped: geo_full is not None and LD_NAME in names and N_NEG is false.")


def stage_4_7f_layer_signature_by_class():
    """STAGE 4.7f  LAYER SIGNATURE BY CLASS
    What it does : computes the median z-score of every layer in each class and tests the differences.
    Produces     : T13_predictor_signature_by_class.csv.
    """
    global Zs, cs, sig, sub
    sub = rng.choice(N_CELLS, size=min(30000, N_CELLS), replace=False)
    Zs = S(X_all[sub]); cs = cls_full[sub]
    sig = pd.DataFrame({labels[c]: np.median(Zs[cs == c], axis=0) for c in range(5) if (cs == c).any()}, index=names)
    sig["Kruskal-Wallis p"] = [kruskal(*[Zs[cs == c, j] for c in range(5) if (cs == c).sum() > 5]).pvalue for j in range(B)]
    sig.to_csv(OUT / "tables" / "T13_predictor_signature_by_class.csv")
    display(sig.round(3))


def stage_4_7g_occurrence_comparison_prep():
    """STAGE 4.7g  OCCURRENCES VERSUS NON-OCCURRENCE POINTS (preparation)
    What it does : collects the standardised layer values of both point sets.
    """
    global z_low, z_occ
    if N_NEG:
        z_occ, z_low = S(X_all[pos_ids]), S(X_all[neg_ids])
        display(pd.DataFrame({"Occurrences": np.median(z_occ, 0), NEG_LABEL: np.median(z_low, 0),
                              "Area": 0.0}, index=names).round(2))
    else:
        print("Skipped: N_NEG is false.")


def stage_4_7h_occurrence_comparison_test():
    """STAGE 4.7h  OCCURRENCES VERSUS NON-OCCURRENCE POINTS (test)
    What it does : Mann-Whitney test on every layer.
    Produces     : T13a_occurrences_vs_non_occurrence_points.csv.
    """
    global j, mannwhitneyu, n, r, rows, sig_ol
    if N_NEG:
        from scipy.stats import mannwhitneyu
        rows = []
        for j, n in enumerate(names):
            r = mannwhitneyu(z_occ[:, j], z_low[:, j], alternative="two-sided")
            rows.append({"Predictor": n, "Median occurrences": np.median(z_occ[:, j]),
                         "Median non-occurrence": np.median(z_low[:, j]), "Mann-Whitney p": r.pvalue})
        sig_ol = pd.DataFrame(rows)
        sig_ol.to_csv(OUT / "tables" / "T13a_occurrences_vs_non_occurrence_points.csv", index=False)
        display(sig_ol.round(4))
    else:
        print("Skipped: N_NEG is false.")


def stage_5_1_extract_describe_and_rank_the_targets():
    """STAGE 5.1  EXTRACT, DESCRIBE AND RANK THE TARGETS
    What it does : finds connected high-prospectivity patches, keeps those of at least 0.25 km2, describes each one,
                   assigns the tiers and saves the target outlines.
    Produces     : T (target table), tid_flat (target id of every cell), profile (mean z-score of each layer per target),
                   T14_exploration_targets.csv, T15_target_predictor_profiles_z.csv and a GeoPackage in OUT/targets.
    """
    global N_T, T, _, agree_lab, barren, cell_df, d_occ, dom
    global gb, host_ok, in_t, keep, lab_flat, lab_grid, lgrid, lin
    global lin_dist, ll, ndimage, nlab, occ_in, occ_units, order, polys
    global profile, remap, rio_shapes, sel, shp_shape, sizes, tg, tid_flat
    global tid_grid, tx, ty, zt
    from scipy import ndimage
    from rasterio.features import shapes as rio_shapes
    from shapely.geometry import shape as shp_shape

    sel = np.zeros(H * W, dtype=bool); sel[flat_idx] = pct_full[TARGET_MAP] >= TARGET_MIN_PCT
    lab_grid, nlab = ndimage.label(sel.reshape(H, W), structure=np.ones((3, 3), dtype=int))
    lab_flat = lab_grid.ravel()[flat_idx]
    sizes = np.bincount(lab_flat, minlength=nlab + 1) * CELL_AREA_KM2
    keep = np.flatnonzero(sizes >= TARGET_MIN_AREA_KM2); keep = keep[keep > 0]
    remap = np.zeros(nlab + 1, dtype=int);
    order = keep[np.argsort(-sizes[keep])]
    remap[order] = np.arange(1, len(order) + 1)
    tid_flat = remap[lab_flat]                                  # 0 = not a target
    tid_grid = np.zeros(H * W, dtype="int32"); tid_grid[flat_idx] = tid_flat; tid_grid = tid_grid.reshape(H, W)
    N_T = len(order)
    print(f"{N_T} targets (>= {TARGET_MIN_AREA_KM2} km2) from {nlab} patches above percentile {TARGET_MIN_PCT}")
    write_tif(OUT / "rasters" / f"{AREA_SLUG}_target_ids.tif", tid_flat.astype("float32"))

    lin_dist = None
    if LINEAMENT_FILE:
        lin = gpd.read_file(LINEAMENT_FILE).to_crs(crs)
        lgrid = rasterize([(g, 1) for g in lin.geometry if g is not None], out_shape=(H, W), transform=transform,
                          fill=0, dtype="uint8", all_touched=True)
        lin_dist = (ndimage.distance_transform_edt(lgrid == 0) * abs(transform.a) * M_PER_UNIT).ravel()[flat_idx]

    in_t = np.flatnonzero(tid_flat > 0)
    tx, ty = cell_xy(rows_all[in_t], cols_all[in_t])
    d_occ, _ = cKDTree(pos_xy).query(np.c_[tx, ty])
    agree_lab = np.sum([pct_full[n][in_t] >= TARGET_MIN_PCT for n in LABEL_MODELS], axis=0) / len(LABEL_MODELS)
    cell_df = pd.DataFrame({"tid": tid_flat[in_t], "pct": pct_full[TARGET_MAP][in_t], "agree_lab": agree_lab,
                            "agree": agree[in_t] / len(unc_models), "unc": unc[in_t], "novel": mess[in_t] < 0,
                            "x": tx, "y": ty, "d_occ_km": d_occ * M_PER_UNIT / 1000})
    if LD_NAME in names:
        cell_df["ld"] = ld[in_t]; cell_df["ld_pct"] = ld_pct[in_t]; cell_df["high_ld"] = high_ld[in_t]
    if geo_full is not None:
        cell_df["unit"] = unit_names[geo_full[in_t]]
    if lin_dist is not None:
        cell_df["lin_m"] = lin_dist[in_t]
    gb = cell_df.groupby("tid")
    T = pd.DataFrame({"Target": gb.size().index.values, "Area (km2)": gb.size().values * CELL_AREA_KM2,
                      "Centroid X": gb.x.mean().values, "Centroid Y": gb.y.mean().values,
                      "Mean percentile": gb.pct.mean().values, "Max percentile": gb.pct.max().values,
                      "Agreement fraction": gb.agree_lab.mean().values,
                      "All-method agreement": gb.agree.mean().values, "Cross-method SD": gb.unc.mean().values,
                      "Extrapolation share": gb.novel.mean().values})
    if LD_NAME in names:
        T["Mean LD"] = gb.ld.mean().values
        T["Mean LD percentile"] = gb.ld_pct.mean().values
        T["High-LD share"] = gb.high_ld.mean().values
        T["LD class"] = np.where(T["Mean LD percentile"] >= HIGH_LD_PCT, "High LD",
                        np.where(T["Mean LD percentile"] >= 0.5, "Moderate LD", "Low LD"))
    if geo_full is not None:
        dom = {t: s.value_counts(normalize=True) for t, s in gb.unit}
        T["Dominant unit"] = [dom[t].index[0] for t in T.Target]
        T["Dominant unit share"] = [dom[t].iloc[0] for t in T.Target]
        T["Second unit"] = [dom[t].index[1] if len(dom[t]) > 1 else "" for t in T.Target]
        T["Units crossed"] = [len(dom[t]) for t in T.Target]
    if lin_dist is not None:
        T["Mean distance to lineament (m)"] = gb.lin_m.mean().values
        T[f"Share within {LINEAMENT_BUFFER_M} m of lineament"] = gb.lin_m.apply(lambda v: np.mean(v <= LINEAMENT_BUFFER_M)).values
    occ_in = np.bincount(tid_flat[pos_ids], minlength=N_T + 1)
    T["Occurrences inside"] = occ_in[T.Target]
    if N_NEG:
        T[f"{NEG_LABEL} inside"] = np.bincount(tid_flat[neg_ids], minlength=N_T + 1)[T.Target]
    T["Measured lows inside"] = np.bincount(tid_flat[low_ids], minlength=N_T + 1)[T.Target] if N_LOW else 0
    T["Nearest occurrence (km)"] = gb.d_occ_km.min().values
    T["Status"] = np.where(T["Occurrences inside"] > 0, "Known",
                  np.where(T["Nearest occurrence (km)"] <= NEAR_KNOWN_KM, "Near-known", "Greenfield"))
    barren = (T["Occurrences inside"] == 0) & (T["Measured lows inside"] >= 3)
    T["Sampled barren"] = barren
    # Tier 1 also needs a dominant geological unit that hosts at least one known occurrence,
    # so that a target is not promoted on predictor values alone in a rock type with no known gold.
    if geo_full is not None and "Dominant unit" in T:
        occ_units = set(unit_names[geo_full[pos_ids]]) - {"Unmapped"}
        host_ok = T["Dominant unit"].isin(occ_units).values
    else:
        host_ok = np.ones(len(T), dtype=bool)
    T["Host unit has occurrences"] = host_ok
    T["Tier"] = np.where((T["Agreement fraction"] >= 0.6) & (T["Extrapolation share"] < 0.2) & ~barren & host_ok, "Tier 1",
                np.where((T["Agreement fraction"] >= 0.4) & (T["Extrapolation share"] < 0.5), "Tier 2", "Tier 3"))
    ll = gpd.GeoSeries(gpd.points_from_xy(T["Centroid X"], T["Centroid Y"]), crs=crs).to_crs("EPSG:4326")
    T["Longitude"] = ll.x.values; T["Latitude"] = ll.y.values
    T = T.sort_values(["Tier", "Agreement fraction", "Mean percentile"], ascending=[True, False, False])
    T["Rank"] = np.arange(1, len(T) + 1)

    zt = pd.DataFrame(S(X_all[in_t]), columns=names); zt["tid"] = tid_flat[in_t]
    profile = zt.groupby("tid").mean().loc[T.Target]
    profile.index = [f"T{t}" for t in T.Target]
    profile.to_csv(OUT / "tables" / "T15_target_predictor_profiles_z.csv")
    (OUT / "targets").mkdir(exist_ok=True)
    T.to_csv(OUT / "tables" / "T14_exploration_targets.csv", index=False)

    polys = [(shp_shape(gm), int(v)) for gm, v in rio_shapes(tid_grid, mask=tid_grid > 0, transform=transform)]
    tg = gpd.GeoDataFrame({"Target": [v for _, v in polys]}, geometry=[gm for gm, _ in polys], crs=crs).dissolve("Target").reset_index()
    tg = tg.merge(T, on="Target")
    tg.to_file(OUT / "targets" / f"{AREA_SLUG}_targets.gpkg", driver="GPKG")
    print(f"Targets by tier: {T.Tier.value_counts().to_dict()}  |  status: {T.Status.value_counts().to_dict()}")
    display(T.round(3).head(25))


def stage_5_2_show_the_key_target_columns():
    """STAGE 5.2  SHOW THE KEY TARGET COLUMNS
    What it does : displays the columns most often needed (rank, tier, geology, lineament density, agreement, distance).
    """
    global cols
    cols = ["Rank", "Target", "Tier", "Status", "Area (km2)", "Dominant unit", "Dominant unit share",
            "Mean LD percentile", "Agreement fraction", "Extrapolation share", "Nearest occurrence (km)"]
    display(T[[c for c in cols if c in T.columns]].round(3))


def stage_6_1_block_size_sensitivity():
    """STAGE 6.1  BLOCK-SIZE SENSITIVITY
    What it does : repeats the spatial cross-validation of the lead models with 2.5 km and 10 km blocks.
    Produces     : bs_tab and T16_block_size_sensitivity.csv.
    """
    global bm, bs_rows, bs_tab, ci, fct, fl_, flo_, fn_
    global gl_, gn_, gp_, n, nb_, o_, r_
    bs_rows = []
    for fct in [1.0] + list(BLOCK_SENS_FACTORS):
        bm = BLOCK_SIZE_M * fct
        r_ = make_folds(bm)
        if r_ is None:
            print(f"Block {bm/1000:.1f} km: fewer than 3 occupied blocks, skipped"); continue
        fl_, gp_, gn_, fn_, nb_, gl_, flo_ = r_
        o_ = {n: oof[n] for n in LEAD_MODELS} if fct == 1.0 else cv_eval(LEAD_MODELS, fold_set=(fl_, gp_, fn_, flo_))[0]
        for n in LEAD_MODELS:
            ci = block_boot(o_[n], gp_, np.mean)
            bs_rows.append({"Block size (km)": bm / 1000, "Folds": len(fl_), "Model": n, "AUC": o_[n].mean(),
                            "CI low": ci[0], "CI high": ci[1], "Captured in top 10% area": np.mean(1 - o_[n] <= 0.10)})
        print(f"Block {bm/1000:.1f} km done")
    bs_tab = pd.DataFrame(bs_rows)
    bs_tab.to_csv(OUT / "tables" / "T16_block_size_sensitivity.csv", index=False)
    display(bs_tab.pivot(index="Model", columns="Block size (km)", values="AUC").round(3))


def stage_6_2_validation_against_non_occurrence_points():
    """STAGE 6.2  VALIDATION AGAINST NON-OCCURRENCE POINTS
    What it does : ROC AUC, average precision and capture rates against the held-out non-occurrence points, with paired
                   comparisons against the random forest.
    Produces     : T17_validation_held_out_negatives.csv.
    """
    global VAL_SETS, average_precision_score, bb, boots, bt, d, dd, far
    global fp, g_n, i, keep, n, o_neg, pn, pp
    global roc_boot, roc_curve, rows_, sc, ster_tab, t_, tp, vname
    global y
    from sklearn.metrics import roc_curve, average_precision_score
    VAL_SETS = {}
    if N_LOW:
        VAL_SETS["Measured lows (all)"] = (oof_low, g_low, np.ones(N_LOW, bool))
        far = d_low_occ >= NEG_BUFFER_M
        VAL_SETS[f"Measured lows >= {NEG_BUFFER_M} m from occurrences"] = (oof_low, g_low, far)
        print(f"Measured lows: {N_LOW} cells, {far.sum()} at least {NEG_BUFFER_M} m from an occurrence")
    if N_NEG:
        VAL_SETS[NEG_LABEL] = (oof_neg, g_neg, np.ones(N_NEG, bool))

    def roc_boot(pp, pn, gpos, gneg, n=N_BOOT, seed=RANDOM_STATE):
        blocks_all = np.unique(np.r_[gpos, gneg])
        ip = {b: np.flatnonzero(gpos == b) for b in blocks_all}
        ineg = {b: np.flatnonzero(gneg == b) for b in blocks_all}
        r = np.random.default_rng(seed); out = []
        for _ in range(n):
            bs = r.choice(blocks_all, size=len(blocks_all), replace=True)
            a = np.concatenate([ip[b] for b in bs]); c = np.concatenate([ineg[b] for b in bs])
            if len(a) > 2 and len(c) > 2:
                out.append(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(c))], np.r_[pp[a], pn[c]]))
            else:
                out.append(np.nan)                       # keeps draws aligned across models (paired)
        return np.array(out)

    rows_, boots = [], {}
    for vname, (o_neg, g_n, keep) in VAL_SETS.items():
        for n in oof:
            pp, pn = oof[n], o_neg[n][keep]
            y = np.r_[np.ones(N_POS), np.zeros(len(pn))]; sc = np.r_[pp, pn]
            bt = roc_boot(pp, pn, g_pos, g_n[keep]); boots[(vname, n)] = bt
            d = {"Validation set": vname, "Way": way_of[n], "Model": n, "n negatives": len(pn),
                 "ROC AUC": roc_auc_score(y, sc),
                 "CI low": np.nanpercentile(bt, 2.5), "CI high": np.nanpercentile(bt, 97.5),
                 "Average precision": average_precision_score(y, sc)}
            for t_ in (0.10, 0.20, 0.30):
                tp = np.sum(1 - pp <= t_); fp = np.sum(1 - pn <= t_)
                d[f"Occ. captured top {int(t_*100)}%"] = tp / N_POS
                d[f"Negatives captured top {int(t_*100)}%"] = fp / len(pn)
                if vname.startswith("Measured"):
                    d[f"Precision top {int(t_*100)}%"] = tp / max(tp + fp, 1)
            rows_.append(d)
    ster_tab = pd.DataFrame(rows_)
    for vname in VAL_SETS:
        bb = boots[(vname, BASELINE)]
        for n in oof:
            dd = boots[(vname, n)] - bb
            i = (ster_tab["Validation set"] == vname) & (ster_tab.Model == n)
            ster_tab.loc[i, f"AUC diff vs {BASELINE}"] = (ster_tab.loc[i, "ROC AUC"].values[0] -
                ster_tab.loc[(ster_tab["Validation set"] == vname) & (ster_tab.Model == BASELINE), "ROC AUC"].values[0])
            ster_tab.loc[i, "Diff CI low"] = np.nanpercentile(dd, 2.5)
            ster_tab.loc[i, "Diff CI high"] = np.nanpercentile(dd, 97.5)
            ster_tab.loc[i, "Diff bootstrap p"] = boot_p(dd) if n != BASELINE else np.nan
    ster_tab.to_csv(OUT / "tables" / "T17_validation_held_out_negatives.csv", index=False)
    display(ster_tab.round(3))


def stage_6_3_geology_only_baseline():
    """STAGE 6.3  GEOLOGY-ONLY BASELINE
    What it does : scores cells by the occurrence rate of their geological unit (learned in each training fold) and
                   compares every model with it on the same held-out occurrences.
    Produces     : T26_geology_only_null.csv.
    """
    global area_share, ci_, d, dd, k, n, n_lith, n_units
    global occ_share, p, p_lith, pn, rate, ref, roc_auc_score, rows_b
    global tab_b, te, te_neg, tr, u_ev, u_neg, u_pos
    from sklearn.metrics import roc_auc_score
    u_pos, u_ev = geo_full[pos_ids], geo_full[bg_eval]
    u_neg = geo_full[neg_ids] if N_NEG else np.array([], int)
    n_units = int(geo_full.max()) + 1
    area_share = np.bincount(u_ev, minlength=n_units) / len(u_ev)
    p_lith = np.full(N_POS, np.nan); n_lith = np.full(N_NEG, np.nan)
    for k, (tr, te) in enumerate(folds):
        occ_share = (np.bincount(u_pos[tr], minlength=n_units) + 0.5) / (len(tr) + 0.5 * n_units)
        rate = occ_share / np.maximum(area_share, 1e-9)               # occurrence density ratio per unit
        ref = np.sort(rate[u_ev])
        p_lith[te] = percentile_vs(rate[u_pos[te]], ref)
        te_neg = np.flatnonzero(fold_neg == k) if N_NEG else np.array([], int)
        if len(te_neg):
            n_lith[te_neg] = percentile_vs(rate[u_neg[te_neg]], ref)
    rows_b = []
    for n, p, pn in [("Geology-only null", p_lith, n_lith)] + [(m, oof[m], oof_neg[m]) for m in ["Consensus", "OC-SVM", "GMM density", "Bagging-PU", "MaxEnt", "RF benchmark"]]:
        ci_ = block_boot(p, g_pos, np.mean)
        d = {"Model": n, "Presence-background AUC": p.mean(), "CI low": ci_[0], "CI high": ci_[1],
             "AUC vs non-occurrences": roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_NEG)], np.r_[p, pn]) if N_NEG else np.nan}
        if n != "Geology-only null":
            dd = block_boot(p - p_lith, g_pos, np.mean, return_dist=True)
            d.update({"Difference from null": np.mean(p - p_lith), "Diff CI low": np.nanpercentile(dd, 2.5),
                      "Diff CI high": np.nanpercentile(dd, 97.5), "Diff bootstrap p": boot_p(dd)})
        rows_b.append(d)
    tab_b = pd.DataFrame(rows_b)
    tab_b.to_csv(OUT / "tables" / "T26_geology_only_null.csv", index=False)
    print("\nB. Geology-only null model versus the prospectivity models (spatial CV, same folds)")
    display(tab_b.round(3))


def stage_6_4_within_unit_auc():
    """STAGE 6.4  WITHIN-UNIT AUC
    What it does : refits the label-using models in each fold and ranks every held-out occurrence against evaluation
                   cells of its own unit only.
    Produces     : T27_within_unit_AUC.csv.
    """
    global WU_MODELS, c_ev, c_te, ci_, cls, ctx, ev_pct_k, grid
    global i, j, k, m, n, ok, p, prm
    global ref, rows_c, s_ev, s_te, same, t0, tab_c, te
    global te_pct_k, tr, wu
    WU_MODELS = ["OC-SVM", "GMM density", "Bagging-PU", "Elkan-Noto RF", "MaxEnt", "RF benchmark"]
    wu = {n: np.full(N_POS, np.nan) for n in WU_MODELS + ["Consensus"]}
    for k, (tr, te) in enumerate(folds):
        t0 = time.time()
        ctx = {"pos_xy": pos_xy[tr], "Xn": Xn[fold_neg != k] if N_NEG else None}
        ev_pct_k, te_pct_k = [], []
        for n in WU_MODELS:
            cls, grid = MODELS[n]
            prm = tune(cls, grid, Xp[tr], g_pos[tr], n)[0] if grid else {}
            m = cls(**prm).fit(Xp[tr], Xbg, ctx)
            s_ev, s_te = m.score(Xev), m.score(Xp[te])
            for j, i in enumerate(te):
                same = s_ev[u_ev == u_pos[i]]
                if len(same) >= 50:
                    wu[n][i] = percentile_vs(np.array([s_te[j]]), np.sort(same))[0]
            if n in LABEL_MODELS:
                ref = np.sort(s_ev)
                ev_pct_k.append(percentile_vs(s_ev, ref)); te_pct_k.append(percentile_vs(s_te, ref))
        c_ev, c_te = np.mean(ev_pct_k, axis=0), np.mean(te_pct_k, axis=0)
        for j, i in enumerate(te):
            same = c_ev[u_ev == u_pos[i]]
            if len(same) >= 50:
                wu["Consensus"][i] = percentile_vs(np.array([c_te[j]]), np.sort(same))[0]
        print(f"C. fold {k+1}/{K} done in {time.time()-t0:.0f}s")
    rows_c = []
    for n, p in wu.items():
        ok = np.isfinite(p); ci_ = block_boot(p[ok], g_pos[ok], np.mean)
        rows_c.append({"Model": n, "Within-unit AUC": p[ok].mean(), "CI low": ci_[0], "CI high": ci_[1],
                       "Occurrences used": int(ok.sum()),
                       "Within-unit top 10% capture": np.mean(1 - p[ok] <= 0.10)})
    tab_c = pd.DataFrame(rows_c)
    tab_c.to_csv(OUT / "tables" / "T27_within_unit_AUC.csv", index=False)
    print("\nC. Within-unit AUC (0.5 = no better than random cells of the same geological unit)")
    display(tab_c.round(3))


def stage_6_5_landsat_sensitivity():
    """STAGE 6.5  LANDSAT SENSITIVITY (GEOPHYSICS-ONLY RERUN)  ->  T28_landsat_sensitivity.csv
    What it does : repeats the spatial cross-validation of the label-using models and the benchmarks with the six Landsat
                   layers removed, compares each model with its sixteen-layer result on the same held-out occurrences
                   (paired block bootstrap), and refits Bagging-PU on the ten geophysical layers to map the district.
    Needs        : Stages 0 to 2 in memory. The sixteen-layer results are taken from memory if the full notebook was run
                   in this session, otherwise they are read from the files that run saved (tables and rasters).
    Produces     : T28_landsat_sensitivity.csv, a GeoTIFF of the geophysics-only Bagging-PU map, and bpu_geo_pct for Fig. S12.
    Time         : several minutes (similar to the block-size check).
    """
    global GEO_MODELS, LANDSAT, Xbg_g, Xev_g, Xp_g, _o, bh, bpu_geo_pct
    global ci_all, ci_geo, cls_, d, dist, ext, grid_, holm
    global keep_geo, ls_tab, m_geo, n, names_l, np, o_geo, oof
    global pct_full, pd, prm_, r_, rankdata, rasterio, rho_bpu, rows
    global sc_, smp, spearmanr, to_grid, write_tif
    import numpy as np, pandas as pd, rasterio
    from scipy.stats import spearmanr, rankdata

    # ---- Fallbacks, used only if the kernel was restarted after the full run ----
    if "oof" not in globals():                                    # sixteen-layer held-out percentiles (Stage 3.1)
        _o = pd.read_csv(OUT / "tables" / "oof_occurrence_percentiles.csv")
        assert np.allclose(_o[["x", "y"]].values, pos_xy), "Occurrence order differs from the saved file. Rerun Stage 3.1."
        oof = {n: _o[n].values for n in _o.columns if n not in ("x", "y", "block")}
        print("Sixteen-layer results read from oof_occurrence_percentiles.csv")
    if "bh" not in globals():                                     # multiple-testing corrections (Stage 3.3b)
        def bh(p):
            p = np.asarray(p, float); n = len(p); o = np.argsort(p)
            q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
            out = np.empty(n); out[o] = np.minimum(q, 1); return out
        def holm(p):
            p = np.asarray(p, float); n = len(p); o = np.argsort(p)
            a = np.maximum.accumulate(p[o] * (n - np.arange(n))); out = np.empty(n); out[o] = np.minimum(a, 1); return out
    if "to_grid" not in globals():                                # grid helpers (Stage 4.1)
        def to_grid(v):
            g = np.full(H * W, np.nan, dtype="float32"); g[flat_idx] = v
            return g.reshape(H, W)
        def write_tif(path, v):
            prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=crs,
                        transform=transform, nodata=np.nan, compress="deflate")
            with rasterio.open(path, "w", **prof) as dst:
                dst.write(to_grid(v), 1)
    if "ext" not in globals():                                    # map extent (Stage 4.2)
        ext = [transform.c, transform.c + transform.a * W, transform.f + transform.e * H, transform.f]
    if "pct_full" not in globals():
        pct_full = {}
    if "Bagging-PU" not in pct_full:                              # sixteen-layer Bagging-PU map (Stage 4.1)
        with rasterio.open(OUT / "rasters" / f"{AREA_SLUG}_BaggingPU_percentile.tif") as r_:
            pct_full["Bagging-PU"] = r_.read(1).ravel()[flat_idx]
        print("Sixteen-layer Bagging-PU map read from its GeoTIFF")

    # ---- 1. Spatial cross-validation with the ten geophysical layers ----
    LANDSAT = ["B4_B3", "B4_B7", "B6_B2", "B6_B7", "FeO_Cr1", "OH_Cr1"]
    names_l = list(names)
    keep_geo = [j for j, n in enumerate(names_l) if n not in LANDSAT]
    print(f"Geophysics-only run with {len(keep_geo)} of {B} layers:", [names_l[j] for j in keep_geo])

    GEO_MODELS = list(LABEL_MODELS) + list(BENCH)
    o_geo = cv_eval(GEO_MODELS, cols=keep_geo)[0]                # same folds and tuning protocol as Stage 3.1

    rows = []
    for n in GEO_MODELS:
        d = o_geo[n] - oof[n]                                     # paired difference on the same held-out occurrences
        dist = block_boot(d, g_pos, np.mean, return_dist=True)
        ci_all, ci_geo = block_boot(oof[n], g_pos, np.mean), block_boot(o_geo[n], g_pos, np.mean)
        rows.append({"Model": n,
                     "AUC 16 layers": oof[n].mean(), "16 CI low": ci_all[0], "16 CI high": ci_all[1],
                     "AUC 10 geophysical layers": o_geo[n].mean(), "10 CI low": ci_geo[0], "10 CI high": ci_geo[1],
                     "Difference (10 - 16)": d.mean(), "Diff CI low": np.nanpercentile(dist, 2.5),
                     "Diff CI high": np.nanpercentile(dist, 97.5), "Bootstrap p": boot_p(dist),
                     "Top 10% capture, 16 layers": np.mean(1 - oof[n] <= 0.10),
                     "Top 10% capture, 10 layers": np.mean(1 - o_geo[n] <= 0.10)})
    ls_tab = pd.DataFrame(rows)
    ls_tab["BH q"] = bh(ls_tab["Bootstrap p"].clip(lower=1.0 / N_BOOT))
    ls_tab["Holm p"] = holm(ls_tab["Bootstrap p"].clip(lower=1.0 / N_BOOT))

    # ---- 2. Bagging-PU refitted on all occurrences with the ten geophysical layers, mapped over every cell ----
    cls_, grid_ = MODELS["Bagging-PU"]
    Xp_g, Xbg_g, Xev_g = Xp[:, keep_geo], Xbg[:, keep_geo], Xev[:, keep_geo]
    prm_ = tune(cls_, grid_, Xp_g, g_pos, "Bagging-PU", Xbg_g, Xev_g)[0] if grid_ else {}
    m_geo = cls_(**prm_).fit(Xp_g, Xbg_g)
    sc_ = np.concatenate([m_geo.score(S(X_all[i:i + 100000])[:, keep_geo]) for i in range(0, N_CELLS, 100000)])
    bpu_geo_pct = (rankdata(sc_, method="average") / N_CELLS).astype("float32")   # same scaling as the Stage 4.1 maps
    smp = np.random.default_rng(RANDOM_STATE).choice(N_CELLS, size=min(50000, N_CELLS), replace=False)
    rho_bpu = spearmanr(pct_full["Bagging-PU"][smp], bpu_geo_pct[smp]).correlation
    ls_tab["Map rank correlation 16 vs 10 layers"] = np.where(ls_tab.Model == "Bagging-PU", rho_bpu, np.nan)

    ls_tab.to_csv(OUT / "tables" / "T28_landsat_sensitivity.csv", index=False)
    write_tif(OUT / "rasters" / f"{AREA_SLUG}_BaggingPU_geophysics_only_percentile.tif", bpu_geo_pct)
    print(f"Bagging-PU map, 16 versus 10 layers: Spearman rho = {rho_bpu:.3f}")
    display(ls_tab[["Model", "AUC 16 layers", "AUC 10 geophysical layers", "Difference (10 - 16)",
                    "Diff CI low", "Diff CI high", "Bootstrap p", "Holm p"]].round(3))


def stage_6_6_cluster_zone_auc():
    """STAGE 6.6  CLUSTER-ZONE AUC (IS THE MODEL MORE THAN A CLUSTER FINDER?)
    What it does : builds a reference zone around the known occurrences (convex hull of all occurrence cells plus a
                   ZONE_BUFFER_M buffer, defined without any model output), refits the label-using models and the two
                   benchmarks in each spatial fold, and ranks every held-out occurrence against all other cells of that
                   zone only. 0.5 means no better than a random cell close to the known occurrences.
    Produces     : T29_cluster_zone_AUC.csv (zone AUC with 95% interval, top 10% capture, the whole-area AUC for
                   comparison, and paired differences against the random forest).
    Time         : similar to Stage 6.4 (several minutes).
    """
    global CZ_MODELS, MplPath, MultiPoint, Xz, ZONE_BUFFER_M, c_te, c_z, cc_
    global cell_km2, ci_, cls, ctx, cx_, cy_, cz, d
    global dist, grid, has_p, in_zone, k, m, n, p
    global prm, r, ref, rows_z, rr_, s_te, s_z, t0
    global tab_z, te, te_pct_k, tr, z_pct_k, zone_poly
    from matplotlib.path import Path as MplPath
    from shapely.geometry import MultiPoint

    ZONE_BUFFER_M = 2500                                   # half the 5 km block size

    # ---- 1. The reference zone: hull of the occurrence cells plus the buffer ----
    zone_poly = MultiPoint([tuple(p) for p in pos_xy]).convex_hull.buffer(ZONE_BUFFER_M)
    rr_, cc_ = np.divmod(flat_idx, W)                          # row and column of every valid cell
    cx_ = transform.c + (cc_ + 0.5) * transform.a
    cy_ = transform.f + (rr_ + 0.5) * transform.e
    in_zone = MplPath(np.asarray(zone_poly.exterior.coords)).contains_points(np.c_[cx_, cy_])
    in_zone[pos_ids] = False                                   # occurrence cells are never their own reference
    Xz = S(X_all[in_zone])
    cell_km2 = abs(transform.a * transform.e) / 1e6
    print(f"Cluster zone: {in_zone.sum():,} reference cells, {in_zone.sum() * cell_km2:.1f} km2 "
          f"({100 * in_zone.mean():.1f}% of the valid area)")

    # ---- 2. Spatial cross-validation, ranking held-out occurrences within the zone ----
    CZ_MODELS = list(LABEL_MODELS) + list(BENCH)
    cz = {n: np.full(N_POS, np.nan) for n in CZ_MODELS + ["Consensus"]}
    for k, (tr, te) in enumerate(folds):
        t0 = time.time()
        ctx = {"pos_xy": pos_xy[tr], "Xn": Xn[fold_neg != k] if N_NEG else None}
        z_pct_k, te_pct_k = [], []
        for n in CZ_MODELS:
            cls, grid = MODELS[n]
            prm = tune(cls, grid, Xp[tr], g_pos[tr], n)[0] if grid else {}
            m = cls(**prm).fit(Xp[tr], Xbg, ctx)
            s_z, s_te = m.score(Xz), m.score(Xp[te])
            ref = np.sort(s_z)
            cz[n][te] = percentile_vs(s_te, ref)                # share of the zone ranked below each occurrence
            if n in LABEL_MODELS:
                z_pct_k.append(percentile_vs(s_z, ref)); te_pct_k.append(cz[n][te])
        c_z, c_te = np.mean(z_pct_k, axis=0), np.mean(te_pct_k, axis=0)   # consensus = mean zone percentile
        cz["Consensus"][te] = percentile_vs(c_te, np.sort(c_z))
        print(f"Cluster zone, fold {k + 1}/{K} done in {time.time() - t0:.0f}s")

    # ---- 3. Summary and paired comparison with the random forest ----
    rows_z = []
    for n, p in cz.items():
        ci_ = block_boot(p, g_pos, np.mean)
        r = {"Model": n, "Cluster-zone AUC": p.mean(), "CI low": ci_[0], "CI high": ci_[1],
             "Zone top 10% capture": np.mean(1 - p <= 0.10),
             "Whole-area AUC": oof[n].mean() if n in oof else np.nan}
        if n != "RF benchmark":
            d = p - cz["RF benchmark"]
            dist = block_boot(d, g_pos, np.mean, return_dist=True)
            r.update({"Difference vs RF": d.mean(), "Diff CI low": np.nanpercentile(dist, 2.5),
                      "Diff CI high": np.nanpercentile(dist, 97.5), "Bootstrap p": boot_p(dist)})
        rows_z.append(r)
    tab_z = pd.DataFrame(rows_z)
    has_p = tab_z["Bootstrap p"].notna()
    tab_z.loc[has_p, "Holm p"] = holm(tab_z.loc[has_p, "Bootstrap p"].clip(lower=1.0 / N_BOOT))
    tab_z["Zone reference cells"] = int(in_zone.sum())
    tab_z["Zone area km2"] = round(in_zone.sum() * cell_km2, 1)
    tab_z["Zone buffer m"] = ZONE_BUFFER_M
    tab_z.to_csv(OUT / "tables" / "T29_cluster_zone_AUC.csv", index=False)
    print("\nCluster-zone AUC (0.5 = no better than a random cell near the known occurrences)")
    display(tab_z[["Model", "Cluster-zone AUC", "CI low", "CI high", "Whole-area AUC", "Zone top 10% capture",
                   "Difference vs RF", "Holm p"]].round(3))


def stage_6_7_anomaly_premise():
    """STAGE 6.7  WHY DO THE ANOMALY DETECTORS FAIL? (ANOMALY-SCORE DISTRIBUTIONS)
    What it does : compares how anomalous the occurrence cells, the non-occurrence points and ordinary ground (the
                   20,000-cell evaluation background) look to (1) the isolation forest, (2) the autoencoder and (3) a
                   model-free check, the Mahalanobis distance from the centre of the background. It also measures, for
                   every layer, how close the occurrences sit to the middle of that layer's distribution over the map.
    Needs        : Stages 0 to 2. The two detectors are taken from Stage 4.1 if it was run in this session, otherwise
                   they are refitted here on the same background sample (identical models, a few seconds).
    Produces     : T30_anomaly_score_distributions.csv, T30a_layer_centrality.csv, and the arrays used by Fig. 4.
    """
    global an_tab, anom, bh, by_g, c_bg, c_occ, cen_rows, cen_tab
    global det, g, groups, icov_, j, m, mahal, mannwhitneyu
    global mu_, n, p, pct, ref, rows, v
    from scipy.stats import mannwhitneyu
    if "bh" not in globals():                                  # Benjamini and Hochberg correction (Stage 3.3b)
        def bh(p):
            p = np.asarray(p, float); n = len(p); o = np.argsort(p)
            q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
            out = np.empty(n); out[o] = np.minimum(q, 1); return out

    # ---- 1. The two anomaly detectors (fitted on the background only, no labels) ----
    det = {}
    for n in ("Isolation Forest", "Autoencoder"):
        det[n] = final[n] if ("final" in globals() and n in final) else MODELS[n][0]().fit(Xp, Xbg)

    # ---- 2. A model-free measure of unusualness: Mahalanobis distance from the background centre ----
    mu_ = Xbg.mean(axis=0); icov_ = np.linalg.pinv(np.cov(Xbg, rowvar=False))
    def mahal(X):
        d = X - mu_
        return np.sqrt(np.einsum("ij,jk,ik->i", d, icov_, d))

    groups = {"Occurrence cells": Xp, "Non-occurrence points": Xn, "Evaluation background": Xev}
    anom = {m: {g: f(X) for g, X in groups.items()} for m, f in
            [("Isolation forest score", det["Isolation Forest"].score), ("Autoencoder error", det["Autoencoder"].score),
             ("Mahalanobis distance", mahal)]}

    rows = []
    for m, by_g in anom.items():
        ref = np.sort(by_g["Evaluation background"])
        for g, v in by_g.items():
            pct = percentile_vs(v, ref)                  # share of ordinary ground that is LESS anomalous
            p = mannwhitneyu(v, by_g["Evaluation background"]).pvalue if g != "Evaluation background" else np.nan
            rows.append({"Measure": m, "Group": g, "n": len(v), "Median": np.median(v),
                         "Q1": np.percentile(v, 25), "Q3": np.percentile(v, 75),
                         "Median anomaly percentile": np.median(pct), "Mean anomaly percentile": pct.mean(),
                         "Share in most anomalous 10%": np.mean(pct >= 0.9), "Mann-Whitney p vs background": p})
    an_tab = pd.DataFrame(rows)
    an_tab.to_csv(OUT / "tables" / "T30_anomaly_score_distributions.csv", index=False)

    # ---- 3. Which layers make the occurrences 'common'? Centrality = 1 at the map median, 0 at the extremes ----
    cen_rows = []
    for j, n in enumerate(names):
        ref = np.sort(Xev[:, j])
        c_occ = 1 - 2 * np.abs(percentile_vs(Xp[:, j], ref) - 0.5)
        c_bg = 1 - 2 * np.abs(percentile_vs(Xev[:, j], ref) - 0.5)
        cen_rows.append({"Layer": n, "Occurrence median z": np.median(Xp[:, j]),
                         "Occurrence mean centrality": c_occ.mean(), "Background mean centrality": c_bg.mean(),
                         "Mann-Whitney p": mannwhitneyu(c_occ, c_bg).pvalue})
    cen_tab = pd.DataFrame(cen_rows)
    cen_tab["BH q"] = bh(cen_tab["Mann-Whitney p"].values)
    cen_tab = cen_tab.sort_values("Occurrence mean centrality", ascending=False)
    cen_tab.to_csv(OUT / "tables" / "T30a_layer_centrality.csv", index=False)

    print("How anomalous do the groups look? (anomaly percentile 0.5 = like an ordinary cell, 1 = most anomalous)")
    display(an_tab[["Measure", "Group", "n", "Median anomaly percentile", "Share in most anomalous 10%",
                    "Mann-Whitney p vs background"]].round(4))
    print("Layer centrality (0.5 is expected for a random cell; higher means the occurrences sit nearer the map median)")
    display(cen_tab.round(3))


def stage_7_1_occurrences_per_domain():
    """STAGE 7.1  OCCURRENCES PER TECTONIC DOMAIN (check only)
    What it does : joins the occurrences to the geology polygons and counts them per domain, with each domain's share
                   of the map. Use it to confirm the two domains named in TERRANE_MERGE_PREFIXES (Stage 0.1).
    """
    global _area, _fields, _g, _j, _occ, f, n, v
    _g = gpd.read_file(GEOLOGY_FILE).to_crs(crs)
    _occ = gpd.GeoDataFrame(geometry=gpd.points_from_xy(pos_xy[:, 0], pos_xy[:, 1]), crs=crs)
    _fields = [f for f in [TERRANE_FIELD, "SUB_DOMAIN"] if f in _g.columns]   # SUB_DOMAIN is optional
    _j = gpd.sjoin(_occ, _g[_fields + [GEOLOGY_FIELD, "geometry"]], how="left", predicate="within")
    for f in _fields:
        print(f"\n{f}: occurrences per value (area share of the map in brackets)")
        _area = _g.assign(a=_g.area).groupby(_g[f].fillna("<blank>"))["a"].sum()
        for v, n in _j[f].fillna("<blank>").value_counts().items():
            print(f"  {v:45s} {n:4d}   ({_area.get(v, 0) / _area.sum() * 100:4.1f} % of area)")


def stage_7_2_transfer_between_domains():
    """STAGE 7.2  MODULE A. TRANSFER BETWEEN DOMAINS
    What it does : assigns every cell to a domain, trains each model in one domain, scores it in the other, and compares
                   the result with cross-validation inside the target domain.
    Produces     : terr (domain of every cell), trans and within (held-out percentiles), tr_tab, tr_pair,
                   T21_terrane_transfer.csv, T21a_transfer_selected_hyperparameters.csv and
                   T22_transfer_paired_vs_benchmarks.csv. Drawn in Stage 8 (Fig. S3).
    Check        : the first printed lines must list two domains with at least MIN_OCC_PER_TERRANE occurrence cells each.
    Time         : several minutes.
    Build the merge table for the two gold-bearing domains from the prefixes set in Stage 0
    """
    global TERRANE_MERGE, TERR_NAMES, TR_MODELS, _, _merge, _vals, b_, bt
    global code_, cons_n, cons_o, cref, cx_, d, dd, directions
    global dname, ev_pct, ev_t, evp, fit_in, fl_t, gap_dist, gd
    global gneg_t, gt, hold_neg, i_, k, keep, known, kt
    global m, miss, n, neg_k, neg_pct, neg_src, occ_pct, ok
    global okn, pm, prm, prm_rows, pt, pw, ref, region_negatives
    global roc_auc_score, rows_p, rows_t, s_ev, src, src_idx, t0, t_bg
    global t_ev, t_neg, t_pos, te, te_blocks, terr, tg, tgrid
    global tgt, tgt_idx, tn, tneg_idx, tr, tr_idx, tr_pair, tr_tab
    global trans, units_, vals, w_neg, w_occ, within, wn
    if TERRANE_FILE and TERRANE_MERGE_PREFIXES:
        _vals = gpd.read_file(TERRANE_FILE)[TERRANE_FIELD].dropna().astype(str).str.strip().unique()
        TERRANE_MERGE = {v: name for v in _vals for pre, name in TERRANE_MERGE_PREFIXES.items() if v.startswith(pre)}
        print("Domains used:", TERRANE_MERGE)

    from sklearn.metrics import roc_auc_score
    # ---------- 1. terrane of every valid cell ----------
    terr = np.zeros(N_CELLS, dtype=int)
    if TERRANE_FILE:
        tg = gpd.read_file(TERRANE_FILE).to_crs(crs)
        vals = tg[TERRANE_FIELD].where(tg[TERRANE_FIELD].notna()).astype("string").str.strip()
        print(f"{TERRANE_FIELD} values in {Path(TERRANE_FILE).name}:", sorted(vals.dropna().unique()))
        _merge = globals().get("TERRANE_MERGE", {}) or {}
        if _merge:                                   # merge raw values into two terranes, unmapped values are excluded
            vals = vals.map(_merge)
        keep = vals.notna() & tg.geometry.notna()
        tg, vals = tg[keep], vals[keep]
        TERR_NAMES = sorted(vals.unique())
        code_ = {u: i + 1 for i, u in enumerate(TERR_NAMES)}
        tgrid = rasterize([(g, code_[u]) for g, u in zip(tg.geometry, vals)],
                          out_shape=(H, W), transform=transform, fill=0, dtype="int32")
        terr = tgrid.ravel()[flat_idx]; del tgrid
    elif TERRANE_UNITS:
        if geo_full is None:
            raise ValueError("TERRANE_UNITS needs the geology layer (GEOLOGY_FILE). ")
        TERR_NAMES = list(TERRANE_UNITS)
        known = set(unit_names[1:])
        for i_, (tn, units_) in enumerate(TERRANE_UNITS.items(), start=1):
            miss = [u for u in units_ if u not in known]
            if miss:
                raise ValueError(f"Units {miss} of {tn} are not in the geology. Units found: {sorted(known)}")
            terr[np.isin(unit_names[geo_full], units_)] = i_
    elif TERRANE_SPLIT_X is not None:
        TERR_NAMES = list(TERRANE_SPLIT_NAMES)
        cx_ = cell_xy(rows_all, cols_all)[0]
        terr = np.where(cx_ < TERRANE_SPLIT_X, 1, 2)
    else:
        raise ValueError("Set TERRANE_FILE, TERRANE_UNITS or TERRANE_SPLIT_X in the configuration cell. "
                         f"Geological units found: {list(unit_names[1:]) if geo_full is not None else 'no geology loaded'}")
    if len(TERR_NAMES) != 2:
        raise ValueError(f"Exactly two terranes are needed, found {TERR_NAMES}")
    t_pos, t_bg, t_ev = terr[pos_ids], terr[bg_train], terr[bg_eval]
    t_neg = terr[neg_ids] if N_NEG else np.array([], int)
    for i_, tn in enumerate(TERR_NAMES, start=1):
        print(f"{tn:20s} area {np.mean(terr == i_) * 100:5.1f} %   occurrence cells {np.sum(t_pos == i_):4d}   "
              f"{NEG_LABEL.lower()} {np.sum(t_neg == i_):4d}   blocks {len(np.unique(g_pos[t_pos == i_]))}")
    print(f"Cells in neither terrane: {np.sum(terr == 0)} ({np.mean(terr == 0) * 100:.1f} %), excluded from Modules A and B")
    if min(np.sum(t_pos == 1), np.sum(t_pos == 2)) < MIN_OCC_PER_TERRANE:
        raise ValueError(f"Each terrane needs at least {MIN_OCC_PER_TERRANE} occurrence cells.")

    # ---------- 2. helpers ----------
    def region_negatives(src, pos_idx):
        """Benchmark negatives of a region: its non-occurrence points, or buffer-sampled background cells."""
        if N_NEG and np.sum(t_neg == src) >= 5:
            return Xn[t_neg == src]
        cand = np.flatnonzero(t_bg == src)
        d_ = cKDTree(pos_xy[pos_idx]).query(bg_train_xy[cand])[0] * M_PER_UNIT
        pool = cand[d_ > NEG_BUFFER_M]
        return Xbg[np.random.default_rng(RANDOM_STATE).choice(pool, size=min(len(pos_idx), len(pool)), replace=False)]

    def fit_in(n, pos_idx, region, neg_X):
        """Fit model n on the occurrences pos_idx and the background of one region, tuning inside it."""
        cls, grid = MODELS[n]
        bg_r, ev_r = Xbg[t_bg == region], Xev[t_ev == region]
        if not cls.uses_labels:
            return cls().fit(Xp[pos_idx], bg_r), {}
        prm = {}
        if grid:
            if len(np.unique(g_pos[pos_idx])) >= 2:
                prm = tune(cls, grid, Xp[pos_idx], g_pos[pos_idx], n, bg_r, ev_r)[0]
            else:
                prm = grid[len(grid) // 2]
        ctx = {"pos_xy": pos_xy[pos_idx], "Xn": None, "Xneg": neg_X}
        return cls(**prm).fit(Xp[pos_idx], bg_r, ctx), prm

    TR_MODELS = [n for n in MODELS]
    directions = [(1, 2), (2, 1)]
    trans, within, prm_rows = {}, {}, []
    for src, tgt in directions:
        dname = f"{TERR_NAMES[src-1]} to {TERR_NAMES[tgt-1]}"
        src_idx, tgt_idx = np.flatnonzero(t_pos == src), np.flatnonzero(t_pos == tgt)
        ev_t = Xev[t_ev == tgt]; tneg_idx = np.flatnonzero(t_neg == tgt) if N_NEG else np.array([], int)
        t0 = time.time()
        # transferred models: trained on the whole source terrane
        neg_src = region_negatives(src, src_idx)
        ev_pct, occ_pct, neg_pct = {}, {}, {}
        for n in TR_MODELS:
            m, prm = fit_in(n, src_idx, src, neg_src)
            prm_rows.append({"Direction": dname, "Model": n, **prm})
            s_ev = m.score(ev_t); ref = np.sort(s_ev)
            ev_pct[n] = percentile_vs(s_ev, ref); occ_pct[n] = percentile_vs(m.score(Xp[tgt_idx]), ref)
            neg_pct[n] = percentile_vs(m.score(Xn[tneg_idx]), ref) if len(tneg_idx) else np.array([])
        cref = np.sort(np.mean([ev_pct[n] for n in LABEL_MODELS], axis=0))
        occ_pct["Consensus"] = percentile_vs(np.mean([occ_pct[n] for n in LABEL_MODELS], axis=0), cref)
        neg_pct["Consensus"] = percentile_vs(np.mean([neg_pct[n] for n in LABEL_MODELS], axis=0), cref) if len(tneg_idx) else np.array([])
        trans[dname] = (occ_pct, neg_pct)
        # within-target spatial CV on the target occurrences
        gt = g_pos[tgt_idx]; kt = min(N_FOLDS, len(np.unique(gt)))
        if kt < 3:
            print(f"{dname}: only {len(np.unique(gt))} occupied blocks in the target, within-target CV skipped")
            within[dname] = None; continue
        fl_t = list(GroupKFold(n_splits=kt).split(gt, groups=gt))
        w_occ = {n: np.full(len(tgt_idx), np.nan) for n in TR_MODELS + ["Consensus"]}
        w_neg = {n: np.full(len(tneg_idx), np.nan) for n in TR_MODELS + ["Consensus"]}
        gneg_t = g_neg[tneg_idx] if len(tneg_idx) else np.array([], int)
        for k, (tr, te) in enumerate(fl_t):
            tr_idx = tgt_idx[tr]; te_blocks = np.unique(gt[te])
            hold_neg = np.isin(gneg_t, te_blocks)
            if N_NEG and np.sum(~hold_neg) >= 5:
                neg_k = Xn[tneg_idx[~hold_neg]]
            else:
                neg_k = region_negatives(tgt, tr_idx)
            evp, cons_o, cons_n = [], [], []
            for n in TR_MODELS:
                m, _ = fit_in(n, tr_idx, tgt, neg_k)
                s_ev = m.score(ev_t); ref = np.sort(s_ev)
                w_occ[n][te] = percentile_vs(m.score(Xp[tgt_idx[te]]), ref)
                if hold_neg.any():
                    w_neg[n][hold_neg] = percentile_vs(m.score(Xn[tneg_idx[hold_neg]]), ref)
                if n in LABEL_MODELS:
                    evp.append(percentile_vs(s_ev, ref)); cons_o.append(w_occ[n][te])
                    if hold_neg.any(): cons_n.append(w_neg[n][hold_neg])
            cref = np.sort(np.mean(evp, axis=0))
            w_occ["Consensus"][te] = percentile_vs(np.mean(cons_o, axis=0), cref)
            if hold_neg.any():
                w_neg["Consensus"][hold_neg] = percentile_vs(np.mean(cons_n, axis=0), cref)
        within[dname] = (w_occ, w_neg)
        print(f"{dname}: transfer and {kt}-fold within-target CV done in {time.time()-t0:.0f}s")
    pd.DataFrame(prm_rows).to_csv(OUT / "tables" / "T21a_transfer_selected_hyperparameters.csv", index=False)

    # ---------- 3. transfer table with block-bootstrap intervals ----------
    rows_t, gap_dist = [], {}
    for src, tgt in directions:
        dname = f"{TERR_NAMES[src-1]} to {TERR_NAMES[tgt-1]}"
        tgt_idx = np.flatnonzero(t_pos == tgt); gt = g_pos[tgt_idx]
        tneg_idx = np.flatnonzero(t_neg == tgt) if N_NEG else np.array([], int)
        occ_pct, neg_pct = trans[dname]
        for n in TR_MODELS + ["Consensus"]:
            pt = occ_pct[n]; bt = block_boot(pt, gt, np.mean, return_dist=True)
            d = {"Direction": dname, "Way": way_of.get(n, n), "Model": n, "Target occurrence cells": len(pt),
                 "Transfer AUC (presence-bg)": pt.mean(), "Transfer CI low": np.nanpercentile(bt, 2.5),
                 "Transfer CI high": np.nanpercentile(bt, 97.5), "Transfer top 10% capture": np.mean(1 - pt <= 0.10)}
            if len(tneg_idx):
                d[f"Transfer AUC vs {NEG_LABEL.lower()}"] = roc_auc_score(np.r_[np.ones(len(pt)), np.zeros(len(tneg_idx))], np.r_[pt, neg_pct[n]])
            if within[dname] is not None:
                pw = within[dname][0][n]; ok = ~np.isnan(pw)
                gd = block_boot(pw[ok] - pt[ok], gt[ok], np.mean, return_dist=True); gap_dist[(dname, n)] = gd
                d.update({"Within-target AUC": np.nanmean(pw), "Within-target top 10% capture": np.nanmean(1 - pw[ok] <= 0.10),
                          "Transfer gap": np.mean(pw[ok] - pt[ok]), "Gap CI low": np.nanpercentile(gd, 2.5),
                          "Gap CI high": np.nanpercentile(gd, 97.5), "Gap bootstrap p": boot_p(gd)})
                if len(tneg_idx):
                    wn = within[dname][1][n]; okn = ~np.isnan(wn)
                    if okn.sum() >= 3:
                        d[f"Within-target AUC vs {NEG_LABEL.lower()}"] = roc_auc_score(
                            np.r_[np.ones(ok.sum()), np.zeros(okn.sum())], np.r_[pw[ok], wn[okn]])
            rows_t.append(d)
    tr_tab = pd.DataFrame(rows_t)
    if "Gap bootstrap p" in tr_tab:
        pm = tr_tab["Gap bootstrap p"].clip(lower=1.0 / N_BOOT)
        ok = pm.notna()
        tr_tab.loc[ok, "Gap BH q"] = bh(pm[ok].values); tr_tab.loc[ok, "Gap Holm p"] = holm(pm[ok].values)
    tr_tab.to_csv(OUT / "tables" / "T21_terrane_transfer.csv", index=False)
    display(tr_tab.round(3))

    # ---------- 4. paired comparison of transferred AUC: each model versus each benchmark ----------
    rows_p = []
    for src, tgt in directions:
        dname = f"{TERR_NAMES[src-1]} to {TERR_NAMES[tgt-1]}"
        gt = g_pos[t_pos == tgt]; occ_pct = trans[dname][0]
        for b_ in BENCH:
            for n in TR_MODELS + ["Consensus"]:
                if n == b_: continue
                dd = block_boot(occ_pct[n] - occ_pct[b_], gt, np.mean, return_dist=True)
                rows_p.append({"Direction": dname, "Benchmark": b_, "Model": n,
                               "Transfer AUC difference": np.mean(occ_pct[n] - occ_pct[b_]),
                               "95% CI low": np.nanpercentile(dd, 2.5), "95% CI high": np.nanpercentile(dd, 97.5),
                               "Bootstrap p": boot_p(dd)})
    tr_pair = pd.DataFrame(rows_p)
    tr_pair["BH q"] = bh(tr_pair["Bootstrap p"].clip(lower=1.0 / N_BOOT)); tr_pair["Holm p"] = holm(tr_pair["Bootstrap p"].clip(lower=1.0 / N_BOOT))
    tr_pair.to_csv(OUT / "tables" / "T22_transfer_paired_vs_benchmarks.csv", index=False)
    display(tr_pair[tr_pair.Benchmark == BASELINE].round(3))


def stage_7_3_transfer_diagnostics():
    """STAGE 7.3  MODULE B. DIAGNOSING TRANSFER
    What it does : measures the envelope shift and the occurrence-signature shift between domains, and compares
                   transferred with locally fitted maps.
    Produces     : maps_ (transferred and local maps), T23a_transfer_envelope_shift.csv,
                   T23b_occurrence_signature_by_terrane.csv and T24_transferred_vs_local_maps.csv.
                   The maps are drawn in Stage 8 (Fig. S4).
    """
    global _, a_, b_, cells_t, d, dname, env_tab, full_
    global hi, j, jacc, lab_, lo, m_lo, m_tr, mannwhitneyu
    global map_tab, maps_, n, nm, occ_t, out_ev, out_oc, p_lo
    global p_tr, rows_e, rows_m, rows_s, s_lo, s_tr, sd_, sig_tab
    global spearmanr, src, tgt, top_mask, v_
    from scipy.stats import mannwhitneyu, spearmanr
    # ---------- envelope and signature shift ----------
    rows_e = []
    for src, tgt in directions:
        dname = f"{TERR_NAMES[src-1]} to {TERR_NAMES[tgt-1]}"
        lo, hi = Xp[t_pos == src].min(0), Xp[t_pos == src].max(0)
        out_ev = (Xev[t_ev == tgt] < lo) | (Xev[t_ev == tgt] > hi)
        out_oc = (Xp[t_pos == tgt] < lo) | (Xp[t_pos == tgt] > hi)
        d = {"Direction": dname, "Target cells outside source envelope (%)": 100 * out_ev.any(1).mean(),
             "Target occurrences outside source envelope (%)": 100 * out_oc.any(1).mean()}
        for j, nm in enumerate(names):
            d[f"{nm} outside (% of target cells)"] = 100 * out_ev[:, j].mean()
        rows_e.append(d)
    env_tab = pd.DataFrame(rows_e)
    rows_s = []
    a_, b_ = Xp[t_pos == 1], Xp[t_pos == 2]
    for j, nm in enumerate(names):
        sd_ = np.sqrt((a_[:, j].var(ddof=1) + b_[:, j].var(ddof=1)) / 2)
        rows_s.append({"Predictor": nm, f"Median z, {TERR_NAMES[0]}": np.median(a_[:, j]), f"Median z, {TERR_NAMES[1]}": np.median(b_[:, j]),
                       "Standardised mean difference": (a_[:, j].mean() - b_[:, j].mean()) / sd_ if sd_ > 0 else np.nan,
                       "Mann-Whitney p": mannwhitneyu(a_[:, j], b_[:, j], alternative="two-sided").pvalue})
    sig_tab = pd.DataFrame(rows_s)
    sig_tab["BH q"] = bh(sig_tab["Mann-Whitney p"].values)
    env_tab.to_csv(OUT / "tables" / "T23a_transfer_envelope_shift.csv", index=False)
    sig_tab.to_csv(OUT / "tables" / "T23b_occurrence_signature_by_terrane.csv", index=False)
    display(env_tab.round(1)); display(sig_tab.round(3))

    # ---------- transferred versus local maps ----------
    def top_mask(v, q=0.90):
        return v >= np.quantile(v, q)
    def jacc(a, b):
        return np.sum(a & b) / max(np.sum(a | b), 1)
    rows_m, maps_ = [], {}
    for n in TRANSFER_MAP_MODELS:
        for src, tgt in directions:
            dname = f"{TERR_NAMES[src-1]} to {TERR_NAMES[tgt-1]}"
            cells_t = np.flatnonzero(terr == tgt)
            m_tr, _ = fit_in(n, np.flatnonzero(t_pos == src), src, region_negatives(src, np.flatnonzero(t_pos == src)))
            m_lo, _ = fit_in(n, np.flatnonzero(t_pos == tgt), tgt, region_negatives(tgt, np.flatnonzero(t_pos == tgt)))
            s_tr = np.concatenate([m_tr.score(S(X_all[cells_t[i:i + CHUNK]])) for i in range(0, len(cells_t), CHUNK)])
            s_lo = np.concatenate([m_lo.score(S(X_all[cells_t[i:i + CHUNK]])) for i in range(0, len(cells_t), CHUNK)])
            p_tr = rankdata(s_tr) / len(s_tr); p_lo = rankdata(s_lo) / len(s_lo)
            occ_t = np.searchsorted(cells_t, pos_ids[t_pos == tgt])
            rows_m.append({"Model": n, "Direction": dname, "Spearman, transferred vs local": spearmanr(p_tr, p_lo)[0],
                           "Jaccard top 10%": jacc(top_mask(p_tr), top_mask(p_lo)),
                           "Target occurrences in top 10%, transferred": np.mean(p_tr[occ_t] >= 0.90),
                           "Target occurrences in top 10%, local fit": np.mean(p_lo[occ_t] >= 0.90)})
            for lab_, v_ in [("transferred", p_tr), ("local", p_lo)]:
                full_ = np.full(N_CELLS, np.nan, dtype="float32"); full_[cells_t] = v_
                maps_.setdefault((n, lab_), np.full(N_CELLS, np.nan, dtype="float32"))[cells_t] = v_
    for (n, lab_), v_ in maps_.items():
        write_tif(OUT / "rasters" / f"{AREA_SLUG}_{n.replace(' ', '_').replace('-', '')}_{lab_}_by_terrane_percentile.tif", v_)
    map_tab = pd.DataFrame(rows_m)
    map_tab.to_csv(OUT / "tables" / "T24_transferred_vs_local_maps.csv", index=False)
    display(map_tab.round(3))


def stage_7_4_transfer_gap_by_family():
    """STAGE 7.4  DIFFERENCE IN TRANSFER GAP BETWEEN MODEL FAMILIES
    What it does : paired block-bootstrap test of the gap difference for every contrast-based / one-class pair, plus
                   the family means, with Benjamini and Hochberg and Holm corrections.
    Produces     : T25_transfer_gap_differences.csv.
    """
    global CONTRAST, ONE_CLASS, c, d_, dist, dname, gap, gt
    global o, ok, pa, pairs, roc_auc_score, rows_a, src, tab_a
    global tgt, tgt_idx
    from sklearn.metrics import roc_auc_score

    # ---------- A. paired block bootstrap of differences in transfer gap ----------
    ONE_CLASS = ["OC-SVM", "GMM density"]
    CONTRAST  = ["Bagging-PU", "Elkan-Noto RF", "MaxEnt", "RF benchmark"]
    rows_a = []
    for src, tgt in directions:
        dname = f"{TERR_NAMES[src-1]} to {TERR_NAMES[tgt-1]}"
        if within[dname] is None:
            continue
        tgt_idx = np.flatnonzero(t_pos == tgt); gt = g_pos[tgt_idx]
        gap = {n: within[dname][0][n] - trans[dname][0][n] for n in ONE_CLASS + CONTRAST}
        pairs = [(c, o) for c in CONTRAST for o in ONE_CLASS]
        pairs.append(("Mean of contrast-based", "Mean of one-class"))
        gap["Mean of contrast-based"] = np.mean([gap[c] for c in CONTRAST], axis=0)
        gap["Mean of one-class"] = np.mean([gap[o] for o in ONE_CLASS], axis=0)
        for c, o in pairs:
            d_ = gap[c] - gap[o]; ok = np.isfinite(d_)
            dist = block_boot(d_[ok], gt[ok], np.mean, return_dist=True)
            rows_a.append({"Direction": dname, "Contrast-based": c, "One-class": o,
                           "Gap difference": np.mean(d_[ok]), "95% CI low": np.nanpercentile(dist, 2.5),
                           "95% CI high": np.nanpercentile(dist, 97.5), "Bootstrap p": boot_p(dist)})
    tab_a = pd.DataFrame(rows_a)
    pa = tab_a["Bootstrap p"].clip(lower=1.0 / N_BOOT)
    tab_a["BH q"] = bh(pa.values); tab_a["Holm p"] = holm(pa.values)
    tab_a.to_csv(OUT / "tables" / "T25_transfer_gap_differences.csv", index=False)
    print("A. Difference in transfer gap (contrast-based minus one-class); positive = contrast-based loses more")
    display(tab_a.round(3))


def stage_9_1_package_versions():
    """STAGE 9.1  PACKAGE VERSIONS
    What it does : prints the Python and package versions used for this run.
    """
    global _gpd, _mpl, _rio, platform, scipy, sklearn
    import platform, sklearn, scipy, rasterio as _rio, geopandas as _gpd, matplotlib as _mpl
    print("Python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__,
          "| scikit-learn", sklearn.__version__, "| scipy", scipy.__version__, "| rasterio", _rio.__version__,
          "| geopandas", _gpd.__version__, "| matplotlib", _mpl.__version__,
          "| elapid", (elapid.__version__ if HAVE_ELAPID else "not installed"))


def stage_9_2_run_summary():
    """STAGE 9.2  RUN SUMMARY
    What it does : writes the main settings and counts of the run to run_summary.json in OUT_DIR.
    """
    global fh, summary
    summary = {
        "area": AREA_NAME, "predictors": names, "valid cells": int(N_CELLS),
        "cell area m2": round(CELL_AREA_KM2 * 1e6, 2), "occurrence cells": int(N_POS),
        f"{NEG_LABEL.lower()} (benchmark negatives, cells)": int(N_NEG),
        "measured-low cells (independent validation)": int(N_LOW), "spatial folds": int(K),
        "block size m": BLOCK_SIZE_M, "background train": int(len(bg_train)), "background eval": int(len(bg_eval)),
        "maxent backend": ("elapid " + elapid.__version__) if HAVE_ELAPID else "IWLR fallback",
        "Elkan-Noto c": round(en.c, 4), "targets": int(N_T),
        "targets by tier": {k: int(v) for k, v in T.Tier.value_counts().items()} if N_T else {}, "runtime minutes": round((time.time() - T0) / 60, 1),
    }
    with open(OUT / "run_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    display(perf.sort_values("AUC (presence-bg)", ascending=False).round(3))


def stage_9_3_where_are_my_outputs():
    """STAGE 9.3  WHERE ARE MY OUTPUTS?
    What it does : lists every file written by the workflow.
    """
    global f, files, sub
    print("All outputs are in:", OUT.resolve())
    for sub in ["tables", "figures", "figures_tiff_submission", "rasters", "targets"]:
        files = sorted((OUT / sub).glob("*")) if (OUT / sub).exists() else []
        print(f"\n{sub} ({len(files)} files)")
        for f in files:
            print("  ", f.name)



ANALYSIS_STAGES = [
    stage_0_2_setup,
    stage_1_1_load_the_evidential_layers,
    stage_1_2_load_the_points,
    stage_1_3_background_scaling_and_spatial_blocks,
    stage_3_1_spatial_cross_validation,
    stage_3_2a_maxent_setting_sensitivity,
    stage_3_2b_save_the_sensitivity_tables,
    stage_3_3a_performance_table_and_paired_tests,
    stage_3_3b_multiple_testing_correction,
    stage_3_4a_measured_lows,
    stage_3_4b_measured_lows_summary,
    stage_4_1_final_models_and_map_export,
    stage_4_2_map_extent_and_correlation_between_maps,
    stage_4_3_fixed_area_classes,
    stage_4_4_permutation_importance,
    stage_4_5_label_frequency,
    stage_4_6a_uncertainty_and_mess,
    stage_4_6b_extrapolation_by_prospectivity_class,
    stage_4_7a_geology_of_the_prospective_ground,
    stage_4_7b_sampling_by_geological_unit,
    stage_4_7c_lineament_density_by_class,
    stage_4_7d_high_ld_ground_by_unit,
    stage_4_7e_ld_occurrences_vs_non_occurrences,
    stage_4_7f_layer_signature_by_class,
    stage_4_7g_occurrence_comparison_prep,
    stage_4_7h_occurrence_comparison_test,
    stage_5_1_extract_describe_and_rank_the_targets,
    stage_5_2_show_the_key_target_columns,
    stage_6_1_block_size_sensitivity,
    stage_6_2_validation_against_non_occurrence_points,
    stage_6_3_geology_only_baseline,
    stage_6_4_within_unit_auc,
    stage_6_5_landsat_sensitivity,
    stage_6_6_cluster_zone_auc,
    stage_6_7_anomaly_premise,
    stage_7_1_occurrences_per_domain,
    stage_7_2_transfer_between_domains,
    stage_7_3_transfer_diagnostics,
    stage_7_4_transfer_gap_by_family,
]
FINAL_STAGES = [stage_9_1_package_versions, stage_9_2_run_summary, stage_9_3_where_are_my_outputs]

# Values reported in the manuscript (real data). check_against_paper() compares the output tables with these.
EXPECTED = {
    # presence-background AUC under spatial cross-validation (Table 2)
    ("T3_performance_spatialCV", "OC-SVM"): 0.939, ("T3_performance_spatialCV", "GMM density"): 0.941,
    ("T3_performance_spatialCV", "Bagging-PU"): 0.932, ("T3_performance_spatialCV", "Elkan-Noto RF"): 0.918,
    ("T3_performance_spatialCV", "MaxEnt"): 0.899, ("T3_performance_spatialCV", "RF benchmark"): 0.881,
    ("T3_performance_spatialCV", "DT benchmark"): 0.732, ("T3_performance_spatialCV", "Consensus"): 0.945,
    ("T3_performance_spatialCV", "Isolation Forest"): 0.136, ("T3_performance_spatialCV", "Autoencoder"): 0.236,
    # cluster-zone AUC (Table S13)
    ("T29_cluster_zone_AUC", "OC-SVM"): 0.590, ("T29_cluster_zone_AUC", "RF benchmark"): 0.597,
    ("T29_cluster_zone_AUC", "Elkan-Noto RF"): 0.500,
    # transfer gap, plutonic suite to sedimentary basin (Table 4)
    ("T21_terrane_transfer", "OC-SVM"): 0.028, ("T21_terrane_transfer", "GMM density"): 0.030,
    ("T21_terrane_transfer", "RF benchmark"): 0.373, ("T21_terrane_transfer", "Elkan-Noto RF"): 0.316,
    ("T21_terrane_transfer", "Bagging-PU"): 0.204, ("T21_terrane_transfer", "MaxEnt"): 0.181,
}
EXPECTED_TARGETS = 141          # targets delineated from the consensus (Table S2)
_COLUMN = {"T3_performance_spatialCV": "AUC (presence-bg)", "T29_cluster_zone_AUC": "Cluster-zone AUC",
           "T21_terrane_transfer": "Transfer gap"}


def check_against_paper(tol=0.002, out_dir=None):
    """Compare the output tables with the values reported in the manuscript.

    The tolerance covers rounding to three decimals. Deviations are expected on the
    synthetic dataset, and small ones can arise from other package versions.
    """
    tab = Path(out_dir or OUT_DIR) / "tables"
    rows = []
    for (name, model), exp in EXPECTED.items():
        df = pd.read_csv(tab / f"{name}.csv")
        if name == "T21_terrane_transfer":
            df = df[df["Direction"] == "Plutonic suite to Sedimentary basin"]
        got = float(df.loc[df["Model"] == model, _COLUMN[name]].iloc[0])
        rows.append({"Table": name, "Model": model, "Reproduced": round(got, 3), "Paper": exp,
                     "Status": "OK" if abs(got - exp) <= tol else "REVIEW"})
    n_t = len(pd.read_csv(tab / "T14_exploration_targets.csv"))
    rows.append({"Table": "T14_exploration_targets", "Model": "number of targets", "Reproduced": n_t,
                 "Paper": EXPECTED_TARGETS, "Status": "OK" if n_t == EXPECTED_TARGETS else "REVIEW"})
    res = pd.DataFrame(rows)
    print("-" * 70)
    print("CHECK against the published values (tolerance %.3f):" % tol)
    print(res.to_string(index=False))
    print("ALL VALUES REPRODUCED." if (res.Status == "OK").all() else
          "SOME VALUES DIFFER (expected on synthetic data). See the REVIEW rows.")
    print("-" * 70)
    return res


def reproduce_all(figures=True, check=True):
    """Run every stage in order and write all tables, rasters and (optionally) figures to OUT_DIR."""
    if not check_inputs():
        raise FileNotFoundError("Input files are missing. Check the paths in .env.")
    t_start = time.time()
    for f in ANALYSIS_STAGES:
        print("\n" + "=" * 70 + f"\n{f.__name__}\n" + "=" * 70)
        f()
    if figures:
        import figures as _figs
        _figs.make_figures(globals())
    for f in FINAL_STAGES:
        print("\n" + "=" * 70 + f"\n{f.__name__}\n" + "=" * 70)
        f()
    print(f"\nFinished in {(time.time() - t_start) / 60:.1f} min.")
    if check:
        return check_against_paper()


def make_synthetic(out_dir="data", size=300, seed=7):
    """Write a synthetic dataset with the same files and fields as the study data."""
    from make_synthetic_data import main as _make
    _make(size, seed, out_dir)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run the full workflow with the settings in .env.")
    ap.add_argument("--no-figures", action="store_true", help="write tables and rasters only")
    a = ap.parse_args()
    reproduce_all(figures=not a.no_figures)
