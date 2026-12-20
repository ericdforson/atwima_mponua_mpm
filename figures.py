"""
figures.py
==========
Figures of the manuscript and supplementary material, drawn from the results held
by atwima_mpm after its analysis stages have run. Figure numbers in the docstrings
follow the Computers & Geosciences manuscript, and stage_8_4_tiff_export writes
TIFF copies named with those numbers. Figs 1 and 2 (study area, workflow) are not
made by the code.

    import atwima_mpm as mpm, figures
    mpm.reproduce_all(figures=False)
    figures.make_figures()
"""

from __future__ import annotations
import matplotlib
matplotlib.use("Agg")


def _sync(ns=None):
    """Make every result of the analysis stages visible to the figure functions."""
    if ns is None:
        import atwima_mpm
        ns = vars(atwima_mpm)
    globals().update({k: v for k, v in ns.items() if not k.startswith("__")})



def stage_8_1a_figure_settings():
    """STAGE 8.1a  FIGURE SETTINGS
    What it does : applies the 600 dpi setting to every figure saved below, sets the Table S1 order of the layers
                   and defines label_panels, which letters the panels (a), (b), ... in reading order.
    """
    global FIGS, TABLE1_ORDER, ascii_lowercase, label_panels, plt, re
    import matplotlib.pyplot as plt
    plt.rcParams["savefig.dpi"] = FIG_DPI
    FIGS = OUT / "figures"

    import re
    from string import ascii_lowercase

    # Order of the sixteen layers in Table S1 of the manuscript (magnetic, radiometric, then Landsat)
    TABLE1_ORDER = ["RMI_negRTE", "RMI_negRTE_1VD", "RMI_negRTE_TD", "RMI_AS", "RMI_negRTE_LD",
                    "K", "Th", "U", "K_Th", "U_Th",
                    "B4_B3", "B4_B7", "B6_B2", "B6_B7", "FeO_Cr1", "OH_Cr1"]

    def label_panels(fig, min_frac=0.3):
        """Put (a), (b), (c) ... in front of the title of every panel of a figure.

        Reading order is the usual one: left to right along the top row, then the next row down.
        Colour bars, switched-off (empty) panels and small inset axes are skipped, and a figure with
        a single panel is left unchanged. A letter that is already there is replaced, so running a
        cell twice never gives "(a) (a)".
        """
        fig.canvas.draw()                                      # fixes the final position of every panel
        axs = [a for a in fig.get_axes()
               if a.get_visible() and a.axison and a.get_label() != "<colorbar>" and not hasattr(a, "_colorbar")]
        if len(axs) < 2:
            return
        pos = {a: a.get_position() for a in axs}
        big = max(p.width * p.height for p in pos.values())
        axs = [a for a in axs if pos[a].width * pos[a].height >= min_frac * big]   # drop small insets
        if len(axs) < 2:
            return
        axs.sort(key=lambda a: -pos[a].y1)                     # top of the figure first
        tol = 0.5 * min(pos[a].height for a in axs)
        rows = []
        for a in axs:                                          # panels whose tops line up form one row
            if rows and abs(pos[rows[-1][0]].y1 - pos[a].y1) < tol:
                rows[-1].append(a)
            else:
                rows.append([a])
        order = [a for r in rows for a in sorted(r, key=lambda a: pos[a].x0)]
        for k, a in enumerate(order):
            lab = f"({ascii_lowercase[k]})"
            t = a.title if a.title.get_text() else (a._left_title if a._left_title.get_text() else None)
            if t is None:
                a.set_title(lab, loc="left", fontsize=10)
            else:
                t.set_text(lab + " " + re.sub(r"^\([a-z]\)\s*", "", t.get_text()))


def stage_8_1b_prediction_rate_curves():
    """STAGE 8.1b  Fig. S1 (file F2). PREDICTION-RATE CURVES
    What it does : for each learning family, the share of held-out occurrences captured against the share of the map
                   selected, with the random forest for comparison, and the AUC of every model with its 95% interval.
    ---------- F2. prediction-rate curves ----------
    """
    global Image, T_GRID, _g, _geo, _png, _sub, ax, axes
    global best, cap, col, fig, i, ls, members, mk
    global n, pp, styles, ways, wname, yy
    T_GRID = np.linspace(0, 1, 201)
    cap = lambda p: np.array([np.mean(1 - p <= v) for v in T_GRID])
    styles = [("-", "#0072B2", None), ("--", "#D55E00", "o"), (":", "#009E73", "s"), ("-.", "#CC79A7", "^")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    ways = ["1. One-class", "2. PU learning", "3. Presence-background", "4. Unsupervised"]
    for ax, wname in zip(axes.flat[:4], ways):
        members = [n for n in MODELS if way_of[n] == wname]
        for i, n in enumerate(members):
            ls, col, mk = styles[i % 4]
            ax.plot(T_GRID, cap(oof[n]), ls=ls, color=col, marker=mk, markevery=20, ms=4, lw=1.4,
                    label=f"{n} (AUC {oof[n].mean():.3f})")
        ax.plot(T_GRID, cap(oof[BASELINE]), color="0.6", lw=2.2, alpha=0.8, label=f"{BASELINE} (AUC {oof[BASELINE].mean():.3f})")
        ax.plot([0, 1], [0, 1], color="0.7", ls=(0, (1, 2)), lw=1, label="Random")
        ax.set_title(f"Way {wname}"); ax.legend(loc="lower right")
    ax = axes.flat[4]
    best = perf[~perf.Model.isin(BENCH)].sort_values("AUC (presence-bg)", ascending=False).head(4).Model
    for i, n in enumerate(best):
        ls, col, mk = styles[i % 4]
        ax.plot(T_GRID, cap(oof[n]), ls=ls, color=col, marker=mk, markevery=20, ms=4, lw=1.4, label=n)
    ax.plot(T_GRID, cap(oof[BASELINE]), color="0.6", lw=2.2, alpha=0.8, label=BASELINE)
    ax.plot([0, 1], [0, 1], color="0.7", ls=(0, (1, 2)), lw=1)
    ax.set_title("Best four versus benchmark"); ax.legend(loc="lower right")
    for ax in axes.flat[:5]:
        ax.set_xlabel("Fraction of study area selected (ranked by prospectivity)")
        ax.set_ylabel("Fraction of held-out occurrences captured")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(color="0.9", lw=0.5)
    ax = axes.flat[5]
    pp = perf.sort_values("AUC (presence-bg)"); yy = np.arange(len(pp))
    ax.barh(yy, pp["AUC (presence-bg)"], color="0.75", edgecolor="black", lw=0.6)
    ax.errorbar(pp["AUC (presence-bg)"], yy, xerr=[pp["AUC (presence-bg)"] - pp["AUC 95% CI low"],
                pp["AUC 95% CI high"] - pp["AUC (presence-bg)"]], fmt="none", ecolor="black", capsize=2, lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels(pp.Model); ax.axvline(0.5, color="0.5", ls=":")
    ax.set_xlim(0, 1.0)   # start at 0 so the anomaly detectors (AUC 0.136 and 0.236) are visible
    ax.set_xlabel("Presence-background AUC (95% CI)")   # intervals are block-bootstrap, as stated in the caption
    ax.set_title("AUC summary")
    _geo = pd.read_csv(OUT / "tables" / "T26_geology_only_null.csv")          # Stage 6.3 result
    _g = float(_geo.loc[_geo.Model.str.startswith("Geology-only"), "Presence-background AUC"].iloc[0])
    ax.axvline(_g, color="black", ls="--", lw=0.9)
    ax.text(_g, len(pp) - 0.4, f"Geology-only baseline ({_g:.3f})", ha="center", va="bottom", fontsize=7,
            bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="black", lw=0.5), zorder=5)
    ax.set_ylim(-0.6, len(pp) + 0.6)
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F2_prediction_rate_curves.png", bbox_inches="tight"); plt.close("all")

    # write the manuscript TIFF directly, so Stage 8.4 does not need to be rerun
    from PIL import Image
    _png = FIGS / "F2_prediction_rate_curves.png"
    _sub = OUT / "figures_tiff_submission"; _sub.mkdir(exist_ok=True)
    Image.open(_png).convert("RGB").save(_sub / "Fig_5.tif", format="TIFF", compression="tiff_lzw", dpi=(FIG_DPI, FIG_DPI))
    print("Saved", _png.name, "and Fig_5.tif")


def stage_8_1c_tuning_sensitivity():
    """STAGE 8.1c  Fig. 4 (file F3). SENSITIVITY OF THE TUNED SETTINGS
    What it does : AUC of the one-class SVM over every nu and kernel width (left) and of MaxEnt over beta (right).
    ---------- F3. hyperparameter sensitivity ----------
    """
    global Rectangle, _sel, axs, b_, fig, gm_, i, i_
    global im, j, j_, k_, nu_, r_, tb, v
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    if "OC-SVM" in tune_tabs:
        tb = tune_tabs["OC-SVM"].pivot(index="nu", columns="gamma_mult", values="inner CV AUC")
        im = axs[0].imshow(tb.values, cmap="Greys", aspect="auto", vmin=tb.values.min(), vmax=tb.values.max())
        axs[0].set_xticks(range(tb.shape[1])); axs[0].set_xticklabels(tb.columns)
        axs[0].set_yticks(range(tb.shape[0])); axs[0].set_yticklabels(tb.index)
        for i in range(tb.shape[0]):
            for j in range(tb.shape[1]):
                v = tb.values[i, j]
                axs[0].text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color="white" if v > tb.values.mean() else "black")
        axs[0].set_xlabel("γ multiplier (γ = multiplier / n features)"); axs[0].set_ylabel("ν")
        axs[0].set_title("OC-SVM spatial-CV AUC"); fig.colorbar(im, ax=axs[0], shrink=0.8)
        # outline the (nu, multiplier) pairs chosen in the outer folds, with the number of folds (Table S10)
        from matplotlib.patches import Rectangle
        _sel = pd.read_csv(OUT / "tables" / "T2_nested_selected_hyperparameters.csv")
        for (nu_, gm_), k_ in _sel[_sel.model == "OC-SVM"].groupby(["nu", "gamma_mult"]).size().items():
            i_ = int(np.argmin(np.abs(tb.index.values.astype(float) - nu_)))
            j_ = int(np.argmin(np.abs(tb.columns.values.astype(float) - gm_)))
            axs[0].add_patch(Rectangle((j_ - 0.5, i_ - 0.5), 1, 1, fill=False, ec="black", lw=2.2, zorder=4))
            axs[0].text(j_ + 0.46, i_ - 0.44, f"\u00d7{k_}", ha="right", va="top", fontsize=6.5, zorder=5,
                        color="white" if tb.values[i_, j_] > tb.values.mean() else "black")
    if "MaxEnt" in tune_tabs:
        tb = tune_tabs["MaxEnt"]
        axs[1].errorbar(tb["beta"], tb["inner CV AUC"], yerr=tb["sd"], color="black", marker="o", capsize=3)
        axs[1].set_xscale("log"); axs[1].set_xticks(tb["beta"]); axs[1].set_xticklabels([f"{b:g}" for b in tb["beta"]])
        axs[1].minorticks_off(); axs[1].set_xlabel("β regularisation multiplier")
        axs[1].set_ylabel("Spatial-CV AUC"); axs[1].set_title("MaxEnt sensitivity"); axs[1].grid(color="0.9")
        # square markers show the beta values chosen in the outer folds, with the number of folds (Table S10)
        _sel = pd.read_csv(OUT / "tables" / "T2_nested_selected_hyperparameters.csv")
        for b_, k_ in _sel[_sel.model == "MaxEnt"].groupby("beta").size().items():
            r_ = tb.iloc[int(np.argmin(np.abs(tb["beta"].values - b_)))]
            axs[1].scatter(r_["beta"], r_["inner CV AUC"], s=90, marker="s", facecolor="none", edgecolor="black", lw=1.4, zorder=4)
            axs[1].annotate(f"\u00d7{k_}", (r_["beta"], r_["inner CV AUC"]), xytext=(6, 6), textcoords="offset points", fontsize=7)
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F3_hyperparameter_sensitivity.png"); plt.close("all")


def stage_8_1d_correlation_between_maps():
    """STAGE 8.1d  Fig. S11 (file F6). CORRELATION BETWEEN MAPS
    What it does : draws the correlation matrix saved in T6, so the figure matches the table exactly.
    ---------- F6. map correlation (values read from T6, so they match the table exactly) ----------
    """
    global ax, corr, fig, i, im, j, labs, v
    corr = pd.read_csv(OUT / "tables" / "T6_map_correlation_spearman.csv", index_col=0)
    labs = list(corr.columns)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(corr.values, cmap="Greys", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=45, ha="right")
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs)
    for i in range(len(labs)):
        for j in range(len(labs)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.4 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F6_map_correlation.png"); plt.close("all")


def stage_8_1e_transfer_results():
    """STAGE 8.1e  Fig. S11 (file F17). TRANSFER RESULTS
    What it does : transferred AUC (open circles, 95% interval) against within-target AUC (filled diamonds) for every
                   model in both directions.
    ---------- F17. transfer between host domains ----------
    """
    global TR_SHOW, a_, ax, axs, b_, d_, dname, fig
    global src, tgt, y_, yy
    TR_SHOW = TR_MODELS + ["Consensus"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 0.42 * (len(TR_SHOW)) + 1.4), sharey=True, layout="constrained")
    for ax, (src, tgt) in zip(axs, directions):
        dname = f"{TERR_NAMES[src-1]} to {TERR_NAMES[tgt-1]}"
        d_ = tr_tab[tr_tab.Direction == dname].set_index("Model").reindex(TR_SHOW)
        yy = np.arange(len(TR_SHOW))
        ax.errorbar(d_["Transfer AUC (presence-bg)"], yy, xerr=[d_["Transfer AUC (presence-bg)"] - d_["Transfer CI low"],
                    d_["Transfer CI high"] - d_["Transfer AUC (presence-bg)"]], fmt="o", color="black", mfc="white", capsize=3, label="Transferred")
        if "Within-target AUC" in d_:
            ax.plot(d_["Within-target AUC"], yy, "D", color="black", label="Within target (spatial CV)")
            for y_, a_, b_ in zip(yy, d_["Within-target AUC"], d_["Transfer AUC (presence-bg)"]):
                ax.plot([a_, b_], [y_, y_], color="0.6", lw=1, zorder=0)
        ax.axvline(0.5, color="0.5", ls=":")
        ax.set_yticks(yy); ax.set_yticklabels(TR_SHOW); ax.invert_yaxis()
        ax.set_xlabel("Presence-background AUC in the target host domain"); ax.set_title(dname, fontsize=10)
        ax.grid(axis="x", color="0.9")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F17_terrane_transfer.png"); plt.close("all")

    print(f"Part 1 done: F2, F3, F6, F17 at {FIG_DPI} dpi")


def stage_8_2a_short_layer_codes():
    """STAGE 8.2a  SHORT LAYER CODES
    What it does : sets the short code of every layer (as in Table S1 of the manuscript) used in the figure labels.
    """
    global FIGS, NEG_NAME, Patch, SHORT, plt, short_names
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    NEG_NAME = "Non-occurrence points"
    SHORT = {"RMI_negRTE": "negRTE", "RMI_negRTE_1VD": "1VD", "RMI_negRTE_TD": "TDR", "RMI_AS": "AS",
             "RMI_negRTE_LD": "LD", "K": "K", "Th": "eTh", "U": "eU", "K_Th": "K/Th", "U_Th": "U/Th",
             "B4_B3": "B4/B3", "B4_B7": "B4/B7", "B6_B2": "B6/B2", "B6_B7": "B6/B7",
             "FeO_Cr1": "FeO", "OH_Cr1": "OH"}
    short_names = [SHORT.get(n, n) for n in names]
    FIGS = OUT / "figures"


def stage_8_2b_roc_against_non_occurrence_points():
    """STAGE 8.2b  Fig. S10 (file F14). ROC AGAINST NON-OCCURRENCE POINTS
    What it does : ROC curves of held-out occurrences against held-out non-occurrence points, one panel per family.
    ---------- F14. ROC against held-out non-occurrence points ----------
    """
    global _, aucs, ax, axes, col, fig, fpr, g_n
    global i, keep, ls, members, n, o_neg, roc_styles, tpr
    global wname, yv
    if N_NEG:
        o_neg, g_n, keep = oof_neg, g_neg, np.ones(N_NEG, bool)
        yv = np.r_[np.ones(N_POS), np.zeros(keep.sum())]
        aucs = {n: roc_auc_score(yv, np.r_[oof[n], o_neg[n][keep]]) for n in oof}
        roc_styles = [("-", "black", None), ("--", "0.35", None), (":", "black", None), ("-.", "0.35", None)]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), layout="constrained")
        for ax, wname in zip(axes, ways):
            members = [n for n in MODELS if way_of[n] == wname] + (["Consensus"] if wname == "3. Presence-background" else [])
            for i, n in enumerate(members):
                fpr, tpr, _ = roc_curve(yv, np.r_[oof[n], o_neg[n][keep]])
                ls, col, _ = roc_styles[i % 4]
                ax.plot(fpr, tpr, ls=ls, color=col, lw=1.5, label=f"{n} ({aucs[n]:.3f})")
            fpr, tpr, _ = roc_curve(yv, np.r_[oof[BASELINE], o_neg[BASELINE][keep]])
            ax.plot(fpr, tpr, color="0.65", lw=2.4, alpha=0.9, label=f"{BASELINE} ({aucs[BASELINE]:.3f})")
            ax.plot([0, 1], [0, 1], color="0.7", ls=":", lw=1)
            ax.set_title(f"Way {wname}")
            ax.set_xlabel("False positive rate (non-occurrence points)")
            ax.set_ylabel("True positive rate (held-out occurrences)")
            ax.legend(loc="lower right", fontsize=7); ax.set_aspect("equal")
        label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F14_validation_ROC.png"); plt.close("all")      # no overall title, so nothing overlaps


def stage_8_2c_block_size_sensitivity():
    """STAGE 8.2c  Fig. S11 (file F13). BLOCK-SIZE SENSITIVITY
    What it does : AUC of the lead models with 2.5, 5 and 10 km blocks, each model with its own line and marker.
    ---------- F13. block-size sensitivity, one unique style per model ----------
    """
    global ax, bs_styles, d_, fig, i, ls, mk, n
    bs_styles = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D"), ((0, (5, 1)), "v"), ((0, (1, 1)), "P"),
                 ((0, (3, 1, 1, 1)), "X"), ((0, (5, 5)), "*")]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, n in enumerate(LEAD_MODELS):
        d_ = bs_tab[bs_tab.Model == n].sort_values("Block size (km)")
        ls, mk = bs_styles[i % len(bs_styles)]
        ax.errorbar(d_["Block size (km)"], d_["AUC"], yerr=[d_["AUC"] - d_["CI low"], d_["CI high"] - d_["AUC"]],
                    ls=ls, color="black", marker=mk, mfc="white", ms=6, capsize=3, lw=1.1, label=n)
    ax.set_xscale("log"); ax.set_xticks(sorted(bs_tab["Block size (km)"].unique()))
    ax.set_xticklabels([f"{v:g}" for v in sorted(bs_tab["Block size (km)"].unique())]); ax.minorticks_off()
    ax.set_xlabel("Spatial block size (km)"); ax.set_ylabel("Spatial-CV AUC (presence-background)")
    ax.legend(fontsize=8); ax.grid(color="0.9")
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F13_block_size_sensitivity.png"); plt.close("all")


def stage_8_2d_geological_enrichment():
    """STAGE 8.2d  Fig. S7 (file F9). GEOLOGICAL ENRICHMENT
    What it does : enrichment of each unit in the High and Very high classes, with the number of occurrences on it.
    ---------- F9. geology enrichment, without the cut-off title ----------
    """
    global ax, e, fig, gt, o, yv_
    gt = geo_tab[geo_tab["Area share (%)"] >= 0.5].sort_values("Enrichment H+VH")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(gt) + 1.4))
    ax.barh(gt["Geological unit"].astype(str), gt["Enrichment H+VH"], color="0.7", edgecolor="black", lw=0.5)
    ax.axvline(1, color="black", ls="--", lw=0.8)
    for yv_, (e, o) in enumerate(zip(gt["Enrichment H+VH"], gt["Occurrences"])):
        ax.text(e, yv_, f"  n={o}", va="center", fontsize=7)
    ax.set_xlabel("Enrichment of High + Very high prospectivity (1 = proportional to area)")
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F9_geology_enrichment.png", bbox_inches="tight"); plt.close("all")


def stage_8_2e_permutation_importance():
    """STAGE 8.2e  Fig. S5 (file F7). PERMUTATION IMPORTANCE
    What it does : one panel per model, layers sorted by the drop in AUC when shuffled.
    ---------- F7. permutation importance with short codes ----------
    """
    global ax, axes, fig, hi_, imp_s, lo_, n, nc
    global nr, pad_, v
    imp_s = imp.rename(index=SHORT)
    nc = 4; nr = int(np.ceil(len(imp_s.columns) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 0.28 * B * nr + 1.6 * nr), squeeze=False)
    lo_ = min(0.0, float(imp_s.min().min())); hi_ = float(imp_s.max().max()); pad_ = 0.05 * (hi_ - lo_)
    for ax, n in zip(axes.flat, imp_s.columns):
        v = imp_s[n].sort_values()
        ax.barh(v.index, v.values, color="0.7", edgecolor="black", lw=0.5)
        ax.axvline(0, color="black", lw=0.6); ax.set_title(n, fontsize=10); ax.tick_params(labelsize=8)
        ax.set_xlim(lo_ - pad_, hi_ + pad_)                      # one scale for every panel
        ax.text(0.98, 0.03, f"largest |drop| {v.abs().max():.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    for ax in axes.flat[len(imp_s.columns):]:
        ax.axis("off")
    fig.supxlabel(f"Mean drop in AUC over {PI_REPEATS} permutations (all occurrence cells against {PI_BG:,} area cells), common scale")
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F7_permutation_importance.png"); plt.close("all")


def stage_8_2f_layers_by_prospectivity_class():
    """STAGE 8.2f  Fig. S8 (file F10). LAYERS BY PROSPECTIVITY CLASS
    What it does : box plots of the standardised value of every layer in each consensus class, panels in
                   Table S1 order so that the letters match Fig. S10.
    ---------- F10. predictors by class with short codes ----------
    """
    global Zs10, ax, axes, cs10, fig, j, k_, names_l
    global nc, nr, order10, sub10
    sub10 = np.random.default_rng(RANDOM_STATE).choice(N_CELLS, size=min(30000, N_CELLS), replace=False)
    Zs10 = S(X_all[sub10]); cs10 = cls_full[sub10]
    nc = 4; nr = int(np.ceil(B / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.6 * nr), squeeze=False, layout="constrained")
    names_l = list(names)
    order10 = [names_l.index(n) for n in TABLE1_ORDER if n in names_l] + \
              [j for j, n in enumerate(names_l) if n not in TABLE1_ORDER]       # Table S1 order, as in Fig. S1
    for k_, ax in enumerate(axes.flat):
        if k_ >= B:
            ax.axis("off"); continue
        j = order10[k_]
        ax.boxplot([Zs10[cs10 == c, j] for c in range(5)], showfliers=False, widths=0.6,
                   medianprops=dict(color="black"), patch_artist=True,
                   boxprops=dict(facecolor="0.85", edgecolor="black", lw=0.6))
        ax.set_xticks(range(1, 6)); ax.set_xticklabels(["VL", "L", "M", "H", "VH"], fontsize=8)
        ax.set_title(short_names[j], fontsize=9); ax.axhline(0, color="0.6", lw=0.5, ls=":")
    fig.supylabel("Standardised value (z)")
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F10_predictors_by_class.png"); plt.close("all")


def stage_8_2g_target_profiles():
    """STAGE 8.2g  Fig. S9 (file F12). TARGET PROFILES
    What it does : mean z-score of every layer within the twenty highest-ranked targets.
    ---------- F12. target profiles with short codes ----------
    """
    global ax, fig, i, im, j, top, v
    top = profile.head(min(20, len(profile)))
    fig, ax = plt.subplots(figsize=(0.55 * B + 2.5, 0.32 * len(top) + 1.5))
    im = ax.imshow(top.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(B)); ax.set_xticklabels(short_names, rotation=45, ha="right")
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index)
    for i in range(top.shape[0]):
        for j in range(B):
            v = top.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 1.3 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Mean z-score in target")
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F12_target_profiles.png"); plt.close("all")

    print(f"Part 2 done: F7, F9, F10, F12, F13, F14 at {FIG_DPI} dpi")


def stage_8_2h_anomaly_score_distributions():
    """STAGE 8.2h  Fig. 3 (file F20). ANOMALY-SCORE DISTRIBUTIONS
    What it does : cumulative distributions of (a) the isolation-forest score, (b) the autoencoder reconstruction error
                   and (c) the Mahalanobis distance for occurrence cells, non-occurrence points and ordinary ground, and
                   (d) the centrality of the occurrences on every layer. Saves F20 and Fig_S2.tif.
    Needs        : Stage 6.7 (anom, cen_tab) and Stages 8.1a and 8.2a (label_panels, SHORT).
    """
    global Image, STY, SUB, _missing, ax, axs, ct, fig
    global g, logx, m, mticker, png, v, xl
    from PIL import Image
    import matplotlib.ticker as mticker
    _missing = [h for h in ("anom", "cen_tab", "label_panels", "SHORT", "FIGS") if h not in globals()]
    if _missing:
        raise RuntimeError(f"Run Stage 6.7, 8.1a and 8.2a first. Missing: {_missing}")

    STY = {"Occurrence cells": dict(color="black", lw=1.8, ls="-"),
           "Non-occurrence points": dict(color="0.45", lw=1.4, ls="--"),
           "Evaluation background": dict(color="0.65", lw=1.4, ls=":")}
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.6), layout="constrained")
    for ax, (m, xl, logx) in zip(axs.flat[:3], [("Isolation forest score", "Isolation-forest anomaly score", False),
                                                 ("Autoencoder error", "Autoencoder reconstruction error", True),
                                                 ("Mahalanobis distance", "Mahalanobis distance from the background centre", True)]):
        for g, v in anom[m].items():
            v = np.sort(v); ax.plot(v, np.arange(1, len(v) + 1) / len(v), label=g, **STY[g])
        ax.set_xlabel(xl); ax.set_ylabel("Cumulative share")
        if logx:
            ax.set_xscale("log"); ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))   # 0.01, 0.1, 1, 10
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_title(m.replace(" score", "").replace(" error", ""), fontsize=10)
    axs.flat[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax = axs.flat[3]; ct = cen_tab.sort_values("Occurrence mean centrality")
    ax.barh([SHORT.get(n, n) for n in ct.Layer], ct["Occurrence mean centrality"], color="0.55", edgecolor="black", lw=0.5)
    ax.axvline(0.5, color="black", ls="--", lw=1); ax.set_xlim(0, 1)
    ax.set_xlabel("Mean centrality of the occurrences (0.5 = random cell)"); ax.set_title("Layer centrality", fontsize=10)
    png = FIGS / "F20_anomaly_score_distributions.png"
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=png); plt.close("all")
    SUB = OUT / "figures_tiff_submission"; SUB.mkdir(exist_ok=True)
    Image.open(png).convert("RGB").save(SUB / "Fig_S2.tif", format="TIFF", compression="tiff_lzw", dpi=(FIG_DPI, FIG_DPI))
    print("Saved", png.name, "and Fig_S2.tif")


def stage_8_3a_map_settings():
    """STAGE 8.3a  MAP SETTINGS
    What it does : loads the plotting and reprojection tools and sets the occurrence legend label.
    """
    global FIGS, GEO, Line2D, N_OCC, OCC_LABEL, Patch, Resampling, STEP_MIN
    global TwoSlopeNorm, calculate_default_transform, mticker, plt, reproject, warp_xy
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.colors import TwoSlopeNorm
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    from rasterio.warp import transform as warp_xy

    GEO = "EPSG:4326"
    STEP_MIN = 5                      # graticule interval in minutes, as in Fig. 1
    FIGS = OUT / "figures"
    N_OCC = len(pos_xy)
    OCC_LABEL = f"Known gold occurrences (n = {N_OCC})"


def stage_8_3b_map_helpers():
    """STAGE 8.3b  REPROJECTION AND MAP-AXIS HELPERS
    What it does : to_ll reprojects any map to WGS 84, pts_ll converts points, geo_axes draws the degree ticks and the
                   scale bar and the north arrow (north_arrow), occ draws the occurrences. The map frame is trimmed to avoid empty edges.
    ---------- reprojection of grids and points ----------
    """
    global AnchoredOffsetbox, DrawingArea, MID_LAT, OCC_HANDLE, Polygon, TextArea, VPacker, _bottom
    global _clat, _clon, _dms, _left, _right, _top, crs_note, dst_h
    global dst_tr, dst_w, ext_ll, frame, geo_axes, north_arrow, occ, occ_lat
    global occ_lon, pts_ll, to_ll
    _left, _right, _bottom, _top = ext[0], ext[1], ext[2], ext[3]
    dst_tr, dst_w, dst_h = calculate_default_transform(crs, GEO, W, H, left=_left, bottom=_bottom, right=_right, top=_top)
    ext_ll = [dst_tr.c, dst_tr.c + dst_tr.a * dst_w, dst_tr.f + dst_tr.e * dst_h, dst_tr.f]
    # The UTM rectangle is slightly rotated in longitude/latitude, so its bounding box has thin empty
    # wedges at the edges. The map frame is trimmed to the inner box that the data fill completely.
    _clon, _clat = warp_xy(crs, GEO, [_left, _right, _left, _right], [_bottom, _bottom, _top, _top])
    frame = [max(_clon[0], _clon[2]), min(_clon[1], _clon[3]), max(_clat[0], _clat[1]), min(_clat[2], _clat[3])]
    MID_LAT = 0.5 * (frame[2] + frame[3])

    def to_ll(v, categorical=False):
        """Values on the valid cells -> grid in WGS 84 geographic coordinates."""
        src = to_grid(np.asarray(v, dtype="float32"))
        dst = np.full((dst_h, dst_w), np.nan, dtype="float32")
        reproject(src, dst, src_transform=transform, src_crs=crs, dst_transform=dst_tr, dst_crs=GEO,
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.nearest)
        return dst

    def pts_ll(xy):
        lon, lat = warp_xy(crs, GEO, list(xy[:, 0]), list(xy[:, 1]))
        return np.array(lon), np.array(lat)

    occ_lon, occ_lat = pts_ll(pos_xy)

    # ---------- axis styling: DMS ticks, aspect, scale bar ----------
    def _dms(v, axis):
        hemi = ("E" if v >= 0 else "W") if axis == "x" else ("N" if v >= 0 else "S")
        a = abs(v); d = int(a + 1e-9); m = int(round((a - d) * 60))
        if m == 60:
            d, m = d + 1, 0
        return f"{d}°{m}'0\"{hemi}"

    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, TextArea, VPacker
    from matplotlib.patches import Polygon

    def north_arrow(ax, xy=(0.06, 0.96), fs=9):
        """North arrow of fixed printed size (set in points, so the layout cannot stretch it), anchored by
        the top centre of its white box at xy in axes coordinates. The maps are in geographic WGS 84
        coordinates, so north is straight up on every panel."""
        da = DrawingArea(12, 17, 0, 0)
        da.add_artist(Polygon([(4.4, 0), (7.6, 0), (7.6, 9), (12, 9), (6, 17), (0, 9), (4.4, 9)],
                              closed=True, fc="black", ec="black", lw=0.5))
        box = VPacker(children=[TextArea("N", textprops=dict(fontsize=fs, fontweight="bold")), da],
                      align="center", pad=0, sep=1)
        ab = AnchoredOffsetbox(loc="upper center", child=box, pad=0.25, borderpad=0, frameon=True,
                               bbox_to_anchor=xy, bbox_transform=ax.transAxes)
        ab.patch.set_boxstyle("round,pad=0.1,rounding_size=0.3")
        ab.patch.set(facecolor="white", edgecolor="black", linewidth=0.7, alpha=0.9)
        ab.set_zorder(9)
        ax.add_artist(ab)

    def geo_axes(ax, fs=7, scalebar=True, sb_km=10, north=True, north_xy=(0.06, 0.96)):
        ax.set_xlim(frame[0], frame[1]); ax.set_ylim(frame[2], frame[3])
        ax.set_aspect(1 / np.cos(np.deg2rad(MID_LAT)))
        loc = mticker.MultipleLocator(STEP_MIN / 60)
        ax.xaxis.set_major_locator(loc); ax.yaxis.set_major_locator(mticker.MultipleLocator(STEP_MIN / 60))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: _dms(v, "x")))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: _dms(v, "y")))
        ax.tick_params(labelsize=fs, direction="out")
        ax.tick_params(axis="y", labelrotation=90)
        for lab in ax.get_yticklabels():
            lab.set_verticalalignment("center")
        if scalebar:
            deg = sb_km / (111.32 * np.cos(np.deg2rad(MID_LAT)))
            x0 = frame[0] + 0.05 * (frame[1] - frame[0]); y0 = frame[2] + 0.05 * (frame[3] - frame[2])
            h = 0.012 * (frame[3] - frame[2])
            ax.add_patch(plt.Rectangle((x0, y0), deg / 2, h, fc="black", ec="black", lw=0.6, zorder=6))
            ax.add_patch(plt.Rectangle((x0 + deg / 2, y0), deg / 2, h, fc="white", ec="black", lw=0.6, zorder=6))
            for xv, t in [(x0, "0"), (x0 + deg / 2, f"{sb_km//2}"), (x0 + deg, f"{sb_km} km")]:
                ax.text(xv, y0 + 1.6 * h, t, ha="center", va="bottom", fontsize=fs - 0.5, zorder=6,
                        bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.3))

        if north:
            north_arrow(ax, north_xy)

    def occ(ax, s=8, marker="o", lw=0.5):
        ax.scatter(occ_lon, occ_lat, s=s, marker=marker, facecolor="white", edgecolor="black", lw=lw, zorder=5)

    OCC_HANDLE = Line2D([], [], ls="none", marker="o", mfc="white", mec="black", ms=5, label=OCC_LABEL)
    crs_note = "Geographic coordinates, WGS 84"


def stage_8_3c_the_sixteen_evidential_layers():
    """STAGE 8.3c  Fig. S10 (file F0). THE SIXTEEN EVIDENTIAL LAYERS
    What it does : maps every input layer (original values, 2 to 98% colour stretch) in the order of Table S1 of the
                   manuscript, each with its own colour bar, with the known occurrences on every panel.
    Produces     : F0_evidential_layers.png (panels (a) to (p)).
    ---------- F0. the sixteen evidential layers ----------
    """
    global LAYER_CMAP, LAYER_UNITS, SCENE_ARROW, ax, axes, c_, cb, fig
    global hi, im, k_, lat_, lo, lon_, n, names_l
    global nc, nr, order0, r_, v
    LAYER_CMAP = "turbo"            # colour scale of the layer maps. Use "Greys" for monochrome
    # Units shown under each colour bar. TDR is in radians (range about -1.57 to 1.57) and LD is an 8-bit grid scaled 0 to 255.
    LAYER_UNITS = {"RMI_negRTE": "nT", "RMI_negRTE_1VD": "nT/m", "RMI_negRTE_TD": "rad", "RMI_AS": "nT/m",
                   "RMI_negRTE_LD": "relative (0 to 255)", "K": "%", "Th": "ppm", "U": "ppm", "K_Th": "ratio", "U_Th": "ratio",
                   "B4_B3": "ratio", "B4_B7": "ratio", "B6_B2": "ratio", "B6_B7": "ratio",
                   "FeO_Cr1": "PC score", "OH_Cr1": "PC score"}
    SCENE_ARROW = {n_: (-2.219, 6.684) for n_ in ("B6_B2", "B6_B7", "FeO_Cr1")}   # a point on the Landsat scene boundary (lon, lat)
    names_l = list(names)
    order0 = [n for n in TABLE1_ORDER if n in names_l] + [n for n in names_l if n not in TABLE1_ORDER]
    nc = 4; nr = int(np.ceil(len(order0) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.75 * nc, 3.0 * nr), squeeze=False, layout="constrained")
    for k_, (ax, n) in enumerate(zip(axes.flat, order0)):
        v = X_all[:, names_l.index(n)].astype("float32")          # original (unscaled) values of the layer
        lo, hi = np.nanpercentile(v, [2, 98])                     # 2-98% stretch so outliers do not wash out the map
        im = ax.imshow(to_ll(v), extent=ext_ll, cmap=LAYER_CMAP, vmin=lo, vmax=hi, interpolation="nearest")
        occ(ax, s=9, lw=0.7)                                     # larger, outlined occurrence symbols
        ax.set_title(SHORT.get(n, n), fontsize=9)
        geo_axes(ax, fs=5, scalebar=(k_ == 0))
        ax.xaxis.set_major_locator(mticker.MultipleLocator(10 / 60))   # 10' ticks, the panels are small
        ax.yaxis.set_major_locator(mticker.MultipleLocator(10 / 60))
        r_, c_ = divmod(k_, nc)
        ax.tick_params(labelbottom=(k_ + nc >= len(order0)), labelleft=(c_ == 0))   # outer labels only
        cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02, aspect=22, ticks=mticker.MaxNLocator(4))
        cb.ax.tick_params(labelsize=5.5)
        if LAYER_UNITS.get(n):
            cb.set_label(LAYER_UNITS[n], fontsize=6)
        if n in SCENE_ARROW:
            lon_, lat_ = SCENE_ARROW[n]
            ax.annotate("scene boundary", xy=(lon_, lat_), xytext=(lon_ - 0.13, lat_ + 0.03), fontsize=5.5,
                        arrowprops=dict(arrowstyle="->", lw=0.8, color="black"), ha="center", va="bottom", zorder=8,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="black", lw=0.4))
    for ax in axes.flat[len(order0):]:
        ax.axis("off")
    fig.legend(handles=[OCC_HANDLE], loc="outside lower center", frameon=False, fontsize=9)
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F0_evidential_layers.png"); plt.close("all")


def stage_8_3d_spatial_folds():
    """STAGE 8.3d  Fig. S10 (file F1). SPATIAL FOLDS
    What it does : occurrence cells marked by fold, with the non-occurrence points, over a sample of the map.
    ---------- F1. spatial folds ----------
    """
    global Line2D, MultiPoint, _, _ring_ll, _sx, _sy, ax, bs_
    global bx0_, by0_, fig, g_, h_, ix_, iy_, k
    global l_, la_, lo_, markers, n_lat, n_lon, s_lat, s_lon
    global sub, t_, te, xa, xs, ya, ys, zone_
    global zx, zy
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    sub = np.random.default_rng(RANDOM_STATE).choice(N_CELLS, size=min(60000, N_CELLS), replace=False)
    _sx, _sy = cell_xy(rows_all[sub], cols_all[sub]); s_lon, s_lat = pts_ll(np.column_stack([_sx, _sy]))
    ax.scatter(s_lon, s_lat, s=0.12, c="0.88", alpha=0.6, lw=0, rasterized=True, zorder=1)   # light so block outlines stay visible
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
    for k, (_, te) in enumerate(folds):
        ax.scatter(occ_lon[te], occ_lat[te], s=22, marker=markers[k % 10], facecolor="white", edgecolor="black",
                   linewidth=0.8, label=f"Known gold occurrences, fold {k+1} (n = {len(te)})", zorder=5)
    if N_NEG:
        n_lon, n_lat = pts_ll(neg_xy)
        ax.scatter(n_lon, n_lat, s=10, c="black", marker="x", lw=0.6, label=f"Non-occurrence points (n = {len(neg_xy)})", zorder=5)
    # occupied 5 km blocks (same origin and size as Stage 1.3) and the cluster zone of Stage 6.6
    from shapely.geometry import MultiPoint
    from matplotlib.lines import Line2D
    bx0_, by0_ = cell_xy(rows_all.min(), cols_all.min()); bs_ = BLOCK_SIZE_M / M_PER_UNIT
    def _ring_ll(xs, ys):
        return pts_ll(np.column_stack([xs, ys]))
    for g_ in np.unique(g_pos):
        ix_ = int(round(g_ / 100000)); iy_ = int(g_ - ix_ * 100000)
        xa, ya = bx0_ + ix_ * bs_, by0_ + iy_ * bs_
        t_ = np.linspace(0, 1, 25)
        xs = np.r_[xa + t_ * bs_, np.full(25, xa + bs_), xa + bs_ - t_ * bs_, np.full(25, xa)]
        ys = np.r_[np.full(25, ya), ya + t_ * bs_, np.full(25, ya + bs_), ya + bs_ - t_ * bs_]
        lo_, la_ = _ring_ll(xs, ys); ax.plot(lo_, la_, color="0.35", ls="--", lw=0.8, zorder=3)
    zone_ = MultiPoint([tuple(p) for p in pos_xy]).convex_hull.buffer(2500 / M_PER_UNIT)
    zx, zy = np.asarray(zone_.exterior.coords).T; lo_, la_ = _ring_ll(zx, zy)
    ax.plot(lo_, la_, color="black", lw=1.2, zorder=4)
    h_, l_ = ax.get_legend_handles_labels()
    h_ += [Line2D([], [], ls="none", marker="o", ms=3, mfc="0.85", mec="0.85"),
           Line2D([], [], color="0.35", ls="--", lw=0.8), Line2D([], [], color="black", lw=1.2)]
    l_ += ["Valid cells (random sample)", f"Occupied {BLOCK_SIZE_M/1000:g} km blocks (n = {len(np.unique(g_pos))})",
           "Cluster zone (occurrence hull + 2.5 km)"]
    geo_axes(ax); ax.legend(h_, l_, loc="upper right", fontsize=6.3, frameon=True)
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F1_spatial_folds.png"); plt.close("all")


def stage_8_3e_prospectivity_maps():
    """STAGE 8.3e  Fig. 5 (file F4). PROSPECTIVITY MAPS
    What it does : the area-percentile map of every model and the consensus.
    ---------- F4. prospectivity maps ----------
    """
    global ax, axes, cb, fig, im, n, nc, nr
    global show
    show = list(MODELS) + ["Consensus"]
    nc = 3; nr = int(np.ceil(len(show) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 3.9 * nr), squeeze=False, layout="constrained")
    for ax, n in zip(axes.flat, show):
        im = ax.imshow(to_ll(pct_full[n]), extent=ext_ll, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
        occ(ax, s=6); ax.set_title(n, fontsize=10)
        geo_axes(ax, fs=6, scalebar=(n == show[0]))
    for ax in axes.flat[len(show):]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6)
    cb.set_label("Prospectivity percentile (share of area ranked lower)")
    fig.legend(handles=[OCC_HANDLE], loc="outside lower center", frameon=False, fontsize=9)
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F4_prospectivity_maps.png", bbox_inches="tight"); plt.close("all")


def stage_8_3f_agreement_map():
    """STAGE 8.3f  Fig. S12 (file F5). AGREEMENT MAP
    What it does : number of the seven negative-free models placing each cell in the top 10% of the map.
    ---------- F5. agreement map ----------
    """
    global _, _T14, ax, cb, cm, dx_, fig, im
    global nmod, r_
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    nmod = len(POS_ONLY); cm = plt.get_cmap("Greys", nmod + 1)
    im = ax.imshow(to_ll(agree), extent=ext_ll, cmap=cm, vmin=-0.5, vmax=nmod + 0.5, interpolation="nearest")
    occ(ax, s=9)
    cb = fig.colorbar(im, ax=ax, ticks=range(nmod + 1), shrink=0.85)
    cb.set_label(f"Number of methods ranking the cell in the top {int(round((1-AGREE_TOP)*100))}% of the area "
                 f"(percentile \u2265 {AGREE_TOP:.2f})")
    _T14 = pd.read_csv(OUT / "tables" / "T14_exploration_targets.csv")
    for _, r_ in _T14[_T14.Tier == "Tier 1"].iterrows():
        dx_ = 0.07 if r_.Longitude < np.mean(ext_ll[:2]) else -0.07
        ax.annotate(f"T{int(r_.Target)}", xy=(r_.Longitude, r_.Latitude), xytext=(r_.Longitude + dx_, r_.Latitude + 0.05),
                    fontsize=8, fontweight="bold", ha="center", zorder=7, arrowprops=dict(arrowstyle="->", lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="black", lw=0.5))
    geo_axes(ax); ax.legend(handles=[OCC_HANDLE], loc="upper right", fontsize=7, frameon=True)
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F5_agreement_map.png"); plt.close("all")


def stage_8_3g_uncertainty_and_extrapolation():
    """STAGE 8.3g  Fig. S6 (file F8). UNCERTAINTY AND EXTRAPOLATION
    What it does : (a) cross-method standard deviation and (b) MESS.
    ---------- F8. uncertainty and MESS ----------
    """
    global _, _T14, ax, axs, dx_, fig, im, r_
    global sh_
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.0), layout="constrained")
    im = axs[0].imshow(to_ll(unc), extent=ext_ll, cmap="Greys", interpolation="nearest")
    fig.colorbar(im, ax=axs[0], shrink=0.85, label="SD of area percentiles across methods")
    axs[0].set_title("(a) Cross-method spread (SD)", fontsize=10)
    # symmetric scale clipped at +/-20, so the sign of MESS (inside or outside the envelope) is clear at a glance
    im = axs[1].imshow(to_ll(np.clip(mess, -20, 20)), extent=ext_ll, cmap="RdBu", vmin=-20, vmax=20, interpolation="nearest")
    fig.colorbar(im, ax=axs[1], shrink=0.85, extend="both",
                 label="MESS, clipped at \u00b120 (negative = outside occurrence envelope)")
    # label the Tier 1 targets with their extrapolation share, recomputed here from the same MESS grid
    _T14 = pd.read_csv(OUT / "tables" / "T14_exploration_targets.csv")
    for _, r_ in _T14[_T14.Tier == "Tier 1"].iterrows():
        sh_ = float(np.mean(mess[tid_flat == int(r_.Target)] < 0))
        print(f"T{int(r_.Target)}: {np.sum(tid_flat == int(r_.Target))} cells, extrapolation share {sh_:.3f} "
              f"(Table T14: {r_['Extrapolation share']:.3f})")
        dx_ = 0.07 if r_.Longitude < np.mean(ext_ll[:2]) else -0.07
        for ax in axs:
            ax.annotate(f"T{int(r_.Target)}", xy=(r_.Longitude, r_.Latitude), xytext=(r_.Longitude + dx_, r_.Latitude + 0.05),
                        fontsize=7, fontweight="bold", ha="center", zorder=7, arrowprops=dict(arrowstyle="->", lw=0.8),
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="black", lw=0.5))
    axs[1].set_title("(b) Extrapolation risk (MESS)", fontsize=10)
    for ax in axs:
        occ(ax, s=7); geo_axes(ax)
        ax.legend(handles=[OCC_HANDLE], loc="upper right", fontsize=7, frameon=True)
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F8_uncertainty_MESS.png"); plt.close("all")


def stage_8_3h_targets_on_geology():
    """STAGE 8.3h  Fig. S2 (file F11). TARGETS ON GEOLOGY
    What it does : target outlines and labels over the geology, Tier 1 targets in bold, occurrences as triangles.
                   Labels that would overlap are nudged apart.
    ---------- F11. targets on geology ----------
    """
    global _, ax, c_lat, c_lon, cm_, dx_min, dy_min, fig
    global gll, ha_, handles, placed, present, t, tier, tll
    global x_, xs, y_, ys
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    gll = to_ll(geo_full.astype("float32")); gll[gll == 0] = np.nan
    cm_ = plt.get_cmap(GEO_CMAP, len(unit_names) - 1)
    ax.imshow(gll, extent=ext_ll, cmap=cm_, vmin=0.5, vmax=len(unit_names) - 0.5, alpha=0.55, interpolation="nearest")
    tll = np.nan_to_num(to_ll((tid_flat > 0).astype("float32")), nan=0.0)
    xs = np.linspace(ext_ll[0], ext_ll[1], tll.shape[1]); ys = np.linspace(ext_ll[3], ext_ll[2], tll.shape[0])
    ax.contour(xs, ys[::-1], tll[::-1], levels=[0.5], colors="black", linewidths=0.9)
    c_lon, c_lat = warp_xy(crs, GEO, list(T["Centroid X"]), list(T["Centroid Y"]))
    placed = []
    dx_min = 0.028 * (frame[1] - frame[0]); dy_min = 0.022 * (frame[3] - frame[2])
    for t, x_, y_, tier in zip(T.Target, c_lon, c_lat, T.Tier):
        if tier != "Tier 3" or N_T <= 60:
            for _ in range(8):                                  # nudge labels that would overlap
                if any(abs(x_ - px) < dx_min and abs(y_ - py) < dy_min for px, py in placed):
                    y_ += dy_min
                else:
                    break
            placed.append((x_, y_))
            ha_ = "right" if x_ > frame[1] - 0.03 * (frame[1] - frame[0]) else ("left" if x_ < frame[0] + 0.03 * (frame[1] - frame[0]) else "center")
            ax.text(x_, y_, f"T{t}", fontsize=6.5 if N_T > 30 else 7, ha=ha_, va="center", clip_on=True,
                    fontweight="bold" if tier == "Tier 1" else "normal",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    occ(ax, s=10, marker="^")
    present = np.unique(geo_full[geo_full > 0])
    handles = [Line2D([], [], ls="none", marker="^", mfc="white", mec="black", ms=6, label=OCC_LABEL),
               Line2D([], [], color="black", lw=0.9, label="Exploration target outline"),
               Line2D([], [], ls="none", label="Bold label = Tier 1 target")]
    handles += [Patch(facecolor=cm_(u - 1), alpha=0.55, label=unit_names[u]) for u in present]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)
    geo_axes(ax, north_xy=(0.79, 0.96))   # arrow kept clear of the target labels
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F11_targets_on_geology.png", bbox_inches="tight"); plt.close("all")


def stage_8_3i_transferred_versus_local_maps():
    """STAGE 8.3i  Fig. S12 (file F18). TRANSFERRED VERSUS LOCAL MAPS
    What it does : for Bagging-PU, MaxEnt and the random forest, the map fitted in each domain (left) and the map
                   transferred from the other domain (right). Ground outside the two domains is shaded grey.
    ---------- F18. transferred versus local maps ----------
    Only the two host domains are modelled here. The rest of the window (volcanic belt, gneiss and
    other-belt domains, no occurrences) is shaded grey so the frame matches the other maps.
    """
    global GREY1, ListedColormap, OUTSIDE_HANDLE, OUTSIDE_LL, ax, axes, c_, ci_
    global dom_, fig, i_, im, lab_, lx_, ly_, n
    global r_, src_, tn_
    from matplotlib.colors import ListedColormap
    GREY1 = ListedColormap(["0.86"])
    OUTSIDE_LL = to_ll(np.ones(N_CELLS, dtype="float32"))
    OUTSIDE_HANDLE = Patch(facecolor="0.86", edgecolor="0.6", lw=0.5,
                           label="Outside the two host domains (volcanic belt, gneiss and other belts, not modelled)")
    fig, axes = plt.subplots(len(TRANSFER_MAP_MODELS), 2, figsize=(10.5, 4.5 * len(TRANSFER_MAP_MODELS)),
                             squeeze=False, layout="constrained")
    for r_, n in enumerate(TRANSFER_MAP_MODELS):
        for c_, lab_ in enumerate(["local", "transferred"]):
            ax = axes[r_][c_]
            ax.imshow(OUTSIDE_LL, extent=ext_ll, cmap=GREY1, vmin=0, vmax=1, interpolation="nearest")   # whole window in grey
            im = ax.imshow(to_ll(maps_[(n, lab_)]), extent=ext_ll, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
            occ(ax, s=6)
            # boundary between the two host domains and the name of each, with its number of occurrence cells
            dom_ = np.where(terr > 0, terr, np.nan).astype("float32")
            ax.contour(to_ll(dom_), levels=[1.5], colors="black", linewidths=0.9, extent=ext_ll, origin="upper", zorder=4)
            for i_, tn_ in enumerate(TERR_NAMES, start=1):
                ci_ = np.flatnonzero(terr == i_)
                lx_, ly_ = pts_ll(np.column_stack(cell_xy(np.median(rows_all[ci_]), np.median(cols_all[ci_]))))
                src_ = TERR_NAMES[2 - i_] if lab_ == "transferred" else tn_
                ax.text(np.ravel(lx_)[0], np.ravel(ly_)[0], f"{tn_}\n(scored by the {src_} model)" if lab_ == "transferred"
                        else f"{tn_}\n({np.sum(t_pos == i_)} occurrence cells)", fontsize=6, ha="center", va="center",
                        zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", lw=0.4, alpha=0.85))
            ax.set_title(f"{n}, {'fitted within each host domain' if lab_ == 'local' else 'transferred from the other domain'}", fontsize=9)
            geo_axes(ax, fs=6, scalebar=(r_ == 0 and c_ == 0))
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="Area percentile within the host domain")
    fig.legend(handles=[OCC_HANDLE, OUTSIDE_HANDLE], loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F18_transferred_vs_local_maps.png"); plt.close("all")

    print(f"Part 3 done: F1, F4, F5, F8, F11, F18 at {FIG_DPI} dpi")


def stage_8_3j_landsat_sensitivity_map():
    """STAGE 8.3j  Fig. S12 (file F19). BAGGING-PU WITH AND WITHOUT THE LANDSAT LAYERS
    What it does : (a) Bagging-PU on all sixteen layers and (b) Bagging-PU on the ten geophysical layers, on the same
                   colour scale, saved as a 600 dpi PNG and as Fig_S4.tif in figures_tiff_submission.
    Needs        : bpu_geo_pct from Stage 6.5, and the figure helpers of Stages 8.1a, 8.3a and 8.3b. If the kernel was
                   restarted, run those three cells first (each takes a few seconds), then this one.
    """
    global Image, SUB, _missing, ax, axs, fig, im, png
    global t, v
    from PIL import Image

    _missing = [h for h in ("label_panels", "to_ll", "geo_axes", "occ", "OCC_HANDLE", "ext_ll") if h not in globals()]
    if _missing:
        raise RuntimeError(f"Run Stages 8.1a, 8.3a and 8.3b first. Missing: {_missing}")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
    for ax, (v, t) in zip(axs, [(pct_full["Bagging-PU"], "Bagging-PU, all sixteen layers"),
                                (bpu_geo_pct, "Bagging-PU, ten geophysical layers")]):
        im = ax.imshow(to_ll(v), extent=ext_ll, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
        occ(ax, s=6); ax.set_title(t, fontsize=10)
        geo_axes(ax, fs=6, scalebar=(ax is axs[0]))
    fig.colorbar(im, ax=list(axs), shrink=0.8, label="Prospectivity percentile (share of area ranked lower)")
    fig.legend(handles=[OCC_HANDLE], loc="outside lower center", frameon=False, fontsize=9)
    png = FIGS / "F19_landsat_sensitivity_BaggingPU.png"
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=png); plt.close("all")

    SUB = OUT / "figures_tiff_submission"; SUB.mkdir(exist_ok=True)
    Image.open(png).convert("RGB").save(SUB / "Fig_S4.tif", format="TIFF", compression="tiff_lzw", dpi=(FIG_DPI, FIG_DPI))
    print("Saved", png.name, "and", (SUB / "Fig_S4.tif").resolve())


def stage_8_4_tiff_export():
    """STAGE 8.4  TIFF EXPORT
    What it does : PNG to TIFF, manuscript numbering and a resolution report.
    Check        : the last line must read "All 19 figures are at least 400 dpi".
    """
    global FIGS, Image, MIN_DPI, PAPER_NO, SUB, chk, dpi, im
    global low, missing, png, rgb, rows, tif
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    FIGS = OUT / "figures"
    SUB = OUT / "figures_tiff_submission"; SUB.mkdir(exist_ok=True)
    MIN_DPI = 400

    # file name -> figure number in the Computers & Geosciences manuscript (Figs 1 and 2 are not made here)
    PAPER_NO = {"F1_spatial_folds": "3", "F2_prediction_rate_curves": "4", "F20_anomaly_score_distributions": "5",
                "F4_prospectivity_maps": "6", "F11_targets_on_geology": "7", "F17_terrane_transfer": "8",
                "F18_transferred_vs_local_maps": "9",
                "F0_evidential_layers": "S1", "F3_hyperparameter_sensitivity": "S2", "F6_map_correlation": "S3",
                "F5_agreement_map": "S4", "F7_permutation_importance": "S5", "F8_uncertainty_MESS": "S6",
                "F9_geology_enrichment": "S7", "F10_predictors_by_class": "S8", "F12_target_profiles": "S9",
                "F14_validation_ROC": "S10", "F13_block_size_sensitivity": "S11",
                "F19_landsat_sensitivity_BaggingPU": "S12"}

    rows = []
    for png in sorted(FIGS.glob("*.png")):
        im = Image.open(png)
        dpi = round(float(im.info.get("dpi", (FIG_DPI, FIG_DPI))[0]))
        rgb = im.convert("RGB") if im.mode != "RGB" else im
        tif = png.with_suffix(".tif")
        rgb.save(tif, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
        if png.stem in PAPER_NO:
            rgb.save(SUB / f"Fig_{PAPER_NO[png.stem]}.tif", format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
        rows.append({"File": png.stem, "Paper figure": PAPER_NO.get(png.stem, "not used"),
                     "Width px": im.width, "Height px": im.height, "dpi": dpi,
                     "Print width at this dpi (cm)": round(im.width / dpi * 2.54, 1),
                     "OK (>= 400 dpi)": dpi >= MIN_DPI})
    chk = pd.DataFrame(rows)
    display(chk)
    low = chk[~chk["OK (>= 400 dpi)"]]
    if len(low):
        print(f"WARNING: {len(low)} figure(s) below {MIN_DPI} dpi. Run the 600 dpi cells first:", list(low.File))
    else:
        print(f"All {len(chk)} figures are at least {MIN_DPI} dpi.")
    missing = sorted(set(PAPER_NO) - set(chk.File))
    if missing:
        print("Not found in the figures folder (run their cells first):", missing)
    print("TIFFs beside the PNGs in:", FIGS.resolve())
    print("Manuscript-numbered TIFFs in:", SUB.resolve(), "(add Fig_1 and Fig_2 to this folder yourself)")



FIGURE_STAGES = [
    stage_8_1a_figure_settings,
    stage_8_1b_prediction_rate_curves,
    stage_8_1c_tuning_sensitivity,
    stage_8_1d_correlation_between_maps,
    stage_8_1e_transfer_results,
    stage_8_2a_short_layer_codes,
    stage_8_2b_roc_against_non_occurrence_points,
    stage_8_2c_block_size_sensitivity,
    stage_8_2d_geological_enrichment,
    stage_8_2e_permutation_importance,
    stage_8_2f_layers_by_prospectivity_class,
    stage_8_2g_target_profiles,
    stage_8_2h_anomaly_score_distributions,
    stage_8_3a_map_settings,
    stage_8_3b_map_helpers,
    stage_8_3c_the_sixteen_evidential_layers,
    stage_8_3d_spatial_folds,
    stage_8_3e_prospectivity_maps,
    stage_8_3f_agreement_map,
    stage_8_3g_uncertainty_and_extrapolation,
    stage_8_3h_targets_on_geology,
    stage_8_3i_transferred_versus_local_maps,
    stage_8_3j_landsat_sensitivity_map,
    stage_8_4_tiff_export,
]


def make_figures(ns=None):
    """Draw every figure and export the TIFFs. Needs the analysis stages of atwima_mpm to have run.
    ns is the namespace holding the results (by default the imported atwima_mpm module)."""
    _sync(ns)
    for f in FIGURE_STAGES:
        print(f"-- {f.__name__}")
        f()
