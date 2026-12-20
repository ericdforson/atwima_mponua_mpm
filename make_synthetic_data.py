"""
make_synthetic_data.py
----------------------
Builds a small synthetic dataset with the same structure as the (proprietary) Atwima Mponua data, so that the
workflow in atwima_mpm.py can be run end to end without the original data.

The synthetic data are NOT the study data and give different numbers. They only reproduce the file names,
fields, coordinate system and geometry that the workflow expects:

    Rasters/                       16 GeoTIFF predictors on one 100 m grid (UTM zone 30N, EPSG:32630)
    New_Known_Occurrences/
        merged_au_non_au_occ.shp   67 occurrence points (Target = 1) and 67 non-occurrence points (Target = 0)
    Geology/
        Geology_Atwima_Mponua_District.shp
                                   polygons with GEO_SYMBOL (unit code) and TECTONIC_D (tectonic domain)

Usage (from the repository root):
    python make_synthetic_data.py            # writes the three folders into ./data
    python make_synthetic_data.py --size 400 # larger grid (default 300 x 300 cells = 900 km2)

The paths in .env.example point to ./data, so copying .env.example to .env is enough to run the workflow.
"""
import argparse
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter
from shapely.geometry import Point, Polygon, box

LAYERS = ["RMI_negRTE", "B4_B3", "B4_B7", "B6_B2", "B6_B7", "FeO_Cr1", "OH_Cr1", "RMI_negRTE_1VD",
          "RMI_negRTE_LD", "K", "K_Th", "Th", "RMI_AS", "RMI_negRTE_TD", "U_Th", "U"]
CRS = "EPSG:32630"
CELL = 100.0
X0, Y0 = 600000.0, 730000.0          # upper-left corner of the grid (UTM metres)


def smooth_field(rng, n, sigma):
    f = gaussian_filter(rng.standard_normal((n, n)), sigma)
    return (f - f.mean()) / f.std()


def main(size, seed, root):
    rng = np.random.default_rng(seed)
    n = size
    width_m = n * CELL
    transform = from_origin(X0, Y0, CELL, CELL)
    yy, xx = np.mgrid[0:n, 0:n]
    xm = X0 + (xx + 0.5) * CELL                 # cell-centre eastings
    ym = Y0 - (yy + 0.5) * CELL                 # cell-centre northings

    # ---- geology: volcanic belt in the west, basin in the centre and east, a granitoid pluton inside the basin ----
    belt_edge = X0 + 0.30 * width_m
    cx, cy, rad = X0 + 0.62 * width_m, Y0 - 0.50 * width_m, 0.16 * width_m
    in_belt = xm < belt_edge
    in_plut = (xm - cx) ** 2 + (ym - cy) ** 2 < rad ** 2
    in_basin = ~in_belt & ~in_plut

    belt_poly = box(X0, Y0 - width_m, belt_edge, Y0)
    plut_poly = Point(cx, cy).buffer(rad, 64)
    basin_poly = box(belt_edge, Y0 - width_m, X0 + width_m, Y0).difference(plut_poly)
    # split the basin into three sedimentary units by northing
    ys = [Y0 - width_m, Y0 - 0.40 * width_m, Y0 - 0.70 * width_m, Y0]
    ys = sorted(ys)
    basin_units = []
    for code, (ya, yb) in zip(["bsa", "bsv", "bsw"], zip(ys[:-1], ys[1:])):
        basin_units.append((code, basin_poly.intersection(box(belt_edge, ya, X0 + width_m, yb))))
    geo = gpd.GeoDataFrame(
        {"GEO_SYMBOL": ["bvm"] + [c for c, _ in basin_units] + ["gsb"],
         "TECTONIC_D": ["Volcanic belt"] + ["Sedimentary and volcano-sedimentary basin"] * 3 + ["Plutonic suite"]},
        geometry=[belt_poly] + [g for _, g in basin_units] + [plut_poly], crs=CRS)

    # ---- occurrences: one cluster straddling the basin and the pluton margin ----
    ox, oy = cx - 0.55 * rad, cy                      # cluster centre on the western pluton contact
    occ = []
    while len(occ) < 67:
        p = (ox + rng.normal(0, 0.07 * width_m), oy + rng.normal(0, 0.11 * width_m))
        if belt_edge + 500 < p[0] < X0 + width_m - 500 and Y0 - width_m + 500 < p[1] < Y0 - 500:
            occ.append(p)
    occ = np.array(occ)
    dmin = np.median([np.sort(np.hypot(*(occ - q).T))[1] for q in occ])
    non = []
    while len(non) < 67:                               # random points within 15 km of the cluster, outside a buffer
        p = (ox + rng.uniform(-15000, 15000), oy + rng.uniform(-15000, 15000))
        if not (X0 + 300 < p[0] < X0 + width_m - 300 and Y0 - width_m + 300 < p[1] < Y0 - 300):
            continue
        if np.min(np.hypot(*(occ - p).T)) > dmin:
            non.append(p)
    non = np.array(non)

    # proximity to the cluster, used to give the occurrences a recognisable (but imperfect) signature
    prox = np.exp(-(((xm - ox) / (0.12 * width_m)) ** 2 + ((ym - oy) / (0.18 * width_m)) ** 2))

    # ---- predictors: smooth random fields plus domain contrasts and a weak occurrence signature ----
    dom = np.where(in_belt, 2.0, np.where(in_plut, 0.6, 0.0))
    out = {}
    out["RMI_negRTE"] = 40 * smooth_field(rng, n, 6) + 120 * dom
    out["RMI_negRTE_1VD"] = np.gradient(gaussian_filter(out["RMI_negRTE"], 2))[0] / CELL
    gx, gy = np.gradient(gaussian_filter(out["RMI_negRTE"], 2), CELL)
    out["RMI_AS"] = np.hypot(gx, gy)
    out["RMI_negRTE_TD"] = np.arctan2(out["RMI_negRTE_1VD"], np.hypot(gx, gy) + 1e-9)
    ld = 60 * smooth_field(rng, n, 10) + 110 * dom - 60 * prox + 100
    out["RMI_negRTE_LD"] = np.clip(255 * (ld - ld.min()) / (ld.max() - ld.min()), 0, 255)
    out["K"] = np.clip(1.2 + 0.4 * smooth_field(rng, n, 8) + 0.5 * prox - 0.3 * dom, 0.05, None)
    out["Th"] = np.clip(8 + 2 * smooth_field(rng, n, 8) + 2.5 * in_plut - 1.5 * prox, 0.5, None)
    out["U"] = np.clip(2 + 0.6 * smooth_field(rng, n, 8) + 0.5 * in_plut, 0.1, None)
    out["K_Th"] = out["K"] / out["Th"]
    out["U_Th"] = out["U"] / out["Th"]
    for name, w in [("B4_B3", 0.3), ("B4_B7", 0.2), ("B6_B2", 0.4), ("B6_B7", 0.3)]:
        out[name] = 1.0 + 0.15 * smooth_field(rng, n, 5) + w * 0.3 * prox
    out["FeO_Cr1"] = smooth_field(rng, n, 5) + 0.4 * prox
    out["OH_Cr1"] = smooth_field(rng, n, 5) + 0.6 * prox

    # ---- write everything ----
    root = Path(root)
    rdir = root / "Rasters"
    rdir.mkdir(parents=True, exist_ok=True)
    prof = dict(driver="GTiff", height=n, width=n, count=1, dtype="float32", crs=CRS, transform=transform,
                nodata=-9999.0, compress="deflate")
    for name in LAYERS:
        with rasterio.open(rdir / f"{name}.tif", "w", **prof) as dst:
            dst.write(out[name].astype("float32"), 1)

    pdir = root / "New_Known_Occurrences"
    pdir.mkdir(parents=True, exist_ok=True)
    pts = gpd.GeoDataFrame({"Target": [1] * len(occ) + [0] * len(non)},
                           geometry=[Point(p) for p in np.vstack([occ, non])], crs=CRS)
    pts.to_file(pdir / "merged_au_non_au_occ.shp")

    gdir = root / "Geology"
    gdir.mkdir(parents=True, exist_ok=True)
    geo.to_file(gdir / "Geology_Atwima_Mponua_District.shp")

    n_b = int(np.sum([basin_poly.contains(Point(p)) for p in occ]))
    print(f"Synthetic grid {n} x {n} cells ({(n * CELL / 1000) ** 2:.0f} km2) written to {root.resolve()}")
    print(f"Occurrences: {len(occ)} ({n_b} in the basin, {len(occ) - n_b} elsewhere), non-occurrence points: {len(non)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=300, help="grid size in cells per side (default 300)")
    ap.add_argument("--seed", type=int, default=7, help="random seed (default 7)")
    ap.add_argument("--out", default="data", help="output folder (default: ./data)")
    a = ap.parse_args()
    main(a.size, a.seed, a.out)
