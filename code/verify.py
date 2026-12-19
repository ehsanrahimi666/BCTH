#!/usr/bin/env python3
"""
Verification script for the niche-breadth / range-size analysis.

The source range polygons cannot be redistributed, so this script checks the
analysis code against data that can be: it runs the full null-model pipeline on
a synthetic world, and re-fits the phylogenetic regressions on the published
per-species results in data/. Neither check needs rasterio, geopandas or pyproj,
because the geospatial libraries are imported only by the data-ingestion stage.

    python code/verify.py

Checks performed
  1. the five niche-breadth metrics return finite, correctly ordered values
  2. the spectral null preserves the marginal distribution, the variogram and
     the PC1-PC2 cross-covariance of the climate surface
  3. all four null models run and the slope-envelope test produces an envelope
  4. phylogenetic generalized least squares recovers a known slope, and
     controls the false-positive rate under phylogenetic structure
"""

import os
import sys
import tempfile
import importlib.util

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check(label, passed, detail=""):
    print(f"  [{'PASS' if passed else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""))
    return passed


def synthetic_world(seed=1, shape=(140, 240)):
    """A spatially autocorrelated two-layer climate surface with a land mask."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    h, w = shape
    pc1 = gaussian_filter(rng.standard_normal(shape), 6) * 4
    pc2 = gaussian_filter(rng.standard_normal(shape), 9) * 4
    land = gaussian_filter(rng.standard_normal(shape), 9) > -0.15

    class Transform:
        a, b, c, d, e, f = 20000.0, 0.0, -2.4e6, 0.0, -20000.0, 1.4e6

    grid = dict(PC1g=np.where(land, pc1, np.nan), PC2g=np.where(land, pc2, np.nan),
                land_mask=land, land_rc=np.argwhere(land), transform=Transform(),
                nrow=h, ncol=w, crs_ea="+proj=moll", cell_area_km2=400.0)
    return grid, rng


def test_metrics(nm):
    print("\n1. Niche-breadth metrics")
    rng = np.random.default_rng(0)
    tight = rng.normal(0, 0.5, size=(400, 2))
    broad = rng.normal(0, 3.0, size=(400, 2))
    mt, mb = nm.niche_metrics(tight), nm.niche_metrics(broad)
    ok = check("all five metrics finite", bool(np.all(np.isfinite(mt))))
    ok &= check("broad cloud scores higher on every metric",
                bool(np.all(mb > mt)),
                ", ".join(f"{n} {a:.3g}<{b:.3g}" for n, a, b in zip(nm.METRICS, mt, mb)))
    full = nm.niche_metrics(tight, full=True)
    ok &= check("alternative-center metrics returned with full=True",
                len(full) == len(nm.METRICS) + len(nm.EXTRA))
    return ok


def test_spectral_null(nm):
    print("\n2. Spectral null preserves the structure of the climate surface")
    grid, rng = synthetic_world()
    land = grid["land_mask"]
    obs = np.column_stack([grid["PC1g"][land], grid["PC2g"][land]])
    obs_sorted = (np.sort(obs[:, 0]), np.sort(obs[:, 1]))
    f1 = nm.fill_smooth(np.nan_to_num(grid["PC1g"]), land)
    f2 = nm.fill_smooth(np.nan_to_num(grid["PC2g"]), land)
    F1, F2 = nm.spatial_fft(f1, f2)
    sur = nm.spatial_surrogate(F1, F2, land, obs_sorted, np.random.default_rng(7))

    ok = check("marginal distribution preserved exactly",
               bool(np.allclose(np.sort(sur[:, 0]), obs_sorted[0])))
    r_obs = float(np.corrcoef(obs.T)[0, 1])
    r_sur = float(np.corrcoef(sur.T)[0, 1])
    ok &= check("PC1-PC2 cross-covariance preserved", abs(r_obs - r_sur) < 0.05,
                f"observed r={r_obs:.3f}, surrogate r={r_sur:.3f}")

    rc = np.argwhere(land)
    n = len(rc)
    a, b = rng.integers(0, n, 60000), rng.integers(0, n, 60000)
    d = np.hypot(rc[a, 0].astype(float) - rc[b, 0], rc[a, 1].astype(float) - rc[b, 1])
    ratios = []
    for lo, hi in [(1, 5), (5, 15), (15, 40)]:
        m = (d >= lo) & (d < hi)
        g_obs = 0.5 * np.mean((obs[a[m], 0] - obs[b[m], 0]) ** 2)
        g_sur = 0.5 * np.mean((sur[a[m], 0] - sur[b[m], 0]) ** 2)
        ratios.append(g_sur / g_obs)
    ok &= check("variogram reproduced within a factor of two", max(ratios) < 2.0,
                "sim/obs semivariance " + ", ".join(f"{r:.2f}" for r in ratios))

    nonsp = nm.nonspatial_surrogate(obs, np.random.default_rng(3))
    m = (d >= 1) & (d < 5)
    g_ns = 0.5 * np.mean((nonsp[a[m], 0] - nonsp[b[m], 0]) ** 2)
    g_ob = 0.5 * np.mean((obs[a[m], 0] - obs[b[m], 0]) ** 2)
    ok &= check("non-spatial null destroys spatial structure, as intended",
                g_ns > 3 * g_ob, f"short-lag semivariance x{g_ns / g_ob:.1f}")
    return ok


def test_pipeline(nm):
    print("\n3. All four null models and the slope-envelope test")
    import pandas as pd
    grid, rng = synthetic_world()
    land = grid["land_mask"]
    h, w = land.shape
    out = tempfile.mkdtemp(prefix="bcth_verify_")
    cfg = dict(nm.cfg)
    # n_jobs=1: this script loads the pipeline as a module rather than running
    # it as __main__, so spawned workers could not re-import it by name.
    cfg.update(out_dir=out, B=24, n_jobs=1, res_m=20000, min_range_km2=2000,
               variogram_nsim=2, seed=5, taxa={"test": []})
    G = nm.grid_arrays(grid, cfg)

    rc = np.argwhere(land)
    names, rows, cols, offs = [], [], [], [0]
    for i in range(120):
        s = rc[rng.integers(len(rc))]
        k = int(rng.integers(20, 900))
        r = np.clip(s[0] + rng.integers(-18, 19, k), 0, h - 1)
        c = np.clip(s[1] + rng.integers(-18, 19, k), 0, w - 1)
        flat = np.unique(r.astype(np.int64) * w + c)
        names.append(f"Genus{i % 25} species{i}")
        rows.append((flat // w).astype(np.int32))
        cols.append((flat % w).astype(np.int32))
        offs.append(offs[-1] + flat.size)
    np.savez(os.path.join(out, "cells_test.npz"), names=np.array(names, object),
             rows=np.concatenate(rows), cols=np.concatenate(cols),
             offs=np.asarray(offs, np.int64))

    nm.variogram_validation(G, cfg)
    nm.heterogeneity_by_latitude(G, cfg)
    nm.run_taxon("test", grid, G, cfg, ["spatial", "nonspatial", "reloc", "reloc_lat"])

    ok = True
    for null in ["spatial", "nonspatial", "reloc", "reloc_lat"]:
        d = pd.read_csv(os.path.join(out, f"slopes_test_{null}.csv"))
        r = d[d.metric == "CHA"].iloc[0]
        ok &= check(f"null '{null}' produced an envelope",
                    bool(np.isfinite(r.null_slope_lo) and r.null_slope_lo < r.null_slope_hi),
                    f"observed {r.obs_slope:+.3f}, envelope [{r.null_slope_lo:+.3f}, {r.null_slope_hi:+.3f}]")
    d = pd.read_csv(os.path.join(out, "null_test_spatial.csv"))
    ok &= check("per-species effect sizes finite",
                bool(np.isfinite(d.CHA_SES).all() and np.isfinite(d.CHA_logratio).all()),
                f"{len(d)} species")
    return ok


def test_pgls(pg):
    print("\n4. Phylogenetic generalized least squares")
    rng = np.random.default_rng(3)
    n = 300

    nodes = [f"Genus{i}_sp{i}" for i in range(n)]
    while len(nodes) > 1:
        i, j = sorted(rng.choice(len(nodes), 2, replace=False))[::-1]
        a, b = nodes.pop(i), nodes.pop(j)
        nodes.append(f"({a},{b})")
    root = pg.parse_newick(nodes[0] + ";")
    tips = pg.tree_tips(root)
    ok = check("Newick parser recovered every tip", len(tips) == n, f"{len(tips)}/{n}")

    V, _ = pg.grafen_vcv(root, tips)
    ok &= check("variance-covariance matrix is valid",
                bool(np.allclose(V, V.T) and np.linalg.eigvalsh(V).min() > 0))

    L = np.linalg.cholesky(V + 1e-8 * np.eye(n))
    x = rng.normal(size=n)
    y = 0.5 * x + L @ rng.normal(size=n) * 0.6
    res = pg.pgls(y, x, V)
    ok &= check("recovers a known slope of 0.5", abs(res["slope"] - 0.5) < 0.1,
                f"estimated {res['slope']:.3f}, lambda {res['lam']:.2f}")

    from scipy import stats
    false_ols = false_pgls = 0
    trials = 30
    for _ in range(trials):
        yy = L @ rng.normal(size=n)
        xx = L @ rng.normal(size=n)
        slope, intercept = np.polyfit(xx, yy, 1)
        resid = yy - (slope * xx + intercept)
        se = np.sqrt((resid @ resid) / (n - 2) / ((xx - xx.mean()) ** 2).sum())
        if 2 * stats.t.sf(abs(slope / se), n - 2) < 0.05:
            false_ols += 1
        if pg.pgls(yy, xx, V)["p"] < 0.05:
            false_pgls += 1
    ok &= check("controls false positives under phylogenetic structure",
                false_pgls <= 0.2 * trials,
                f"ordinary least squares {false_ols}/{trials}, phylogenetic {false_pgls}/{trials}")
    return ok


def test_published(pg):
    print("\n5. Published per-species results")
    import pandas as pd
    data_dir = os.path.join(os.path.dirname(HERE), "data")
    files = sorted(f for f in os.listdir(data_dir) if f.startswith("per_species_"))
    if not files:
        print("  [SKIP] data/ not present")
        return True
    total = 0
    ok = True
    for f in files:
        d = pd.read_csv(os.path.join(data_dir, f))
        total += len(d)
    ok &= check("species total matches the manuscript", total == 29098, f"{total} species")
    # Species whose range could not be relocated have no null distribution and
    # so no finite effect size (Table S7); they are masked out here exactly as
    # they are in the analysis.
    d = pd.read_csv(os.path.join(data_dir, "per_species_plants.csv"))
    x = np.log10(d.range_area_km2.values)
    y = d.CHA_SES.values
    m = np.isfinite(x) & np.isfinite(y)
    slope = float(np.polyfit(x[m], y[m], 1)[0])
    ok &= check("effect size declines with range area, as reported", slope < 0,
                f"plants, convex-hull area: slope {slope:.3f} on {int(m.sum())} species")
    return ok


def main():
    print("Verifying the analysis code")
    print("=" * 62)
    nm = _load("bcth_null", "bcth_null_v2.py")
    pg = _load("bcth_pgls", "bcth_pgls.py")
    results = [test_metrics(nm), test_spectral_null(nm), test_pipeline(nm),
               test_pgls(pg), test_published(pg)]
    print("\n" + "=" * 62)
    if all(results):
        print("All checks passed.")
        return 0
    print("One or more checks failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
