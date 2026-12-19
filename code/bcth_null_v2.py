#!/usr/bin/env python3
# =============================================================================
#  Spatial null models for climatic niche-breadth metrics
#  Rahimi & Jung
# =============================================================================
#  Builds a global equal-area climatic space from WorldClim bioclimatic layers,
#  computes five niche-breadth metrics for each species range, and evaluates
#  the breadth-range-size relationship against four null models.
#
#  NULL MODELS (B iterations each)
#    A  in-place spectral   climate randomized while ranges stay fixed, using
#                           multivariate Fourier phase randomization, which
#                           preserves each layer's power spectrum (hence its
#                           variogram) and the PC1-PC2 cross-spectrum, followed
#                           by rank matching to the observed marginal
#                           distribution (after Chapman 2010). Free of the
#                           mid-domain effect (Colwell & Lees 2000).
#    B  non-spatial         climate permuted among land cells as PC1-PC2 pairs,
#                           preserving the joint distribution but destroying
#                           spatial structure.
#    C  relocation          the range template is moved to a random terrestrial
#                           location, preserving size, shape and internal
#                           structure.
#    D  relocation, banded  as C, with candidate locations restricted to within
#                           a latitude band of the species' own centroid.
#
#  INFERENCE
#    Slope-envelope test: the regression is refitted at every iteration, giving
#    a null distribution of regression coefficients against which the observed
#    coefficient is compared (Moore et al. 2018).
#    Standardized effect sizes and denominator-free log-ratios are also written
#    for each species, together with relocation diagnostics.
#
#  METRICS: EV, TD, MAD (dispersion); EA, CHA (extent).
#
#  USAGE
#      python bcth_null_v2.py                  # all taxa, all four nulls
#      python bcth_null_v2.py --nulls spatial  # a single null
#      python bcth_null_v2.py --taxa plants --B 199
#
#  Requires numpy, scipy, pandas, rasterio, geopandas (pyogrio), scikit-learn,
#  pyproj, joblib. Keep the __main__ guard (Windows spawn).
# =============================================================================

import os, re, glob, sys, json, time, argparse

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import numpy as np

os.environ.setdefault("OGR_GEOMETRY_ACCEPT_UNCLOSED_RING", "YES")
os.environ.setdefault("SHAPE_RESTORE_SHX", "YES")

# ============================== 0. CONFIG ====================================
# Input paths. Set these to the locations of the downloaded source data, or
# override them with the environment variables BCTH_BIO_DIR, BCTH_RANGE_DIR
# and BCTH_OUT_DIR. The source layers are not redistributed with this code:
# see the repository README for how to obtain them.
BIO_DIR   = os.environ.get("BCTH_BIO_DIR",   "data/worldclim_10m")
RANGE_DIR = os.environ.get("BCTH_RANGE_DIR", "data/ranges")
OUT_DIR   = os.environ.get("BCTH_OUT_DIR",   "output")

cfg = dict(
    # WorldClim v2.1 10-arc-minute GeoTIFFs (wc2.1_10m_bio_*.tif)
    bio_dir=BIO_DIR,
    bio_use=[3, 4, 14, 15],

    # Expert range polygons, dissolved to one feature per species. File names
    # are those of the IUCN/BirdLife downloads used here; adjust to match the
    # local copies. Several part files per taxon are merged automatically.
    taxa={
        "amphibians": [os.path.join(RANGE_DIR, "AMPHIBIANS_PART1.shp"),
                       os.path.join(RANGE_DIR, "AMPHIBIANS_PART2.shp")],
        "birds":      [os.path.join(RANGE_DIR, "BIRDS_PART1.shp"),
                       os.path.join(RANGE_DIR, "BIRDS_PART2.shp"),
                       os.path.join(RANGE_DIR, "BIRDS_PART3.shp"),
                       os.path.join(RANGE_DIR, "BIRDS_PART4.shp")],
        "mammals":    [os.path.join(RANGE_DIR, "MAMMALS_TERRESTRIAL.shp")],
        "plants":     [os.path.join(RANGE_DIR, "PLANTS_PART1.shp"),
                       os.path.join(RANGE_DIR, "PLANTS_PART2.shp"),
                       os.path.join(RANGE_DIR, "PLANTS_PART3.shp")],
        "reptiles":   [os.path.join(RANGE_DIR, "REPTILES_PART1.shp"),
                       os.path.join(RANGE_DIR, "REPTILES_PART2.shp")],
    },
    sp_field="sci_name",          # species-name field in the range shapefiles
    out_dir=OUT_DIR,
    grid_cache_in=None,           # optional path to a previously built PC grid

    # climatic space
    crs_ea="+proj=moll +lon_0=0 +datum=WGS84 +units=m +no_defs",   # ESRI:54009
    res_m=20000,                  # 20 km cells; every cell is 400 km2
    n_pc=2,

    B=999,                        # iterations per null model
    n_jobs=None,                  # worker processes; default cpu_count - 1

    # relocation nulls (C and D)
    min_on_land=0.90,             # minimum fraction of the template on land
    max_tries=80,                 # placement attempts before giving up
    max_frac_land=0.50,           # ranges larger than this are not relocated
    lat_band_deg=10.0,            # null D: latitude band around own centroid

    # range filter: one threshold on range area (5,000 km2 = 13 cells)
    min_range_km2=5000,
    max_range_km2=None,

    variogram_nsim=5,             # surrogate layers used to validate null A
    seed=20260828,                # fixed for reproducibility
)

METRICS = ["EV", "TD", "CHA", "MAD", "EA"]
EXTRA = ["EV_med", "TD_med", "MAD_mean"]     # alternative-center sensitivity
NULL_TYPES = ["spatial", "nonspatial", "reloc", "reloc_lat"]

# ============================== 1. METRICS ===================================
from scipy.spatial import ConvexHull


def _poly_area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _fmed(a):
    n = a.size
    if n == 0:
        return np.nan
    k = n // 2
    if n & 1:
        return np.partition(a, k)[k]
    p = np.partition(a, [k - 1, k])
    return 0.5 * (p[k - 1] + p[k])


def niche_metrics(P, full=False):
    """Breadth metrics for occupied points P (n x 2 in PC space).
    Order = METRICS (+ EXTRA when full=True). KDEA removed."""
    nm = len(METRICS) + (len(EXTRA) if full else 0)
    out = np.full(nm, np.nan)
    n = P.shape[0]
    if n < 3:
        return out
    x, y = P[:, 0], P[:, 1]
    mx, my = x.mean(), y.mean()
    cx, cy = x - mx, y - my
    d2 = cx * cx + cy * cy
    out[0] = d2.mean()                                    # EV  (mean-centered)
    out[1] = np.sqrt(d2).mean()                           # TD  (mean-centered)

    inv = 1.0 / (n - 1)
    c00 = (cx * cx).sum() * inv
    c11 = (cy * cy).sum() * inv
    c01 = (cx * cy).sum() * inv
    det = c00 * c11 - c01 * c01
    out[4] = np.pi * np.sqrt(det) if det > 0 else 0.0     # EA (dispersion ellipse)

    if det > 1e-12:                                       # CHA
        try:
            out[2] = _poly_area(P[ConvexHull(P, qhull_options="QJ").vertices])
        except Exception:
            out[2] = np.nan
    else:
        out[2] = 0.0

    m0, m1 = _fmed(x), _fmed(y)                           # MAD (median-centered)
    out[3] = (_fmed(np.abs(x - m0)) + _fmed(np.abs(y - m1))) / 2

    if full:
        d2m = (x - m0) ** 2 + (y - m1) ** 2
        out[5] = d2m.mean()                                            # EV_med
        out[6] = np.sqrt(d2m).mean()                                   # TD_med
        out[7] = (_fmed(np.abs(x - mx)) + _fmed(np.abs(y - my))) / 2   # MAD_mean
    return out


# ============================== 2. GLOBAL PC GRID ============================
# GDAL/PROJ imports stay inside functions: importing them in spawned workers
# segfaults on Windows. Workers need only numpy/scipy.

def build_pc_grid(cfg):
    import joblib
    cache = os.path.join(cfg["out_dir"], "pc_grid.pkl")
    if os.path.exists(cache):
        print("Loading cached PC grid:", cache)
        return joblib.load(cache)
    src = cfg.get("grid_cache_in")
    if src and os.path.exists(src):
        print("Reusing cached PC grid (identical climate space):", src)
        grid = joblib.load(src)
        os.makedirs(cfg["out_dir"], exist_ok=True)
        joblib.dump(grid, cache)
        return grid

    import rasterio
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    print("Building global equal-area PC grid ...")

    tifs = sorted(set(glob.glob(os.path.join(cfg["bio_dir"], "*bio*.tif")) +
                      glob.glob(os.path.join(cfg["bio_dir"], "*bio*.TIF"))))
    if not tifs:
        raise FileNotFoundError("No bioclim .tif in cfg['bio_dir']")

    def bnum(p):
        m = re.search(r"bio[_\-]?(\d+)", os.path.basename(p), re.I)
        return int(m.group(1)) if m else -1
    by_num = {bnum(p): p for p in tifs}
    missing = [b for b in cfg["bio_use"] if b not in by_num]
    if missing:
        raise FileNotFoundError(f"Missing BIO{missing}")
    paths = [by_num[b] for b in cfg["bio_use"]]

    with rasterio.open(paths[0]) as ref:
        src_crs, src_tr = ref.crs, ref.transform
        W, H = ref.width, ref.height
        l, b, r, t = ref.bounds
        nod = ref.nodata
    stack = np.stack([rasterio.open(p).read(1).astype("float32") for p in paths])
    if nod is not None:
        stack[stack == nod] = np.nan

    dst_tr, dw, dh = calculate_default_transform(
        src_crs, cfg["crs_ea"], W, H, l, b, r, t, resolution=cfg["res_m"])
    dst = np.full((len(paths), dh, dw), np.nan, "float32")
    for i in range(len(paths)):
        reproject(stack[i], dst[i], src_transform=src_tr, src_crs=src_crs,
                  dst_transform=dst_tr, dst_crs=cfg["crs_ea"],
                  resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)

    land = np.all(np.isfinite(dst), axis=0)
    vals = dst[:, land].T
    Xs = StandardScaler().fit_transform(vals)
    pca = PCA().fit(Xs)
    PC = pca.transform(Xs)[:, :cfg["n_pc"]]
    PC1g = np.full((dh, dw), np.nan); PC1g[land] = PC[:, 0]
    PC2g = np.full((dh, dw), np.nan); PC2g[land] = PC[:, 1]

    grid = dict(PC1g=PC1g, PC2g=PC2g, land_mask=land,
                land_rc=np.argwhere(land), transform=dst_tr, nrow=dh, ncol=dw,
                crs_ea=cfg["crs_ea"], cell_area_km2=(cfg["res_m"] / 1000.0) ** 2,
                loadings=pca.components_, var_explained=pca.explained_variance_ratio_,
                bio_use=cfg["bio_use"])
    os.makedirs(cfg["out_dir"], exist_ok=True)
    joblib.dump(grid, cache)
    import pandas as pd
    pd.DataFrame(pca.components_.T, index=[f"BIO{b}" for b in cfg["bio_use"]],
                 columns=[f"PC{i+1}" for i in range(pca.components_.shape[0])]
                 ).round(4).to_csv(os.path.join(cfg["out_dir"], "pca_loadings.csv"))
    return grid


def grid_arrays(grid, cfg):
    """Flatten the grid into the compact arrays every null model needs.
    Cached as .npz so worker processes load it without touching GDAL."""
    cache = os.path.join(cfg["out_dir"], "grid_arrays.npz")
    if os.path.exists(cache):
        return dict(np.load(cache, allow_pickle=False))

    land = grid["land_mask"]
    nrow, ncol = grid["nrow"], grid["ncol"]
    land_rc = np.argwhere(land).astype(np.int32)
    n_land = land_rc.shape[0]

    pc_land = np.column_stack([grid["PC1g"][land], grid["PC2g"][land]]).astype(np.float64)

    # full-grid flat index -> position in pc_land, -1 at sea
    land_lut = np.full(nrow * ncol, -1, np.int32)
    land_lut[land_rc[:, 0].astype(np.int64) * ncol + land_rc[:, 1]] = \
        np.arange(n_land, dtype=np.int32)

    # latitude/longitude of every land cell (needed for NULL D and for the
    # latitudinal analyses)
    tr = grid["transform"]
    xs = tr.c + (land_rc[:, 1] + 0.5) * tr.a
    ys = tr.f + (land_rc[:, 0] + 0.5) * tr.e
    try:
        from pyproj import Transformer
        t = Transformer.from_crs(grid["crs_ea"], "EPSG:4326", always_xy=True)
        lon, lat = t.transform(xs, ys)
    except Exception as e:                     # analytic inverse Mollweide
        print(f"  pyproj unavailable ({e}); using analytic inverse Mollweide")
        R = 6371007.181                        # authalic radius, as PROJ uses
        th = np.arcsin(np.clip(ys / (R * np.sqrt(2.0)), -1, 1))
        lat = np.degrees(np.arcsin(np.clip((2 * th + np.sin(2 * th)) / np.pi, -1, 1)))
        lon = np.degrees(np.pi * xs / (2 * R * np.sqrt(2.0) * np.maximum(np.cos(th), 1e-9)))
    lat = np.asarray(lat, float); lon = np.asarray(lon, float)
    bad = ~np.isfinite(lat)
    if bad.any():
        lat[bad] = 0.0; lon[bad] = 0.0

    order_lat = np.argsort(lat).astype(np.int32)     # for fast band selection

    print("  gap-filling climate layers for the spectral null ...")
    fill1 = fill_smooth(np.nan_to_num(grid["PC1g"], nan=0.0), land)
    fill2 = fill_smooth(np.nan_to_num(grid["PC2g"], nan=0.0), land)

    out = dict(pc_land=pc_land, fill1=fill1.astype(np.float32),
               fill2=fill2.astype(np.float32), land_lut=land_lut, land_rc=land_rc,
               land_lat=np.asarray(lat, np.float32), land_lon=np.asarray(lon, np.float32),
               order_lat=order_lat, lat_sorted=np.asarray(lat, np.float32)[order_lat],
               PC1g=np.nan_to_num(grid["PC1g"], nan=0.0).astype(np.float32),
               PC2g=np.nan_to_num(grid["PC2g"], nan=0.0).astype(np.float32),
               land_mask=land, nrow=np.int64(nrow), ncol=np.int64(ncol),
               cell_area_km2=np.float64(grid["cell_area_km2"]))
    np.savez(cache, **out)
    return out


# ============================== 3. POLYGONS -> CELLS =========================
def geom_cells(geom, base_tr, nrow, ncol):
    """Rows/cols of grid cells whose center falls inside geom (windowed).

    all_touched=False selects only cells whose center lies inside the polygon.
    all_touched=True would count every cell the polygon intersects, which
    overestimates range area, most strongly for small and narrow ranges."""
    from rasterio.features import rasterize
    from rasterio.windows import Window, transform as win_transform
    minx, miny, maxx, maxy = geom.bounds
    inv = ~base_tr
    c0f, r0f = inv * (minx, maxy)
    c1f, r1f = inv * (maxx, miny)
    c0, c1 = int(np.floor(min(c0f, c1f))), int(np.ceil(max(c0f, c1f)))
    r0, r1 = int(np.floor(min(r0f, r1f))), int(np.ceil(max(r0f, r1f)))
    c0, r0 = max(0, c0), max(0, r0)
    c1, r1 = min(ncol, c1), min(nrow, r1)
    if c1 <= c0 or r1 <= r0:
        return np.array([], int), np.array([], int)
    wt = win_transform(Window(c0, r0, c1 - c0, r1 - r0), base_tr)
    mask = rasterize([(geom, 1)], out_shape=(r1 - r0, c1 - c0), transform=wt,
                     fill=0, all_touched=False, dtype="uint8")
    rr, cc = np.where(mask > 0)
    return rr + r0, cc + c0


def _read_with_pyshp(path):
    """Last-resort reader: pull records one at a time so a single corrupt
    geometry cannot abort the whole shapefile."""
    import shapefile
    from shapely.geometry import shape as shp_shape
    import geopandas as gpd
    import pandas as pd
    sf = shapefile.Reader(path)
    recs, geoms = [], []
    flds = [f[0] for f in sf.fields[1:]]
    for i in range(len(sf)):
        try:
            sr = sf.shapeRecord(i)
            g = shp_shape(sr.shape.__geo_interface__)
            if not g.is_valid:
                g = g.buffer(0)
            geoms.append(g)
            recs.append(dict(zip(flds, sr.record)))
        except Exception:
            continue
    crs = None
    prj = os.path.splitext(path)[0] + ".prj"
    if os.path.exists(prj):
        crs = open(prj).read()
    return gpd.GeoDataFrame(pd.DataFrame(recs), geometry=geoms, crs=crs)


def read_ranges(path):
    import geopandas as gpd
    for kw in (dict(engine="pyogrio", on_invalid="warn"),
               dict(engine="pyogrio"), dict(engine="fiona"), None):
        try:
            return gpd.read_file(path) if kw is None else gpd.read_file(path, **kw)
        except Exception as e:
            last = e
    print("   pyogrio/fiona failed -> pyshp sequential recovery:", last)
    return _read_with_pyshp(path)


def species_cells_cached(taxon, paths, grid, cfg):
    """Rasterise each species once and cache (rows, cols) in CSR layout.
    Every null model then just indexes into arrays -- no GDAL, no re-reading."""
    cache = os.path.join(cfg["out_dir"], f"cells_{taxon}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["names"], z["rows"], z["cols"], z["offs"]

    ncol = grid["ncol"]
    cellsets, skipped = {}, 0
    for p in paths:
        print("   reading", os.path.basename(p))
        gdf = read_ranges(p)
        if cfg["sp_field"] not in gdf.columns:
            raise KeyError(f"'{cfg['sp_field']}' missing in {p}: {list(gdf.columns)}")
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].to_crs(grid["crs_ea"])
        for name, geom in zip(gdf[cfg["sp_field"]].values, gdf.geometry.values):
            if geom is None or geom.is_empty or name is None or not str(name).strip():
                continue
            try:
                rr, cc = geom_cells(geom, grid["transform"], grid["nrow"], ncol)
            except Exception:
                try:
                    rr, cc = geom_cells(geom.buffer(0), grid["transform"], grid["nrow"], ncol)
                except Exception:
                    skipped += 1
                    continue
            if rr.size:
                cellsets.setdefault(str(name), []).append(rr.astype(np.int64) * ncol + cc)
    if skipped:
        print(f"   (skipped {skipped} unrepairable features)")

    names, rows, cols, offs = [], [], [], [0]
    for name in sorted(cellsets):
        flat = np.unique(np.concatenate(cellsets[name]))
        names.append(name)
        rows.append((flat // ncol).astype(np.int32))
        cols.append((flat % ncol).astype(np.int32))
        offs.append(offs[-1] + flat.size)
    rows = np.concatenate(rows).astype(np.int32)
    cols = np.concatenate(cols).astype(np.int32)
    offs = np.asarray(offs, np.int64)
    np.savez(cache, names=np.array(names, object), rows=rows, cols=cols, offs=offs)
    return np.array(names, object), rows, cols, offs


# ============================== 4. NULL SURFACES =============================
def _rank_match(sim, obs_sorted):
    out = np.empty_like(sim)
    out[np.argsort(sim, kind="stable")] = obs_sorted
    return out


def fill_smooth(a, land, sweeps=30):
    """Fill sea cells smoothly before the FFT, using a coarse-to-fine solver.

    Filling the ocean with zeros places a step discontinuity
    along every coastline, injecting spurious high-frequency power that phase
    randomization then spreads over the land, making the surrogate climate far
    rougher than reality at short lags. Plain Jacobi relaxation cannot fix it
    either -- diffusion needs O(d^2) sweeps and the Pacific is ~278 cells wide
    (~77,000 sweeps), so a few hundred sweeps leaves the discontinuity intact.
    Solving on an image pyramid converges in O(N) and measurably reduces the
    surrogate's excess roughness. A residual excess remains (see
    variogram_validation.csv). The latitude-constrained relocation null, which
    samples the real climate surface, is run alongside for this reason."""
    from scipy.ndimage import zoom

    def rec(v, m, depth):
        if min(v.shape) <= 8 or depth > 8:
            return np.where(m, v, v[m].mean() if m.any() else 0.0)
        h2, w2 = v.shape[0] // 2, v.shape[1] // 2
        vs = v[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2)
        ms = m[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2)
        cnt = ms.sum((1, 3))
        vc = np.where(cnt > 0, (vs * ms).sum((1, 3)) / np.maximum(cnt, 1), 0.0)
        fc = rec(vc, cnt > 0, depth + 1)
        up = zoom(fc, (v.shape[0] / fc.shape[0], v.shape[1] / fc.shape[1]), order=1)
        up = up[:v.shape[0], :v.shape[1]]
        f = np.where(m, v, up)
        sea = ~m
        for _ in range(sweeps):
            sm = 0.25 * (np.roll(f, 1, 0) + np.roll(f, -1, 0) +
                         np.roll(f, 1, 1) + np.roll(f, -1, 1))
            f[sea] = sm[sea]
        f[m] = v[m]
        return f

    return rec(a.astype(np.float64), land, 0)


def spatial_fft(fill1, fill2):
    """FFT of the gap-filled layers. Constant across iterations, so compute once."""
    f1 = fill1.astype(np.float64); f2 = fill2.astype(np.float64)
    return np.fft.fft2(f1 - f1.mean()), np.fft.fft2(f2 - f2.mean())


def spatial_surrogate(F1, F2, land, obs_sorted, rng):
    """NULL A. Randomize the climate while preserving its spatial structure.

    Multivariate Fourier phase randomization: multiplying the FFT of BOTH PC
    layers by the SAME random phase field leaves |F| untouched (so each layer
    keeps its power spectrum, i.e. its autocovariance/variogram) and leaves
    F1*conj(F2) untouched (so PC1 and PC2 keep their cross-covariance). Values
    are then rank-matched to the observed marginal distribution, following
    Chapman (2010) as used by Moore et al. (2018).

    Ranges do not move, so the null is not affected by displacement and is free
    of the mid-domain effect (Colwell & Lees 2000). Like any stationary null,
    including the Matern field of Moore et al. (2018), it homogenizes
    geographic variation in local climatic heterogeneity, which is why the
    latitude-constrained relocation null is reported alongside it."""
    ph = np.exp(1j * np.angle(np.fft.fft2(rng.standard_normal(F1.shape))))
    s1 = np.real(np.fft.ifft2(F1 * ph))[land]
    s2 = np.real(np.fft.ifft2(F2 * ph))[land]
    return np.column_stack([_rank_match(s1, obs_sorted[0]),
                            _rank_match(s2, obs_sorted[1])])


def nonspatial_surrogate(pc_land, rng):
    """NULL B (Moore et al.'s non-spatial null). Destroy spatial structure
    completely by permuting land cells, keeping the joint climate distribution
    exactly (PC1/PC2 permuted as pairs). The gap between NULL A and NULL B is
    the contribution of spatial autocorrelation itself."""
    return pc_land[rng.permutation(pc_land.shape[0])]


def relocate_indices(rr, cc, G, rng, cfg, lat_lo=None, lat_hi=None):
    """NULL C / NULL D. Move the exact range stamp to a random land seed.
    Returns (land indices, retained fraction) or (None, nan) if placement fails."""
    land_lut, nrow, ncol = G["land_lut"], int(G["nrow"]), int(G["ncol"])
    r0, c0 = int(round(rr.mean())), int(round(cc.mean()))
    dr, dc = rr - r0, cc - c0
    k = rr.size

    if lat_lo is None:
        pool = G["land_rc"]
        npool = pool.shape[0]
        pick = lambda: pool[rng.integers(npool)]
    else:
        lo = np.searchsorted(G["lat_sorted"], lat_lo, "left")
        hi = np.searchsorted(G["lat_sorted"], lat_hi, "right")
        if hi - lo < 10:
            return None, np.nan
        idx, pool = G["order_lat"], G["land_rc"]
        pick = lambda: pool[idx[rng.integers(lo, hi)]]

    for _ in range(int(cfg["max_tries"])):
        s = pick()
        nr, nc = dr + int(s[0]), dc + int(s[1])
        ok = (nr >= 0) & (nr < nrow) & (nc >= 0) & (nc < ncol)
        if not ok.any():
            continue
        li = land_lut[nr[ok].astype(np.int64) * ncol + nc[ok]]
        li = li[li >= 0]
        frac = li.size / k
        if frac >= cfg["min_on_land"]:
            return li, frac
    return None, np.nan


# ============================== 5. ITERATION WORKER ==========================
def _fit(y, x):
    ok = np.isfinite(y) & np.isfinite(x)
    n = int(ok.sum())
    if n < 10:
        return np.nan, np.nan
    xx, yy = x[ok], y[ok]
    b1, b0 = np.polyfit(xx, yy, 1)
    resid = yy - (b1 * xx + b0)
    sst = ((yy - yy.mean()) ** 2).sum()
    return b1, (1 - (resid ** 2).sum() / sst) if sst > 0 else np.nan


_W = {}


def _init_worker(out_dir, taxon):
    """Load the shared arrays once per worker process (no GDAL here)."""
    G = dict(np.load(os.path.join(out_dir, "grid_arrays.npz"), allow_pickle=False))
    z = np.load(os.path.join(out_dir, f"cells_{taxon}.npz"), allow_pickle=True)
    k = np.load(os.path.join(out_dir, f"keep_{taxon}.npz"), allow_pickle=False)
    F1, F2 = spatial_fft(G["fill1"], G["fill2"])
    _W.update(G=G, rows=z["rows"], cols=z["cols"], offs=z["offs"],
              keep=k["keep"], obs=k["obs"], logarea=k["logarea"],
              cent_lat=k["cent_lat"], F1=F1, F2=F2,
              obs_sorted=(np.sort(G["pc_land"][:, 0]), np.sort(G["pc_land"][:, 1])))


def _run_iters(args):
    """Compute all species' metrics for a block of iterations of one null.
    Returns Welford sums (for SES) + per-iteration slopes (for the envelope
    test), so memory stays O(n_species) rather than O(n_species x B)."""
    null_type, iters, seed0, cfgm = args
    G = _W["G"]
    rows, cols, offs, keep = _W["rows"], _W["cols"], _W["offs"], _W["keep"]
    obs, logarea = _W["obs"], _W["logarea"]
    pc_land, land = G["pc_land"], G["land_mask"]
    nsp, nm = obs.shape

    s1 = np.zeros((nsp, nm)); s2 = np.zeros((nsp, nm))
    cnt = np.zeros((nsp, nm), np.int32)
    ge = np.zeros((nsp, nm), np.int32); le = np.zeros((nsp, nm), np.int32)
    fr_sum = np.zeros(nsp); fr_cnt = np.zeros(nsp, np.int32)
    slopes = np.full((len(iters), nm), np.nan)
    r2s = np.full((len(iters), nm), np.nan)

    for bi, b in enumerate(iters):
        rng = np.random.default_rng(seed0 + b)
        M = np.full((nsp, nm), np.nan)

        if null_type in ("spatial", "nonspatial"):
            pcl = (spatial_surrogate(_W["F1"], _W["F2"], land, _W["obs_sorted"], rng)
                   if null_type == "spatial" else nonspatial_surrogate(pc_land, rng))
            for si in range(nsp):
                j = keep[si]
                li = G["land_lut"][rows[offs[j]:offs[j + 1]].astype(np.int64) * int(G["ncol"])
                                   + cols[offs[j]:offs[j + 1]]]
                li = li[li >= 0]
                if li.size >= 3:
                    M[si] = niche_metrics(pcl[li])
        else:
            band = None if null_type == "reloc" else float(cfgm["lat_band_deg"])
            for si in range(nsp):
                j = keep[si]
                rr = rows[offs[j]:offs[j + 1]]
                cc = cols[offs[j]:offs[j + 1]]
                lo = hi = None
                if band is not None:
                    lo, hi = _W["cent_lat"][si] - band, _W["cent_lat"][si] + band
                li, frac = relocate_indices(rr, cc, G, rng, cfgm, lo, hi)
                if li is not None and li.size >= 3:
                    M[si] = niche_metrics(pc_land[li])
                    fr_sum[si] += frac; fr_cnt[si] += 1

        ok = np.isfinite(M)
        s1[ok] += M[ok]; s2[ok] += M[ok] ** 2; cnt += ok
        ge += (ok & (M >= obs)); le += (ok & (M <= obs))
        for m in range(nm):
            slopes[bi, m], r2s[bi, m] = _fit(np.sqrt(np.clip(M[:, m], 0, None)), logarea)

    return s1, s2, cnt, ge, le, fr_sum, fr_cnt, slopes, r2s


# ============================== 6. DRIVER ===================================
def run_taxon(taxon, grid, G, cfg, nulls):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    out_dir = cfg["out_dir"]
    names, rows, cols, offs = species_cells_cached(taxon, cfg["taxa"][taxon], grid, cfg)
    ncol, cell_area = int(G["ncol"]), float(G["cell_area_km2"])
    land_lut = G["land_lut"]

    # ---- observed metrics, filter, centroids -------------------------------
    print(f"  computing observed metrics for {len(names)} ranges ...")
    nm_full = len(METRICS) + len(EXTRA)
    obs_rows, keep_idx, obs_keep, cent = [], [], [], []
    for j, name in enumerate(names):
        rr = rows[offs[j]:offs[j + 1]]
        cc = cols[offs[j]:offs[j + 1]]
        li = land_lut[rr.astype(np.int64) * ncol + cc]
        good = li >= 0
        li = li[good]
        k = li.size
        area = k * cell_area
        passes = (area >= (cfg["min_range_km2"] or 0) and
                  (cfg["max_range_km2"] is None or area <= cfg["max_range_km2"]) and k >= 3)
        row = dict(species=name, taxon=taxon, k=int(k), range_area_km2=area, kept=bool(passes))
        if passes:
            m = niche_metrics(G["pc_land"][li], full=True)
            for q, nmn in enumerate(METRICS + EXTRA):
                row[f"obs_{nmn}"] = m[q]
            row["cent_lat"] = float(np.mean(G["land_lat"][li]))
            row["cent_lon"] = float(np.mean(G["land_lon"][li]))
            keep_idx.append(j); obs_keep.append(m[:len(METRICS)]); cent.append(row["cent_lat"])
        obs_rows.append(row)
    obs_df = pd.DataFrame(obs_rows)
    obs_df.to_csv(os.path.join(out_dir, f"obs_{taxon}.csv"), index=False)

    keep_idx = np.asarray(keep_idx, np.int64)
    obs_keep = np.asarray(obs_keep, float)
    logarea = np.log10(obs_df.loc[obs_df.kept, "range_area_km2"].values)
    np.savez(os.path.join(out_dir, f"keep_{taxon}.npz"), keep=keep_idx, obs=obs_keep,
             logarea=logarea, cent_lat=np.asarray(cent, float))
    print(f"  {len(keep_idx)} species retained (>= {cfg['min_range_km2']} km2)")

    # observed slopes, for the envelope test
    obs_slope = {}
    for m, nmn in enumerate(METRICS):
        obs_slope[nmn] = _fit(np.sqrt(np.clip(obs_keep[:, m], 0, None)), logarea)

    nsp, nmv = obs_keep.shape
    n_jobs = cfg["n_jobs"] or max(1, (os.cpu_count() or 2) - 1)
    cfgm = dict(min_on_land=cfg["min_on_land"], max_tries=cfg["max_tries"],
                lat_band_deg=cfg["lat_band_deg"])

    for null_type in nulls:
        tag = f"{taxon}_{null_type}"
        done = os.path.join(out_dir, f"null_{tag}.csv")
        if os.path.exists(done):
            print(f"  [skip] {tag} already done")
            continue
        t0 = time.time()
        B = int(cfg["B"])
        blocks = np.array_split(np.arange(B), n_jobs * 2)
        blocks = [b for b in blocks if b.size]
        seed0 = cfg["seed"] + abs(hash(tag)) % 10_000
        args = [(null_type, blk, seed0, cfgm) for blk in blocks]

        S1 = np.zeros((nsp, nmv)); S2 = np.zeros((nsp, nmv))
        CNT = np.zeros((nsp, nmv), np.int64)
        GE = np.zeros((nsp, nmv), np.int64); LE = np.zeros((nsp, nmv), np.int64)
        FS = np.zeros(nsp); FC = np.zeros(nsp, np.int64)
        SL, R2 = [], []
        try:
            if n_jobs == 1:
                raise RuntimeError("single worker requested; running serially")
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx,
                                     initializer=_init_worker,
                                     initargs=(out_dir, taxon)) as ex:
                for r in ex.map(_run_iters, args):
                    s1, s2, c, g, l, fs, fc, sl, r2 = r
                    S1 += s1; S2 += s2; CNT += c; GE += g; LE += l; FS += fs; FC += fc
                    SL.append(sl); R2.append(r2)
        except Exception as e:                       # guaranteed serial fallback
            if n_jobs != 1:
                print(f"  parallel execution unavailable ({e}); running serially")
            _init_worker(out_dir, taxon)
            S1[:] = S2[:] = 0; CNT[:] = GE[:] = LE[:] = 0; FS[:] = 0; FC[:] = 0
            SL, R2 = [], []
            for a in args:
                s1, s2, c, g, l, fs, fc, sl, r2 = _run_iters(a)
                S1 += s1; S2 += s2; CNT += c; GE += g; LE += l; FS += fs; FC += fc
                SL.append(sl); R2.append(r2)

        SL = np.vstack(SL); R2 = np.vstack(R2)
        mean = np.where(CNT > 0, S1 / np.maximum(CNT, 1), np.nan)
        var = np.where(CNT > 1, (S2 - CNT * mean ** 2) / np.maximum(CNT - 1, 1), np.nan)
        sd = np.sqrt(np.clip(var, 0, None))

        out = dict(species=obs_df.loc[obs_df.kept, "species"].values,
                   range_area_km2=obs_df.loc[obs_df.kept, "range_area_km2"].values,
                   cent_lat=obs_df.loc[obs_df.kept, "cent_lat"].values,
                   n_null=CNT[:, 0],
                   reloc_frac=np.where(FC > 0, FS / np.maximum(FC, 1), np.nan))
        for m, nmn in enumerate(METRICS):
            o = obs_keep[:, m]
            with np.errstate(divide="ignore", invalid="ignore"):
                ses = (o - mean[:, m]) / sd[:, m]
                lr = np.log(o / mean[:, m])
            p = 2.0 * np.minimum(GE[:, m] + 1, LE[:, m] + 1) / (CNT[:, m] + 1)
            out[f"{nmn}_null_mean"] = mean[:, m]
            out[f"{nmn}_null_sd"] = sd[:, m]
            out[f"{nmn}_SES"] = ses
            out[f"{nmn}_logratio"] = lr          # denominator-free effect size
            out[f"{nmn}_p"] = np.minimum(p, 1.0)
        pd.DataFrame(out).to_csv(done, index=False)

        # slope-envelope test (Moore et al. 2018)
        env = []
        for m, nmn in enumerate(METRICS):
            s = SL[:, m][np.isfinite(SL[:, m])]
            ob, obr2 = obs_slope[nmn]
            lo, hi = (np.percentile(s, [2.5, 97.5]) if s.size else (np.nan, np.nan))
            pv = (2.0 * min((s >= ob).sum() + 1, (s <= ob).sum() + 1) / (s.size + 1)
                  if s.size else np.nan)
            env.append(dict(taxon=taxon, null=null_type, metric=nmn, n=nsp,
                            obs_slope=ob, obs_r2=obr2,
                            null_slope_mean=s.mean() if s.size else np.nan,
                            null_slope_lo=lo, null_slope_hi=hi,
                            inside_95=bool(lo <= ob <= hi) if s.size else None,
                            p_slope=pv,
                            null_r2_mean=np.nanmean(R2[:, m])))
        pd.DataFrame(env).to_csv(os.path.join(out_dir, f"slopes_{tag}.csv"), index=False)
        np.savez(os.path.join(out_dir, f"slopedist_{tag}.npz"), slopes=SL, r2=R2,
                 metrics=np.array(METRICS, object))
        print(f"  {tag}: done in {(time.time()-t0)/60:.1f} min")


def variogram_validation(G, cfg):
    """Show the simulated climate keeps the observed spatial structure
    (parallels Moore et al. Fig. 2f). Saves semivariance by distance bin."""
    import pandas as pd
    fout = os.path.join(cfg["out_dir"], "variogram_validation.csv")
    if os.path.exists(fout):
        return
    rng = np.random.default_rng(cfg["seed"])
    land = G["land_mask"]
    rc, pc = G["land_rc"], G["pc_land"]
    n = rc.shape[0]
    a, b = rng.integers(0, n, 60000), rng.integers(0, n, 60000)
    d = np.hypot(rc[a, 0].astype(float) - rc[b, 0], rc[a, 1].astype(float) - rc[b, 1]) \
        * (cfg["res_m"] / 1000.0)
    bins = np.linspace(0, 5000, 26)
    which = np.digitize(d, bins) - 1
    rows = []
    obs_sorted = (np.sort(pc[:, 0]), np.sort(pc[:, 1]))
    F1, F2 = spatial_fft(G["fill1"], G["fill2"])
    sets = [("observed", pc)]
    for s in range(cfg["variogram_nsim"]):
        sets.append((f"spatial_sim{s+1}",
                     spatial_surrogate(F1, F2, land, obs_sorted,
                                       np.random.default_rng(cfg["seed"] + 500 + s))))
    sets.append(("nonspatial_sim1", nonspatial_surrogate(pc, np.random.default_rng(7))))
    for lab, arr in sets:
        for k in range(2):
            g = 0.5 * (arr[a, k] - arr[b, k]) ** 2
            for i in range(len(bins) - 1):
                sel = which == i
                if sel.sum() > 50:
                    rows.append(dict(layer=f"PC{k+1}", source=lab,
                                     dist_km=0.5 * (bins[i] + bins[i + 1]),
                                     semivariance=float(g[sel].mean())))
    pd.DataFrame(rows).to_csv(fout, index=False)
    print("Saved variogram validation.")


def heterogeneity_by_latitude(G, cfg):
    """Measure how LOCAL climatic heterogeneity varies with latitude.

    Claims about how climatic heterogeneity varies with latitude differ in the
    literature, so the gradient is measured directly rather than assumed. For
    each land cell the standard deviation of PC1 and PC2 is computed within
    neighborhoods of several radii (the climate a range of that size would
    sample at that location), then summarized by latitude band."""
    import pandas as pd
    fout = os.path.join(cfg["out_dir"], "heterogeneity_by_latitude.csv")
    if os.path.exists(fout):
        return
    from scipy.ndimage import uniform_filter
    land = G["land_mask"]
    rows = []
    for k, name in enumerate(["PC1", "PC2"]):
        full = np.zeros(land.shape, np.float64)
        full[land] = G["pc_land"][:, k]
        msk = land.astype(np.float64)
        for radius_cells in (5, 15, 40):          # ~100, 300, 800 km
            w = 2 * radius_cells + 1
            num = uniform_filter(full, w, mode="nearest")
            den = uniform_filter(msk, w, mode="nearest")
            mean = num / np.maximum(den, 1e-9)
            num2 = uniform_filter(full ** 2, w, mode="nearest")
            var = num2 / np.maximum(den, 1e-9) - mean ** 2
            sd = np.sqrt(np.clip(var, 0, None))[land]
            lat = G["land_lat"]
            bins = np.arange(-90, 91, 10)
            which = np.digitize(lat, bins) - 1
            for i in range(len(bins) - 1):
                sel = which == i
                if sel.sum() > 30:
                    rows.append(dict(layer=name, radius_km=radius_cells * cfg["res_m"] / 1000,
                                     lat_mid=0.5 * (bins[i] + bins[i + 1]),
                                     abs_lat_mid=abs(0.5 * (bins[i] + bins[i + 1])),
                                     n_cells=int(sel.sum()),
                                     mean_local_sd=float(sd[sel].mean())))
    pd.DataFrame(rows).to_csv(fout, index=False)
    print("Saved local-heterogeneity-by-latitude table.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taxa", nargs="*", default=None)
    ap.add_argument("--nulls", nargs="*", default=NULL_TYPES, choices=NULL_TYPES)
    ap.add_argument("--B", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.B: cfg["B"] = a.B
    if a.jobs: cfg["n_jobs"] = a.jobs
    if a.out: cfg["out_dir"] = a.out
    os.makedirs(cfg["out_dir"], exist_ok=True)

    if " " in os.path.basename(__file__) or "(" in os.path.basename(__file__):
        print("WARNING: rename this file to have no spaces/parentheses "
              "(Windows spawn re-imports it by name).")

    grid = build_pc_grid(cfg)
    G = grid_arrays(grid, cfg)
    print(f"Grid: {int(G['nrow'])}x{int(G['ncol'])}, "
          f"{G['pc_land'].shape[0]:,} land cells, "
          f"{float(G['cell_area_km2']):.0f} km2/cell")
    variogram_validation(G, cfg)
    heterogeneity_by_latitude(G, cfg)

    taxa = a.taxa or list(cfg["taxa"])
    for t in taxa:
        print(f"\n=== {t} ===")
        run_taxon(t, grid, G, cfg, a.nulls)

    # merge summaries
    import pandas as pd
    sl = [pd.read_csv(os.path.join(cfg["out_dir"], f))
          for f in os.listdir(cfg["out_dir"]) if f.startswith("slopes_")]
    if sl:
        pd.concat(sl).to_csv(os.path.join(cfg["out_dir"], "slope_envelope_ALL.csv"),
                             index=False)
    print("\nDONE ->", cfg["out_dir"])


if __name__ == "__main__":
    main()
