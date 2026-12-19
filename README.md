# Geographic range size does not predict climatic niche breadth beyond spatial chance

Analysis code and derived data for a global test of the climatic niche-breadth /
range-size relationship across 29,098 terrestrial species.

Climatic niche breadth and geographic range size are not statistically
independent: because climate is spatially autocorrelated, a larger range samples
a wider set of climates by geometry alone. This analysis quantifies that
expectation with four spatial null models and asks whether the observed
relationship exceeds it.

## Repository layout

```
code/
  bcth_null_v2.py   equal-area climatic space, five niche-breadth metrics,
                    four null models, slope-envelope test, effect sizes
  bcth_pgls.py      phylogenetic generalized least squares within each taxon
  verify.py         self-test; runs without the restricted source data
data/
  per_species_*.csv derived results for all 29,098 analyzed species
results/
  Table_S1..S8.csv  summary tables reported in the paper
  pca_loadings.csv, heterogeneity_by_latitude.csv, variogram_validation.csv
```

## Requirements

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

`numpy`, `scipy` and `pandas` are enough to run `verify.py` and `bcth_pgls.py`.
`rasterio`, `geopandas` (with `pyogrio`), `scikit-learn` and `pyproj` are needed
only to build the climatic grid from the source rasters and range polygons;
those imports are deliberately deferred so the rest of the code runs without a
geospatial stack.

## Verifying the code

```bash
python code/verify.py
```

This runs the complete null-model pipeline on a synthetic world and the
phylogenetic routines on simulated trees, then checks the published per-species
results. It needs no restricted data and takes under a minute. It confirms,
among other things, that the spectral null reproduces the variogram and the
PC1–PC2 cross-covariance of the climate surface, that all four null models
return a slope envelope, and that the phylogenetic model recovers a known slope
while controlling the false-positive rate under phylogenetic structure.

## Source data

Two inputs are required and are **not** redistributed here, because their
licences do not permit it.

| Input | Source | Note |
|---|---|---|
| Expert range polygons | [IUCN Red List](https://www.iucnredlist.org/resources/spatial-data-download) (v2025-2); birds from [BirdLife](http://datazone.birdlife.org/species/requestdis) | Requires registration. Dissolve to one feature per species; the species name field is `sci_name`. |
| Bioclimatic layers | [WorldClim v2.1](https://worldclim.org/data/worldclim21.html), 10 arc-minute | Variables BIO3, BIO4, BIO14 and BIO15 are used. |

Set the input locations before running:

```bash
export BCTH_BIO_DIR=/path/to/worldclim_10m     # wc2.1_10m_bio_*.tif
export BCTH_RANGE_DIR=/path/to/ranges          # dissolved range shapefiles
export BCTH_OUT_DIR=/path/to/output
```

The shapefile names expected for each taxon are listed in the `cfg` block at the
top of `code/bcth_null_v2.py`; edit them to match the local copies.

## Reproducing the analysis

```bash
# 1. climatic space, metrics, all four null models, slope-envelope test
python code/bcth_null_v2.py

# a single taxon or null, for a shorter run
python code/bcth_null_v2.py --taxa plants --nulls reloc_lat --B 199

# 2. phylogenetic regressions (topologies are fetched from the Open Tree of Life)
python code/bcth_pgls.py --dir "$BCTH_OUT_DIR" --null reloc_lat
```

The first stage is the expensive one: 999 iterations of four null models over
29,098 species. It writes per-taxon observed metrics, per-species effect sizes,
the per-iteration slope distributions and the slope-envelope summary. Work is
cached per taxon and per null, so an interrupted run resumes where it stopped.
`--jobs` sets the number of worker processes; `--jobs 1` runs serially.

The second stage matches species to Open Tree of Life topologies, applies
Grafen branch lengths and estimates Pagel's lambda by maximum likelihood. A
dated tree can be supplied instead with `--trees plants=mytree.nwk`. Where no
tree is available it falls back to a genus-level model that requires none.

## Null models

| | Ranges | Climate | Addresses |
|---|---|---|---|
| **A** in-place spectral | fixed | randomized by multivariate Fourier phase randomization, preserving each layer's power spectrum and the PC1–PC2 cross-spectrum, then rank-matched to the observed marginal distribution | free of the mid-domain effect; no displacement |
| **B** non-spatial | fixed | permuted among land cells as PC1–PC2 pairs | isolates the contribution of spatial autocorrelation |
| **C** relocation | moved to a random terrestrial location, size and shape preserved | real | uses the observed climate surface |
| **D** relocation, banded | as C, restricted to ±10° of the range's own centroid latitude | real | holds climatic context approximately constant |

Inference uses the slope-envelope test: the regression of breadth on log<sub>10</sub>
range area is refitted at every iteration, and the observed coefficient is
compared with the resulting null distribution. Per-species standardized effect
sizes and denominator-free log-ratios are also reported.

## Derived data

`data/per_species_*.csv` holds one row per analyzed species, with the observed
value, null mean, null standard deviation, standardized effect size, log-ratio
and two-sided empirical p-value for each of the five metrics under the
latitude-constrained relocation null, together with range area, centroid
coordinates, the number of successful null iterations and the mean retained-cell
fraction. See [`data/README.md`](data/README.md) for the full column list.

Species whose range could not be relocated — chiefly near-global bird ranges —
have no null distribution, so their effect-size fields are not finite. They are
listed in `results/Table_S7_species_without_null.csv` and must be masked before
any re-analysis, as the code does.

## Citation

Rahimi, E. & Jung, C. Geographic range size does not predict climatic niche
breadth beyond spatial chance.

## License

Code is released under the MIT License (see `LICENSE`). The derived data in
`data/` and `results/` are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Neither covers the
IUCN, BirdLife or WorldClim source data, which remain under their own terms.
