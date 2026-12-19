# Derived per-species data

One file per taxon, covering all 29,098 analyzed species.

| File | Species |
|---|---|
| `per_species_amphibians.csv` | 3,929 |
| `per_species_birds.csv` | 9,172 |
| `per_species_mammals.csv` | 4,688 |
| `per_species_plants.csv` | 5,057 |
| `per_species_reptiles.csv` | 6,252 |

Null-model fields are from the latitude-constrained relocation null (null D),
the primary analysis. Values for the other three nulls are summarized in
`../results/Table_S1_slope_envelope_all_nulls.csv` and
`../results/Table_S4_effect_sizes.csv`.

## Columns

| Column | Description |
|---|---|
| `species` | Binomial as given in the source range data |
| `taxon` | amphibians, birds, mammals, plants or reptiles |
| `k` | Number of occupied 20-km grid cells with valid climate |
| `range_area_km2` | Range area, `k` × 400 km² |
| `cent_lat`, `cent_lon` | Range centroid, decimal degrees |
| `obs_<M>` | Observed value of metric `<M>` |
| `<M>_null_mean` | Mean of the 999 null values |
| `<M>_null_sd` | Standard deviation of the 999 null values |
| `<M>_SES` | Standardized effect size, (observed − null mean) / null SD |
| `<M>_logratio` | log(observed / null mean); free of the SES denominator |
| `<M>_p` | Two-sided empirical p-value from the rank of the observed value |
| `n_null` | Successful null iterations (999 where relocation succeeded) |
| `reloc_frac` | Mean fraction of the range template retained on land |

`<M>` is one of five metrics:

| Code | Metric | Type |
|---|---|---|
| `EV` | Euclidean variance | dispersion about the mean |
| `TD` | Total dispersion | dispersion about the mean |
| `MAD` | Median absolute deviation | dispersion about the median |
| `EA` | Dispersion-ellipse area, π√det Σ | extent |
| `CHA` | Convex-hull area | extent |

Metrics are computed in a two-dimensional climatic space defined by a principal
component analysis of BIO3, BIO4, BIO14 and BIO15 over all terrestrial cells
(PC1 51.7%, PC2 35.7%; loadings in `../results/pca_loadings.csv`).

## Non-finite values

Species whose range could not be relocated under the latitude-constrained null
have `n_null` = 0 and no finite effect size. These are chiefly near-global bird
ranges, together with a few at extreme latitudes where the ±10° band held too
few candidate cells: 301 species in total, listed in
`../results/Table_S7_species_without_null.csv`. They contribute observed values
but not null values, and must be masked before any re-analysis. A further small
number have a null standard deviation of zero, which also yields a non-finite
standardized effect size; the log-ratio remains usable for those.

Species excluded by the 5,000 km² coverage threshold are not present in these
files and are listed in `../results/Table_S6_excluded_species.csv`.
