# Scale and representativeness when comparing CDR points with model cells

Written 2026-12-02 (PIOMAS-NG validation). Applies to any comparison of thickness CDR
records with gridded model output made with `match_thickCDR_model.py`.

## The problem

A CDR record is a track or point average: AIR-EM track clusters are 17-64 km long (median 35 km),
submarine and IceBridge records are segments along a line, and moorings are a single point
averaged in time. A 360X120 model cell is ~30 km on a side and represents the cell mean.
The difference between the two (the representativeness error) is real thickness variability
that no model at this resolution can reproduce. It adds variance to the observations that the
model cannot follow, so it affects the statistics differently:

| statistic | effect of representativeness error | use it? |
|---|---|---|
| mean bias | none on average (zero-mean scatter) | yes |
| RMSE | inflated by about sigma_r in quadrature | yes for ranking runs (same floor for every run); the value exaggerates the model error |
| correlation r | lowered; even a perfect model has r < 1 | for ranking only |
| OLS slope of model on obs | pushed down by noise in x (regression dilution) | **no**: it looked like a "compressed thickness range" and was wrong |
| sd ratio sd(model)/sd(obs) (RMA slope) | slightly low at cell scale, unbiased once blocks are averaged | yes, preferably on block averages |
| binned bias by observed thickness | scale alone gives thin bins positive and thick bins negative bias | correct for it or bin by model thickness |

## Measured size (AIR-EM, 2026-11)

PIOMAS-NG `checks/thickness_representativeness.py`, outputs in
`PIOMAS-NG/validation/2lwd/thickness_cdr/representativeness/`. Original AIR-EM point data
(`~/projects/sea_ice_cdr/sources/air-em/point_data`, 21 campaigns 2007-2015, ~22,000 km).
- Along-track semivariogram of 200 m means: 0.67 m2 at 0.2 km, sill ~1.45 m2 by 3 km, flat to 20 km.
- Representativeness std, track mean minus 30 km cell mean: **0.30-0.39 m** (isotropy assumed).
- 2lwd vs AIR-EM (n 1395): RMSE 0.82 -> 0.73-0.77 with it removed; OLS slope 0.67 -> 0.72-0.75;
  the highest r a perfect model could reach is 0.93-0.95.
- Binned by observed thickness, scale alone gives +0.12 to +0.19 m at 0.7 m and -0.17 to -0.27 m
  at 4.9 m. 2lwd shows +0.65 / -0.72, so about a third of that pattern is scale.
- Not included: time mismatch (daily model vs flight), EM footprint smoothing of ridges, other
  sources. Submarine, IceBridge and mooring point data are in `~/projects/sea_ice_cdr/sources`
  if the same analysis is wanted for them.

## Block averaging (2026-12-02)

`PIOMAS-NG/validation/tuning/2026-12-02_rheology/slope_scale.py` averages model and obs over
k x k cell blocks (k = 1, 3, 6, 12) before computing the sd ratio. Run 2lwd3, sd ratio by block size:

| source | k=1 | 3 | 6 | 12 |
|---|---|---|---|---|
| SUB | 0.64 | 0.61 | 0.61 | 0.60 |
| MOOR | 0.79 | 0.93 | 1.04 | 0.94 |
| AEM | 0.93 | 0.90 | 0.85 | 0.81 |
| OIB | 0.80 | 0.88 | 0.96 | 1.12 |
| CS2 (monthly gridded) | 0.98 | 0.99 | 1.00 | 1.06 |

The submarine ratio of ~0.6 does not change with block size, so the model's thickness spread really
is too small against the submarines. It holds within each era too (6x6 blocks: 0.54-0.84). The MOOR
and OIB ratios rise towards 1 when the blocks are averaged, so their cell-scale shortfall is mostly
scale. Table: `slope_scale_a65d27.txt`, by era: `slope_sub_era.txt` in the same directory.

## What the validation statistics do now

- `score_runs.py` (PIOMAS-NG): matches the nearest ocean cell within 60 km on the obs day; CS2 is
  averaged monthly per cell. Bias, RMSE and r are point-to-cell and **not** corrected for
  representativeness.
- The tuning objective (`PIOMAS-NG/validation/tuning/2026-11-19_two_period/weighted_score.py`)
  divides each group's mean bias by sigma_g = instrument/processing bias + representativeness of a
  25-40 km cell: SUB 0.35, MOOR 0.3, AEM 0.3, OIB 0.4, IS1 0.5, CS2 0.5 m.
- The validation suite's `cs2_scale` gives CS2 pattern r after smoothing at 100-400 km and a
  fractions skill score.
- Contrast is reported as the sd ratio, not the OLS slope (since 2026-12-02).

## Open

- Figures and worked example of the adjustment: `PIOMAS-NG/validation/2026-12-02_obs_scale/` (fig1-4). The
  tuning sigma_g 0.5 is far too big as CS2/IS1 scatter; those need the product uncertainty.
- Add an RMSE with the noise floor removed, sqrt(RMSE^2 - sigma_g^2), and the block sd ratio as
  standard columns of the score tables.
- Measure sigma_r for submarines, IceBridge and moorings (time averaging) instead of carrying the
  AIR-EM value over.
- The tuning sigma_g values are judgement and not fitted; revisit them once the item above is done.
