# Fitted MuData field reference

PerTurbo writes one self-contained `fitted.h5mu` by default. The input assays and their annotations stay in the MuData object. The fitted results live in `mdata.uns["_perturbo"]`, abbreviated as `pt` below. In the optional compact directory bundle, the same results are stored in Parquet, JSON and NumPy files.

## Effects table

`pt["effects"]` (bundle: `element_effects.parquet`) has one row per element–response gene pair. To find genes that respond to a perturbation, use the signed effect to interpret the direction and a q-value to select discoveries.

| Column | Meaning |
| --- | --- |
| `element` | ID of the perturbed element or control construct. |
| `gene` | ID of the measured response gene. Together with `element`, this identifies the pair. |
| `posterior_mean` | Estimated effect in natural-log fold-change units. A value of −0.69 corresponds to roughly half the baseline expression. In relative mode this is the element effect before guide-specific scaling. |
| `posterior_scale` | Posterior standard deviation of the effect, in the same units. |
| `p_value` | Raw p-value from the primary association test. |
| `q_global` | Benjamini–Hochberg adjusted p-value across the screen-wide test family. |
| `q_element` | Adjusted p-value across response genes for this element. |
| `q_cis` | Adjusted p-value across the supplied cis pairs when a cis family was defined. Pairs outside that family have a missing value. |
| `observed_nonzero` | With `--report-low-information`, the number of cells assigned to the element with a nonzero count for this gene. |
| `expected_nonzero` | With the same flag, the expected number of those cells with a nonzero count under the fitted null model, when available. |
| `low_information` | With the same flag, marks tested pairs for which both counts fall below the configured threshold. This annotation leaves the p-value unchanged. |

The available columns depend on the fit and tests requested. A missing estimate or q-value should be treated as unavailable. Filtering the table keeps the original multiple-testing correction. An explicit list supplied with `--pairs-to-test` also has its own table, `pt["requested_pairs"]` (bundle: `element_effects_requested_pairs.parquet`).

For a tutorial-sized file, this selects discoveries from a shared-effect run with screen-wide testing:

```python
import mudata

mdata = mudata.read_h5mu("fitted.h5mu")
pt = mdata.uns["_perturbo"]
effects = pt["effects"]
hits = effects.loc[
    effects["q_global"] < 0.1,
    ["element", "gene", "posterior_mean", "posterior_scale", "q_global"],
]
```

On large screens the full effects DataFrame can be much larger in memory than on disk. Its HDF5 path is `/uns/_perturbo/effects`.

## Guide efficiency table

Relative-effect fits provide `pt["efficiency"]` (bundle: `guide_efficiency.parquet`). Each row describes one guide and one response gene. Join to `effects` on **both** `element` and `gene`. Shared-effect fits use a fixed efficiency of one and omit this table.

| Column | Meaning |
| --- | --- |
| `guide` | Guide ID. |
| `element` | Parent element targeted by the guide. |
| `gene` | Response gene for this estimate. |
| `guide_relative_efficiency_mean` | Posterior mean of the guide’s multiplier on the parent element effect. |
| `guide_relative_efficiency_scale` | Posterior standard deviation of that multiplier. |
| `guide_effect_mean` | Estimated guide-specific lnFC, already scaled by efficiency. |
| `guide_effect_scale` | Posterior standard deviation of the guide-specific lnFC. |

## Baseline, cell axes and run settings

| Field under `pt` | What it records | Compact bundle location |
| --- | --- | --- |
| `control_fit` | Baseline gene parameters, including the log-expression intercept `beta_0`, negative-binomial dispersion parameter `theta`, and, when fitted, `covariate_coef` (covariates × genes). Posterior summaries include `baseline_beta_0_loc`, `baseline_beta_0_scale`, `baseline_theta_log_loc` and `baseline_theta_log_scale` when available. | `fit_arrays.npz`, keys such as `control_fit/beta_0` |
| `control_fit["size_factors"]` | Log offsets for **baseline-fit cells**, in baseline-fit order. | `fit_arrays.npz` → `control_fit/size_factors` |
| `baseline_cell_indices` | Original RNA row positions of baseline-fit cells when their membership or ordering differs from the full input. Check `metadata["baseline_cell_mapping"]` when reading a converted fit with unknown baseline cell identities. | `fit_arrays.npz` → `baseline_cell_indices` |
| `size_factors` | Log offsets for **retained screen cells**, in screen order. | `fit_arrays.npz` → `size_factors` |
| `cell_keep_indices` | Original RNA row positions after cell filtering. When all cells are retained in input order, screen rows follow the RNA modality’s `.obs_names` and this field is omitted. | `fit_arrays.npz` → `cell_keep_indices` |
| `cell_covariates` | Transformed cell covariates, indexed by cell ID, when present. | `cell_covariates.parquet` |
| `metadata` | Run and software settings, assay registration, and ordered gene, element and guide IDs. | `metadata.json` |
| `covariate_metadata`, `crt_metadata` | Covariate processing and association-test settings, respectively, when recorded. | Corresponding keys in `metadata.json` |
| `control_fit["losses"]`, `beta_fit["losses"]` | Optimization histories for the baseline and effects, when recorded. | `fit_arrays.npz` → `control_fit/losses`, `beta_fit/losses` |

For loading instructions, source-assay requirements for directory bundles, and conversion of older fits, see [Fitted outputs](fitted_export_pilot.md).
