<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/perturbo-dark.svg">
    <img src="docs/_static/perturbo.svg" alt="PerTurbo" width="360">
  </picture>
</h1>

**Robust, GPU-accelerated differential expression analysis for Perturb-seq.**

PerTurbo estimates how perturbing a gene or regulatory element changes expression across the transcriptome. It combines **Bayesian effect size estimation** with **conditional randomization testing** to report a log fold change, its uncertainty and a p-value for each perturbation–gene pair.

PerTurbo fits a negative binomial model to raw RNA counts, accounting for sequencing depth, batch and other cell-level covariates. It supports **low-MOI screens** with one construct per cell and **high-MOI screens** with multiple guides per cell. In high-MOI screens, the model jointly estimates the effects of co-occurring perturbations and can account for differences in guide efficiency.

JAX accelerates both model fitting and statistical testing on NVIDIA GPUs. The same workflow runs on CPU.

[Quick start](#quick-start) · [Use your own data](#use-your-own-data) · [Statistical model](#statistical-model) · [Python API](docs/api.md) · [Tutorials](docs/tutorials/index.md)

## Example: transcriptional response to HSPA5 knockdown

In a [subset of the Replogle K562 CRISPRi screen](docs/tutorials/replogle.ipynb), PerTurbo identified **34 of 256 measured genes** as differentially expressed following HSPA5 knockdown. We applied a 10% false discovery rate threshold across all 25,600 construct–gene tests before selecting the HSPA5 results.

![Five responses to HSPA5 knockdown. HSPA5 and YBX1 decrease, while SEC63, CALR and HSP90B1 increase.](docs/_static/hspa5-response.png)

*The five genes with the smallest screen-wide q-values for this construct, ordered by estimated natural-log fold change (lnFC). Bars show ±1 posterior standard deviation. [Plot code](examples/plot_response.py)*

Relative to non-targeting controls, **HSPA5** expression decreased by 52% and **YBX1** by 21%. The smaller YBX1 effect was more precisely estimated and had a lower q-value than the on-target knockdown.

## Quick start

Install in a fresh Python 3.11–3.14 environment. Both tutorial datasets are included and run on a laptop CPU.

```bash
git clone https://github.com/pinellolab/PerTurbo.git
cd PerTurbo
python -m pip install .
```

For NVIDIA CUDA 12, use `python -m pip install ".[cuda]"` instead. [Container setup](docs/contributing.md#containers-and-gpu-installations)

### Reproduce the K562 analysis

This subset has 100 targeting constructs with 64 cells each, 1,024 non-targeting cells and 256 measured genes.

```bash
perturbo --input docs/tutorials/inputs/replogle.h5ad --out-dir runs/replogle \
  --perturbation-key gene_transcript --control-substring non-targeting \
  --gene-name-key gene_name --library-size-key UMI_count \
  --batch-covariate gem_group --crt-pool control-anchored --minibatch-size 512
```

Here `gene_transcript` identifies the construct in each cell. Labels containing `non-targeting` define the controls. The model uses the original library size (`UMI_count`) and batch (`gem_group`) for each cell.

### Extract the HSPA5 response profile

The output is a **MuData** file that keeps the RNA AnnData object alongside the fitted parameters and results. The `effects` DataFrame contains one row per perturbation (`element`) and response gene (`gene`).

```python
import mudata
import numpy as np

screen = mudata.read_h5mu("runs/replogle/fitted.h5mu")
pt = screen.uns["_perturbo"]
effects = pt["effects"]

# Use one screen-wide cutoff, then inspect a single construct.
hits = effects.loc[effects["q_global"] < 0.1]
hspa5 = hits.loc[hits["element"] == "3978_HSPA5_P1P2_ENSG00000044574"].copy()
hspa5["fold_change"] = np.exp(hspa5["posterior_mean"])
print(hspa5.nsmallest(5, "q_global")[["gene", "fold_change", "q_global"]])
```

Exponentiating `posterior_mean` converts lnFC to an expression ratio. For example, the estimated CALR response of +0.96 lnFC corresponds to a 2.6-fold increase. The association alone cannot distinguish a direct regulatory effect from an indirect response.

To use the screen-wide results in R, export them with `hits.to_csv("hits.csv", index=False)`.

## Use your own data

PerTurbo fits into a Scanpy or Seurat workflow after cell QC and guide assignment. Supply **raw UMI counts** in the RNA matrix (`.X`) and cell-level covariates in `.obs`. If you restrict the analysis to a gene panel, retain the full-library UMI totals for normalization.

| Screen design | Input | Worked example |
| --- | --- | --- |
| One assigned construct per cell (low MOI) | AnnData (`.h5ad`) with a construct label in `.obs` and identifiable non-targeting controls | [Replogle gene knockdowns](docs/tutorials/replogle.ipynb) |
| Several guides per cell (high MOI) | MuData (`.h5mu`) with RNA counts, a binary cell-by-guide matrix and a map from guides to targeted elements | [Gasperini enhancer screen](docs/tutorials/gasperini.ipynb) |

For large screens, `--gene-chunk-size` limits the number of response genes fitted together during effect estimation. The [full-screen scripts](examples/README.md) specify the covariates, control selection and fitting schedules for each dataset.

**From Seurat**, export counts and cell metadata to AnnData, keeping construct labels aligned with cell barcodes. **From sequencing reads**, start with [CRISPR_Pipeline](https://github.com/pinellolab/CRISPR_Pipeline/blob/8061b88d871b8fa2720c8484906de9b6d9cd7330/README.md) for preprocessing and guide assignment.

[High-MOI example command](examples/README.md#try-the-small-enhancer-screen) · [Run from Python](docs/api.md)

## Statistical model

**Baseline expression.** PerTurbo estimates baseline expression and dispersion for each gene using a negative binomial model with a library-size offset and covariate effects. The low-MOI Replogle example fits the baseline on non-targeting controls. The high-MOI Gasperini example uses the full cell population, where cells typically carry many guides.

**Perturbation effects.** PerTurbo uses variational inference to estimate posterior means and standard deviations for perturbation effects on the log scale. By default, guides targeting the same element share an effect. With `--guide-effect-strategy relative`, the model also estimates a guide-specific multiplier for each response gene. A multiplier of 0.8 scales an element effect of −1.0 lnFC to −0.8 lnFC for that guide.

**Association testing.** PerTurbo derives p-values from a separate conditional randomization test of the association between perturbation assignment and gene expression given the measured covariates. The implementation builds on [SCEPTRE](https://doi.org/10.1186/s13059-024-03254-2), [score resampling](https://arxiv.org/abs/2501.03530) and [spaCRT](https://arxiv.org/abs/2407.08911).

### Multiple testing

PerTurbo applies Benjamini–Hochberg correction to the same raw p-values over different sets of hypotheses. Choose the column that corresponds to the scope of your analysis.

| Question | Adjusted p-value | Tests corrected together |
| --- | --- | --- |
| Which associations did I find across the screen? | `q_global` | All tested element–gene pairs |
| Which genes respond to one prespecified perturbation? | `q_element` | All tested genes for that element |
| Which nearby genes respond to enhancer perturbation? | `q_cis` | All tested pairs in a predefined candidate list, pooled across elements |

Supply `--cis-pairs` with a table containing `element` and `gene` columns to request `q_cis`. Filtering by distance after a run leaves the original q-values unchanged.

## Working with a saved fit

Each assay has its own AnnData object in `screen.mod`. PerTurbo stores the fitted model as arrays of learned parameters and tables of estimates in `screen.uns["_perturbo"]` (called `pt` above).

| In the example above | What you'll find |
| --- | --- |
| `screen.mod["rna"]` | RNA counts and cell annotations |
| `pt["effects"]` | Effect estimates, uncertainty, p-values and adjusted p-values |
| `pt["efficiency"]` | Guide-specific effects and multipliers, only for relative fits |
| `pt["control_fit"]` | Fitted baseline parameters, including the expression and dispersion of each gene |
| `pt["metadata"]` | Run settings and identifiers |

The Gasperini file has two assays, `screen.mod["gene"]` and `screen.mod["guide"]`. Either file can move independently of the original input. Reload the fit without repeating the analysis.

```python
from perturbo import PerTurboModel

model = PerTurboModel.load("runs/replogle/fitted.h5mu")
```

[All output fields](docs/output_reference.md) · [Compact bundle and loading options](docs/fitted_export_pilot.md)

## Power analysis

A missing hit can reflect limited power. Add `--report-low-information` to flag pairs with few cells expressing the response gene in the perturbation group.

Reuse the fitted baseline to simulate different effect sizes and numbers of cells per perturbation. Try it for [enhancers at one locus](docs/tutorials/gasperini_power.ipynb) or [GATA1 target genes](docs/tutorials/replogle_power.ipynb).

## License

PerTurbo is licensed under [GPL-3.0-or-later](LICENSE). [NOTICE](NOTICE) records the retained MIT and NumPyro attributions. The [tutorial guide](docs/tutorials/index.md) credits the original datasets.
