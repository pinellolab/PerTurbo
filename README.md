<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/perturbo-dark.svg">
    <img src="docs/_static/perturbo.svg" alt="PerTurbo" width="360">
  </picture>
</h1>

**Robust, GPU-accelerated differential expression analysis for Perturb-seq.**

Did the knockdown work? Which other genes responded? PerTurbo estimates the effects of all your perturbations in one run, even when individual cells carry several guides.

[Quick start](#quick-start) · [Use your own data](#use-your-own-data) · [How it works](#how-it-works) · [Python API](docs/api.md) · [Tutorials](docs/tutorials/index.md)

In the [Replogle K562 tutorial](docs/tutorials/replogle.ipynb), knocking down **HSPA5** reduced its expression by **52%** while **CALR** expression rose **2.6-fold** relative to non-targeting controls. Both changes passed a 10% false discovery rate threshold across the tutorial's 25,600 tests.

![Five responses to HSPA5 knockdown. HSPA5 and YBX1 decrease, while SEC63, CALR and HSP90B1 increase.](docs/_static/hspa5-response.png)

*Five smallest screen-wide q-values for HSPA5 knockdown. Points show estimated log fold changes and bars show ±1 posterior standard deviation. [Plot code](examples/plot_response.py)*

## Where does PerTurbo fit in my workflow?

If you use Seurat or Scanpy, keep your usual QC, annotation and visualization workflow. PerTurbo takes over at the differential expression step, using **raw RNA counts and guide assignments**.

- **One construct per cell?** Compare every perturbation with non-targeting controls, adjusting for library size, batch and other covariates.
- **Several guides per cell?** A cell can belong to multiple perturbation groups. PerTurbo fits their effects jointly and can estimate how much individual guides contribute to a shared effect.
- **Scaling up?** PerTurbo uses JAX to accelerate fitting and testing on NVIDIA GPUs. Fit genes in batches to limit memory use. Both analysis tutorials also run on CPU.

## Quick start

Start in a fresh Python 3.11–3.14 environment. The repository includes two small datasets ready to analyze.

```bash
git clone https://github.com/pinellolab/PerTurbo.git
cd PerTurbo
python -m pip install .
```

For NVIDIA CUDA 12, use `python -m pip install ".[cuda]"` instead. [Container setup](docs/contributing.md#containers-and-gpu-installations)

### Run the K562 example

This subset has 100 targeting constructs with 64 cells each, 1,024 non-targeting cells and 256 measured genes.

```bash
perturbo --input docs/tutorials/inputs/replogle.h5ad --out-dir runs/replogle \
  --perturbation-key gene_transcript --control-substring non-targeting \
  --gene-name-key gene_name --library-size-key UMI_count \
  --batch-covariate gem_group --crt-pool control-anchored --minibatch-size 512
```

Here `gene_transcript` identifies the construct in each cell. Labels containing `non-targeting` define the controls. The model uses the original library size (`UMI_count`) and batch (`gem_group`) for each cell.

### Find the genes that respond to HSPA5 knockdown

The command writes `runs/replogle/fitted.h5mu`. This is a **MuData** file, a container for AnnData objects and shared annotations. You can open it in Python and work directly with the `effects` DataFrame. Each row pairs a perturbation (`element`) with a measured gene (`gene`).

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

`posterior_mean` is the estimated **natural-log fold change** (lnFC). For HSPA5, an lnFC of −0.724 gives a fold change of 0.48, or about 52% lower expression. The CALR response could be direct or indirect.

To use the screen-wide results in R, export them with `hits.to_csv("hits.csv", index=False)`.

## Use your own data

Put raw counts in the RNA matrix (`.X`). If you subset genes, keep each cell's original library size in `.obs`. Choose a tutorial by how guides are assigned.

| Screen design | Input | Worked example |
| --- | --- | --- |
| One assigned construct per cell (low MOI) | AnnData (`.h5ad`) with a construct label in `.obs` and identifiable non-targeting controls | [Replogle gene knockdowns](docs/tutorials/replogle.ipynb) |
| Several guides per cell (high MOI) | MuData (`.h5mu`) with RNA counts, a binary cell-by-guide matrix and a map from guides to targeted elements | [Gasperini enhancer screen](docs/tutorials/gasperini.ipynb) |

The guide map groups guides by the **element** they target, such as a gene or enhancer.

**From Seurat**, export counts and cell metadata to AnnData, keeping construct labels aligned with cell barcodes. **From sequencing reads**, start with [CRISPR_Pipeline](https://github.com/pinellolab/CRISPR_Pipeline/blob/8061b88d871b8fa2720c8484906de9b6d9cd7330/README.md) for preprocessing and guide assignment.

[Full-screen commands](examples/README.md) · [High-MOI example command](examples/README.md#try-the-small-enhancer-screen) · [Run from Python](docs/api.md)

## How it works

**What expression do we expect at baseline?** A negative binomial model learns each gene's typical count and variability given library size and the covariates you supply. The Replogle tutorial fits this baseline on non-targeting controls. The Gasperini tutorial uses all cells because the screen lacks a guide-free control group.

**How large is the effect?** Bayesian regression estimates each perturbation’s shift from baseline and its uncertainty. By default, guides targeting one element share an effect. With `--guide-effect-strategy relative`, each guide gets a multiplier for each response gene. A multiplier of 0.8 means 80% of the element's estimated **log** fold change.

**How strong is the evidence?** A separate conditional randomization test asks how often an association this strong would arise by chance, accounting for how guide assignment varies across cells. PerTurbo applies Benjamini–Hochberg correction to the resulting p-values.

| Question | Adjusted p-value | Tests corrected together |
| --- | --- | --- |
| Which associations did I find across the screen? | `q_global` | All tested element–gene pairs |
| Which genes respond to one prespecified perturbation? | `q_element` | All tested genes for that element |
| Which nearby genes respond to enhancer perturbation? | `q_cis` | All tested pairs in a predefined candidate list, pooled across elements |

Supply `--cis-pairs` with a table containing `element` and `gene` columns to request `q_cis`. Filtering by distance after a run leaves the original q-values unchanged.

## What's in the saved fit?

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

## Would I have detected a smaller effect?

A missing hit can reflect limited power. Add `--report-low-information` to flag pairs with few cells expressing the response gene in the perturbation group.

Reuse the fitted baseline to simulate different effect sizes and numbers of cells per perturbation. Try it for [enhancers at one locus](docs/tutorials/gasperini_power.ipynb) or [GATA1 target genes](docs/tutorials/replogle_power.ipynb).

## License

PerTurbo is licensed under [GPL-3.0-or-later](LICENSE). [NOTICE](NOTICE) records the retained MIT and NumPyro attributions. The [tutorial guide](docs/tutorials/index.md) credits the original datasets.
