<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/perturbo-dark.svg">
    <img src="docs/_static/perturbo.svg" alt="PerTurbo" width="360">
  </picture>
</h1>

**Robust, GPU-accelerated differential expression analysis for Perturb-seq.**

PerTurbo estimates how perturbing a gene or regulatory element changes expression across the transcriptome. It combines **Bayesian effect size estimation** with **robust differential expression testing** to report a log fold change, its uncertainty and a p-value for each perturbation–gene pair.

PerTurbo fits a negative binomial model to raw RNA counts, accounting for sequencing depth, batch and other cell-level covariates. It supports **low-MOI screens** with one construct per cell and **high-MOI screens** with multiple guides per cell. In high-MOI screens, the model jointly estimates the effects of co-occurring perturbations and can account for differences in guide efficiency.

JAX accelerates both model fitting and statistical testing on NVIDIA GPUs. The same workflow runs on CPU, although GPU is recommended for most workflows.

[Installation](#installation) · [Notebook vignettes](#notebook-vignettes) · [Power calculator](https://github.com/Quan30/perturbo-power-calculator) · [Python API](docs/api.md) · [CLI examples](examples/README.md)

## Notebook vignettes

| K562 screen | Differential expression | Power analysis |
| --- | --- | --- |
| Replogle et al. · Low MOI | [On-target knockdown and trans responses](docs/tutorials/replogle.ipynb) | [GATA1 regulon recovery](docs/tutorials/replogle_power.ipynb) |
| Gasperini et al. · High MOI | [Enhancer effects and guide efficiency](docs/tutorials/gasperini.ipynb) | [Cis-regulatory power at a locus](docs/tutorials/gasperini_power.ipynb) |

Each pair of notebooks uses a small dataset included in the repository. Run the differential expression notebook first to generate the fit for the power analysis. [Notebook setup and data sources](docs/tutorials/index.md)

For interactive study design, the [PerTurbo Power Calculator](https://github.com/Quan30/perturbo-power-calculator) lets you explore how coverage, sequencing depth and effect size influence detection power across a screen, at a locus or within a regulon.

## Installation

Use a fresh Python 3.11–3.14 environment.

```bash
git clone https://github.com/pinellolab/PerTurbo.git
cd PerTurbo
python -m pip install .
```

For NVIDIA CUDA 12, use `python -m pip install ".[cuda]"` instead. [Container setup](docs/contributing.md#containers-and-gpu-installations)

## Analyzing your own screen

After QC and guide assignment in Scanpy or Seurat, supply raw RNA counts and cell-level covariates. The [example scripts](examples/README.md) illustrate both input formats.

- **Low MOI** — AnnData (`.h5ad`) with a construct label per cell and identifiable non-targeting controls.
- **High MOI** — MuData (`.h5mu`) with RNA counts, a binary cell-by-guide matrix and a guide-to-element map.

Starting from sequencing reads? Use [CRISPR_Pipeline](https://github.com/pinellolab/CRISPR_Pipeline/blob/8061b88d871b8fa2720c8484906de9b6d9cd7330/README.md) for preprocessing and guide assignment.

By default, PerTurbo writes `fitted.h5mu`. The input assays remain in `.mod`, and `.uns["_perturbo"]` stores the fitted baseline parameters, effect estimates, test results and run settings. [Output field reference](docs/output_reference.md) · [Reload a fit](docs/api.md#work-with-an-existing-fit)

## Statistical methods

PerTurbo uses variational inference to estimate perturbation effects and their uncertainty. A separate conditional randomization test evaluates perturbation–gene associations, building on [SCEPTRE](https://doi.org/10.1186/s13059-024-03254-2), [score resampling](https://arxiv.org/abs/2501.03530) and [spaCRT](https://arxiv.org/abs/2407.08911). Benjamini–Hochberg correction is available screen-wide, per perturbation and over a prespecified set of cis pairs.

## License

PerTurbo is licensed under [GPL-3.0-or-later](LICENSE). [NOTICE](NOTICE) records the retained MIT and NumPyro attributions. The [tutorial guide](docs/tutorials/index.md) credits the original datasets.
