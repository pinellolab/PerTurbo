# Example screen analyses

Run either script from a PerTurbo checkout with GPU support. Pass the prepared input file and a fresh output directory. Each script tests for differential expression, estimates shared element effects, and writes the counts, fit and results to `fitted.h5mu`.

| Screen | Input and analysis |
| --- | --- |
| [Gasperini K562 enhancer screen](gasperini-k562.sh) | Cells can carry multiple guides. The script reads the guide-to-element map from MuData, uses all cells for the baseline, and adjusts for total UMIs, mitochondrial fraction and preparation batch. The supplied [cis candidates](data/gasperini-cis-candidates.parquet) define the element–gene pairs for `q_cis`. |
| [Replogle K562 essential-wide screen](replogle-k562-essential.sh) | Each cell has a construct label in `gene_transcript`. Labels containing `non-targeting` identify baseline controls. The script uses `UMI_count` for library size and `gem_group` for batch. |

From the repository root, run the command for your dataset.

```bash
examples/gasperini-k562.sh GSE120861_at_scale_screen.h5mu results/gasperini
examples/replogle-k562-essential.sh K562_essential_raw_singlecell_01.h5ad results/replogle
```

To estimate guide efficiencies in Gasperini, append `--guide-effect-strategy relative` and choose a new output directory. For input preparation and worked examples on smaller datasets, see the [analysis tutorials](../docs/tutorials/index.md).

## Try the small enhancer screen

This version runs on the bundled 8,000-cell Gasperini subset using a CPU or GPU. From the repository root, run

```bash
perturbo --input docs/tutorials/inputs/gasperini.h5mu --out-dir runs/gasperini \
  --modality-key gene --perturbation-modality-key guide \
  --perturbation-element-varm-key guide_intended_target_pairs \
  --perturbation-element-names-uns-key intended_targets \
  --library-size-key total_umis --continuous-covariates total_umis percent_mito \
  --batch-covariate prep_batch --crt-pool all-cells \
  --guide-effect-strategy relative --minibatch-size 512 \
  --cis-pairs examples/data/gasperini-cis-candidates.parquet
```

The RNA counts are in the `gene` modality. In the `guide` modality, `.X` records which guides each cell carries, `.varm["guide_intended_target_pairs"]` maps guides to elements and `.uns["intended_targets"]` labels the columns of that map. The fit uses all cells for testing. The supplied candidate list adds a separate multiple-testing correction for the 387 cis pairs measured in this subset.

In `runs/gasperini/fitted.h5mu`, look up the association between `chr11.1735_top_two` and LMO2 (`ENSG00000135363`) in the [effects table](../docs/output_reference.md#effects-table). Use both identifiers to find the two guides in the [efficiency table](../docs/output_reference.md#guide-efficiency-table). The [Gasperini notebook](../docs/tutorials/gasperini.ipynb) walks through the input and results.

## Try the small Replogle screen

The [Replogle K562 tutorial](../docs/tutorials/replogle.ipynb) subset has 100 targeting constructs with 64 cells each, 1,024 non-targeting cells and 256 measured genes.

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

Run `python examples/plot_response.py` to regenerate the [HSPA5 response plot](../docs/_static/hspa5-response.png) from this fit.
