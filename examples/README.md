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
