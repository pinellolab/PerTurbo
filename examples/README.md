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
