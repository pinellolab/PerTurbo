"""Plot the five smallest screen-wide q-values for the tutorial HSPA5 construct.

From the repository root, run the Replogle example in examples/README.md, then
`python examples/plot_response.py`. This only reads the saved fit.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import mudata
import numpy as np


def main():
    screen = mudata.read_h5mu("runs/replogle/fitted.h5mu")
    effects = screen.uns["_perturbo"]["effects"]
    construct = "3978_HSPA5_P1P2_ENSG00000044574"
    tested = effects.loc[effects.element.eq(construct)].dropna(subset=["q_global"])
    top = tested.nsmallest(5, "q_global").sort_values("posterior_mean")

    ink, muted = "#16273b", "#475c70"
    fig, ax = plt.subplots(figsize=(8.6, 2.72))
    fig.subplots_adjust(left=0.15, right=0.71, top=0.80, bottom=0.22)
    ax.set(xlim=(-1.1, 2.1), ylim=(4.5, -0.5), xticks=np.arange(-1, 2.1, 0.5))
    ax.set_yticks(range(len(top)), top.gene, weight="bold")
    ax.set_xlabel("Estimated effect (lnFC)", color=muted)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=muted, length=0, labelsize=10, pad=6)
    ax.tick_params(axis="y", colors=ink)
    ax.axvline(0, color="#93a4b4", lw=1, ls="--", zorder=1)
    for i, row in enumerate(top.itertuples()):
        value = row.posterior_mean
        color = "#b33721" if value < 0 else "#007978"
        ax.axhline(i, color="#e4e9ee", lw=0.85, zorder=0)
        ax.errorbar(value, i, xerr=row.posterior_scale, fmt="o", ms=7, lw=2.4, color=color)
        ax.text(2.7, i, f"{np.exp(value):.2f}×", ha="right", va="center", color=color, weight="bold")
        ax.text(3.56, i, f"{row.q_global:.1e}", ha="right", va="center", color=ink)
    fig.text(0.022, 0.875, "HSPA5 knockdown", color=ink, weight="bold", size=13)
    fig.text(0.26, 0.875, "K562  /  Replogle et al.", color=muted, size=10)
    for x, label in [(2.7, "Fold change"), (3.56, "Global q")]:
        ax.text(x, -1.16, label, ha="right", color=muted, size=10)
    fig.savefig(Path("docs/_static/hspa5-response.png"), dpi=200, facecolor="white")


if __name__ == "__main__":
    if hasattr(mudata, "set_options"):  # MuData 0.3
        mudata.set_options(pull_on_update=False)
    main()
