"""Exploratory analysis of the GDSC drug-sensitivity dataset.

Writes six figures to figures/ and a text summary to outputs/eda_summary.txt.
Run:  python eda.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.transforms import blended_transform_factory

from config import FIG_DIR, OUT_DIR, TARGET
from data import load_raw
import viz_style as vs


# --------------------------------------------------------------------------
# Figure 1 - what does the target variable look like?
# --------------------------------------------------------------------------
def fig_target_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    vals = df[TARGET]

    counts, _, _ = ax.hist(vals, bins=90, color=vs.BLUE,
                           edgecolor=vs.SURFACE, linewidth=0.3)
    # Headroom above the tallest bar, so the mean label never sits on the data.
    ax.set_ylim(0, counts.max() * 1.15)

    mean = vals.mean()
    ax.axvline(mean, color=vs.INK, linewidth=1.6, linestyle="--")
    ax.annotate(f"mean {mean:.2f}", xy=(mean, counts.max() * 1.06),
                xytext=(8, 0), textcoords="offset points",
                color=vs.INK, fontsize=9, va="center")

    ax.set_xlabel("LN(IC50)   lower = cell line is more sensitive to the drug")
    ax.set_ylabel("number of experiments")
    ax.grid(axis="x", visible=False)
    vs.titled(ax, "Response spans a wide range, with a long tail of strong responses",
              f"n = {len(vals):,} cell line x drug experiments   |   "
              f"SD = {vals.std():.2f}  (the RMSE a mean-only baseline would score)")
    vs.save(fig, FIG_DIR / "01_target_distribution.png")


# --------------------------------------------------------------------------
# Figure 2 - how many experiments does each cancer type contribute?
# --------------------------------------------------------------------------
def fig_cancer_type_counts(df, top_n=20):
    counts = df["TCGA_DESC"].value_counts().head(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6.4))
    # Sequential blue: darker = larger, the same quantity the bar length shows.
    shades = vs.SEQ_BLUE(np.linspace(0.35, 0.95, len(counts)))
    ax.barh(counts.index, counts.values, color=shades, height=0.72)

    ax.set_xlabel("number of experiments")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    vs.titled(ax, f"Experiments per cancer type (top {top_n})",
              "UNCLASSIFIED is the largest group - a caveat for any per-cancer claim")
    vs.save(fig, FIG_DIR / "02_cancer_type_counts.png")


# --------------------------------------------------------------------------
# Figure 3 - which drug pathways produce the strongest response?
# --------------------------------------------------------------------------
def fig_pathway_response(df):
    grand_mean = df[TARGET].mean()
    g = (df.groupby("TARGET_PATHWAY")[TARGET]
           .agg(["mean", "size"])
           .sort_values("mean"))
    dev = g["mean"] - grand_mean
    limit = np.abs(dev).max()

    fig, ax = plt.subplots(figsize=(8.6, 7))
    # Diverging: polarity around the overall mean, neutral gray at zero.
    colors = vs.DIVERGING(0.5 + 0.5 * dev.values / limit)
    ax.barh(g.index, dev.values, color=colors, height=0.72)
    ax.axvline(0, color=vs.AXIS, linewidth=1.0)

    ax.set_xlabel(f"mean LN(IC50) relative to the overall mean ({grand_mean:.2f})")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # The sign is the whole point, so name both directions on the axis itself.
    ax.text(0.02, -0.085, "<- more sensitive", transform=ax.transAxes,
            color=vs.SEQ_BLUE(0.9), fontsize=9, fontweight="semibold")
    ax.text(0.98, -0.085, "more resistant ->", transform=ax.transAxes,
            color=vs.RED, fontsize=9, fontweight="semibold", ha="right")

    vs.titled(ax, "Mitosis and protein-degradation inhibitors are the most potent",
              "mean response by drug target pathway, all 24 pathways")
    vs.save(fig, FIG_DIR / "03_pathway_response.png")


# --------------------------------------------------------------------------
# Figure 4 - how complete is the cell line x drug matrix?
# --------------------------------------------------------------------------
def fig_matrix_coverage(df):
    mat = (df.pivot_table(index="COSMIC_ID", columns="DRUG_ID",
                          values=TARGET, aggfunc="size")
             .notna())
    # Sort both axes by how much was tested, so the gaps form a readable shape.
    mat = mat.loc[mat.sum(axis=1).sort_values(ascending=False).index,
                  mat.sum(axis=0).sort_values(ascending=False).index]

    n_cell, n_drug = mat.shape
    filled = int(mat.values.sum())

    fig, ax = plt.subplots(figsize=(7.4, 6))
    # Two states, so two colors: the surface itself for "never tested".
    ax.imshow(mat.values, aspect="auto", interpolation="nearest",
              cmap=ListedColormap([vs.SURFACE, vs.BLUE]), vmin=0, vmax=1)
    ax.set_xlabel(f"drugs ({n_drug}), sorted by number of cell lines tested")
    ax.set_ylabel(f"cell lines ({n_cell}), sorted by number of drugs tested")
    ax.grid(visible=False)
    vs.titled(ax, "The screening matrix is dense, not sparse",
              f"{filled:,} of {n_cell * n_drug:,} possible pairs were measured "
              f"({100 * filled / (n_cell * n_drug):.1f}%); white = never tested")
    vs.save(fig, FIG_DIR / "04_matrix_coverage.png")


# --------------------------------------------------------------------------
# Figure 5 - where are the missing values?
# --------------------------------------------------------------------------
def fig_missing(df):
    pct = (df.isna().mean() * 100)
    pct = pct[pct > 0].sort_values()

    fig, ax = plt.subplots(figsize=(8, 4.6))
    shades = vs.SEQ_BLUE(np.linspace(0.35, 0.95, len(pct)))
    ax.barh(pct.index, pct.values, color=shades, height=0.68)
    for name, v in pct.items():
        ax.annotate(f"{v:.1f}%", xy=(v, name), xytext=(5, 0),
                    textcoords="offset points", va="center",
                    fontsize=8.5, color=vs.INK_SOFT)

    ax.set_xlabel("% of rows missing")
    ax.set_xlim(0, pct.max() * 1.18)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    vs.titled(ax, "Missing values sit in the annotation columns only",
              "LN_IC50, Site and Histology have none - they are absent from this chart")
    vs.save(fig, FIG_DIR / "05_missing_values.png")


# --------------------------------------------------------------------------
# Figure 6 - the most and least effective individual drugs
# --------------------------------------------------------------------------
def fig_drug_extremes(df, k=12):
    g = df.groupby("DRUG_NAME")[TARGET].mean().sort_values()
    low, high = g.head(k), g.tail(k)
    order = pd.concat([high[::-1], low[::-1]])
    colors = [vs.RED] * k + [vs.BLUE] * k

    fig, ax = plt.subplots(figsize=(8.4, 7))
    ax.barh(order.index, order.values, color=colors, height=0.72)
    mean = df[TARGET].mean()
    ax.axvline(mean, color=vs.INK, linewidth=1.2, linestyle="--")
    # Pin the label to the top of the line in axes space, clear of every bar.
    ax.text(mean, 0.97, " overall mean", fontsize=9, color=vs.INK_SOFT,
            va="top", ha="left",
            transform=blended_transform_factory(ax.transData, ax.transAxes))

    ax.set_xlabel("mean LN(IC50) across all cell lines tested")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [plt.Rectangle((0, 0), 1, 1, color=vs.BLUE),
               plt.Rectangle((0, 0), 1, 1, color=vs.RED)]
    # Upper right is the one empty quadrant: the potent bars run left from zero.
    ax.legend(handles, [f"{k} most potent", f"{k} least potent"],
              loc="upper right")

    vs.titled(ax, "Potency varies by orders of magnitude between drugs",
              f"mean response of the {k} most and {k} least potent compounds")
    vs.save(fig, FIG_DIR / "06_drug_extremes.png")


# --------------------------------------------------------------------------
def write_summary(df):
    lines = []
    add = lines.append
    add("GDSC dataset - EDA summary")
    add("=" * 60)
    add(f"rows                : {len(df):,}")
    add(f"columns             : {df.shape[1]}")
    add(f"cell lines          : {df['COSMIC_ID'].nunique()}")
    add(f"drugs (DRUG_ID)     : {df['DRUG_ID'].nunique()}")
    add(f"drugs (DRUG_NAME)   : {df['DRUG_NAME'].nunique()}")
    add(f"target pathways     : {df['TARGET_PATHWAY'].nunique()}")
    add(f"cancer types        : {df['TCGA_DESC'].nunique()}")
    add("")
    add("LN_IC50")
    add("-" * 60)
    add(df[TARGET].describe().to_string())
    add("")
    add(f"mean-only baseline RMSE = SD = {df[TARGET].std():.4f}")
    add("")
    add("missing values (% of rows)")
    add("-" * 60)
    pct = (df.isna().mean() * 100).round(2)
    add(pct[pct > 0].sort_values(ascending=False).to_string())
    add("")
    add("cardinality of candidate categorical features")
    add("-" * 60)
    for c in ["COSMIC_ID", "DRUG_ID", "TCGA_DESC", "tissue_1", "tissue_2",
              "Site", "Histology", "TARGET_PATHWAY", "TARGET", "MSI",
              "Screen_Medium", "Growth_Properties"]:
        add(f"{c:<22} {df[c].nunique():>6}")

    path = OUT_DIR / "eda_summary.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  saved {path.name}")


def main():
    vs.apply_style()
    df = load_raw()
    print(f"loaded {len(df):,} rows\n")

    fig_target_distribution(df)
    fig_cancer_type_counts(df)
    fig_pathway_response(df)
    fig_matrix_coverage(df)
    fig_missing(df)
    fig_drug_extremes(df)
    write_summary(df)
    print(f"\nfigures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
