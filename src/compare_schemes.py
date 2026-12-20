"""Put the three split schemes side by side.

Raw RMSE is NOT comparable across these schemes: each holds out a different
test set, and those sets have different spreads (the mean-only baseline scores
2.77, 2.75 and 2.43 respectively). R-squared divides the error by that spread,
so it is the honest cross-scheme comparison, and 0 always means "no better than
predicting the average".

Run:  python compare_schemes.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import FIG_DIR, OUT_DIR
import viz_style as vs

SCHEMES = {
    "random": "Random rows\nfill gaps in the screen",
    "cell":   "Unseen cell lines\na new patient",
    "drug":   "Unseen drugs\na new compound",
}
ORDER = ["Embedding MLP", "HistGB", "Ridge (one-hot)", "RandomForest"]


def collect():
    frames = {}
    for scheme in SCHEMES:
        path = OUT_DIR / f"comparison_{scheme}.csv"
        if not path.exists():
            print(f"  missing {path.name} - run baselines.py, train.py "
                  f"and evaluate.py for '{scheme}' first")
            continue
        frames[scheme] = pd.read_csv(path, index_col=0)
    return frames


def fig_generalisation(frames):
    present = [s for s in SCHEMES if s in frames]
    models = [m for m in ORDER if all(m in frames[s].index for s in present)]

    y = np.arange(len(models))
    height = 0.8 / len(present)

    # One badly-behaved model (RandomForest on unseen drugs) scores far below
    # the rest. Letting it set the axis would flatten every other bar, so the
    # axis is clamped and anything beyond it is labelled with its real value.
    floor = -1.0

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    clipped = []
    for i, scheme in enumerate(present):
        vals = np.array([frames[scheme].loc[m, "R2"] for m in models])
        offset = (i - (len(present) - 1) / 2) * height
        ypos = y - offset
        ax.barh(ypos, np.maximum(vals, floor), height=height * 0.88,
                color=vs.SERIES[i], label=SCHEMES[scheme].split("\n")[0],
                zorder=3)
        for yy, v in zip(ypos, vals):
            if v < floor:
                clipped.append((yy, v))

    for yy, v in clipped:
        ax.annotate(f"{v:.2f}  ", xy=(floor, yy), xytext=(4, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=9, color=vs.SURFACE, fontweight="semibold",
                    zorder=5)
        ax.annotate("off scale", xy=(floor, yy), xytext=(0, -13),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=8, color=vs.INK_SOFT, zorder=5)

    ax.axvline(0, color=vs.INK, linewidth=1.2, zorder=4)
    ax.set_yticks(y, models)
    ax.invert_yaxis()          # best model on top
    ax.set_xlabel("R²  on that scheme's own test set   "
                  "(0 = no better than predicting the average)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper left", ncols=1)  # bottom-left now holds the clipped bar
    ax.set_xlim(floor, 1.0)

    vs.titled(ax, "New cell lines cost some accuracy; new drugs cost all of it",
              "same models, same features - only what is held out changes")
    vs.save(fig, FIG_DIR / "13_generalisation_gap.png")


def write_table(frames):
    rows = []
    for scheme, df in frames.items():
        for model, r in df.iterrows():
            rows.append({"scheme": scheme, "model": model, "RMSE": r["RMSE"],
                         "MAE": r["MAE"], "R2": r["R2"], "Pearson": r["Pearson"]})
    out = pd.DataFrame(rows)

    wide = out.pivot(index="model", columns="scheme", values="R2")
    wide = wide.reindex([m for m in ORDER + ["Mean"] if m in wide.index])
    wide = wide[[s for s in SCHEMES if s in wide.columns]]

    out.to_csv(OUT_DIR / "comparison_all_schemes.csv", index=False)
    print("\n--- R2 by model and split scheme ---")
    print(wide.round(4).to_string())
    print("\n--- RMSE by model and split scheme ---")
    print(out.pivot(index="model", columns="scheme", values="RMSE")
             .reindex(wide.index)[wide.columns].round(4).to_string())
    print("\nsaved comparison_all_schemes.csv")


def main():
    vs.apply_style()
    frames = collect()
    if len(frames) < 2:
        print("\nnot enough schemes to compare yet")
        return
    fig_generalisation(frames)
    write_table(frames)


if __name__ == "__main__":
    main()
