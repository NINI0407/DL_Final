"""Figures and tables that compare the trained model against the baselines.

Reads what baselines.py and train.py wrote to outputs/, so it needs both to
have run first.

Run:  python evaluate.py [random|cell|drug]
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import FIG_DIR, OUT_DIR
import viz_style as vs


# --------------------------------------------------------------------------
# Figure 7 - did the network actually learn, and did it overfit?
# --------------------------------------------------------------------------
def _checkpoint_epoch(h, min_delta=1e-4):
    """The epoch whose weights train.py actually kept.

    Mirrors the training loop's rule: an epoch only counts as best if it beats
    the record by more than min_delta. Taking a plain idxmin here would name a
    later epoch that never got checkpointed.
    """
    best, best_row = float("inf"), None
    for _, row in h.iterrows():
        if row["val_rmse"] < best - min_delta:
            best, best_row = row["val_rmse"], row
    return best_row


def fig_training_curve(scheme):
    h = pd.read_csv(OUT_DIR / f"history_{scheme}.csv")
    best = _checkpoint_epoch(h)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(h["epoch"], h["train_rmse"], color=vs.SERIES[1], linewidth=2)
    ax.plot(h["epoch"], h["val_rmse"], color=vs.BLUE, linewidth=2)

    # The curves converge, so end-labels would collide: name each line where
    # the gap between them is widest instead.
    gap_at = int(h.loc[(h["train_rmse"] - h["val_rmse"]).idxmax(), "epoch"])
    row = h[h["epoch"] == gap_at].iloc[0]
    ax.annotate("training", xy=(gap_at, row["train_rmse"]), xytext=(0, 9),
                textcoords="offset points", color=vs.SERIES[1],
                fontsize=9.5, ha="center", fontweight="semibold")
    ax.annotate("validation", xy=(gap_at, row["val_rmse"]), xytext=(0, -20),
                textcoords="offset points", color=vs.BLUE,
                fontsize=9.5, ha="center", fontweight="semibold")

    ax.scatter([best["epoch"]], [best["val_rmse"]], s=55, zorder=5,
               color=vs.BLUE, edgecolor=vs.SURFACE, linewidth=2)
    ax.annotate(f"checkpoint kept\nepoch {int(best['epoch'])}, "
                f"val RMSE {best['val_rmse']:.4f}",
                xy=(best["epoch"], best["val_rmse"]), xytext=(-12, 30),
                textcoords="offset points", fontsize=9, color=vs.INK, ha="right")

    ax.set_xlim(0, h["epoch"].max() * 1.06)
    ax.set_xlabel("epoch")
    ax.set_ylabel("RMSE  (ln IC50 units)")

    # Which way the gap runs is the whole story, and it flips between schemes:
    # read it off the curves rather than asserting one of the two.
    tail = h.tail(max(1, len(h) // 5))
    gap = float((tail["val_rmse"] - tail["train_rmse"]).mean())
    if gap > 0.05:
        title = "Validation error stalls while training error keeps falling"
        sub = (f"the curves separate by {gap:.2f} RMSE - the model is "
               f"memorising, and early stopping cuts it off")
    else:
        title = "The curves descend together and converge"
        sub = ("training error stays at or above validation error - dropout "
               "and weight decay are doing the work, with no overfitting")
    vs.titled(ax, title, sub)
    vs.save(fig, FIG_DIR / f"07_training_curve_{scheme}.png")


# --------------------------------------------------------------------------
# Figure 8 - where do the predictions land?
# --------------------------------------------------------------------------
def fig_pred_vs_actual(scheme):
    d = np.load(OUT_DIR / f"predictions_{scheme}.npz")
    y, p = d["y_true"], d["y_pred"]
    lo, hi = min(y.min(), p.min()), max(y.max(), p.max())

    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    # 36k points would be an unreadable blob; density is the honest encoding.
    hb = ax.hexbin(y, p, gridsize=58, cmap=vs.SEQ_BLUE, mincnt=1,
                   linewidths=0, extent=(lo, hi, lo, hi))
    ax.plot([lo, hi], [lo, hi], color=vs.INK, linewidth=1.4, linestyle="--")
    ax.annotate("perfect prediction", xy=(hi, hi), xytext=(-10, -28),
                textcoords="offset points", ha="right",
                fontsize=9, color=vs.INK_SOFT)

    cb = fig.colorbar(hb, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label("experiments per hexagon", color=vs.INK_SOFT, fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=vs.INK_SOFT, labelsize=8)

    r = np.corrcoef(y, p)[0, 1]
    rmse = float(np.sqrt(((p - y) ** 2).mean()))
    ax.set_xlabel("measured LN(IC50)")
    ax.set_ylabel("predicted LN(IC50)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    title = ("Predictions track measurement across the whole range" if r > 0.8
             else "Predictions barely follow the measurements" if r > 0.5
             else "The cloud sits off the diagonal: predictions miss")
    vs.titled(ax, title,
              f"test set, n = {len(y):,}   |   RMSE {rmse:.3f}   Pearson r {r:.3f}")
    vs.save(fig, FIG_DIR / f"08_pred_vs_actual_{scheme}.png")


# --------------------------------------------------------------------------
# Figure 9 - what does the model get wrong?
# --------------------------------------------------------------------------
def fig_residuals(scheme):
    d = np.load(OUT_DIR / f"predictions_{scheme}.npz")
    resid = d["y_pred"] - d["y_true"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    counts, _, _ = ax1.hist(resid, bins=80, color=vs.BLUE,
                            edgecolor=vs.SURFACE, linewidth=0.3)
    ax1.axvline(0, color=vs.INK, linewidth=1.4, linestyle="--")
    ax1.set_ylim(0, counts.max() * 1.12)
    ax1.set_xlabel("residual  (predicted - measured)")
    ax1.set_ylabel("experiments")
    ax1.grid(axis="x", visible=False)
    bias = float(resid.mean())
    vs.titled(ax1,
              "Errors are centred and roughly symmetric" if abs(bias) < 0.15
              else "Errors are systematically biased, not just noisy",
              f"mean {bias:+.3f}   SD {resid.std():.3f}"
              + ("" if abs(bias) < 0.15 else
                 f"   - predictions sit {abs(bias):.2f} "
                 f"{'below' if bias < 0 else 'above'} measurement on average"))

    ax2.hexbin(d["y_true"], resid, gridsize=50, cmap=vs.SEQ_BLUE,
               mincnt=1, linewidths=0)
    ax2.axhline(0, color=vs.INK, linewidth=1.4, linestyle="--")
    ax2.set_xlabel("measured LN(IC50)")
    ax2.set_ylabel("residual")

    # A negative slope here means predictions are shrunk toward the mean.
    slope = float(np.corrcoef(d["y_true"], resid)[0, 1])
    if slope < -0.2:
        vs.titled(ax2, "But the model pulls extremes toward the mean",
                  f"residual vs measured r = {slope:.2f}: under-predicts "
                  f"resistant cases, over-predicts sensitive ones")
    else:
        vs.titled(ax2, "Errors are flat across the measured range",
                  f"residual vs measured r = {slope:.2f}: no systematic "
                  f"shrinkage toward the mean")

    fig.tight_layout()
    vs.save(fig, FIG_DIR / f"09_residuals_{scheme}.png")


# --------------------------------------------------------------------------
# Figure 10 - the headline comparison
# --------------------------------------------------------------------------
def fig_model_comparison(scheme):
    base = pd.read_csv(OUT_DIR / f"baselines_{scheme}.csv", index_col=0)
    deep = pd.read_csv(OUT_DIR / f"deep_{scheme}.csv", index_col=0)
    all_models = pd.concat([base, deep]).sort_values("RMSE", ascending=False)

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    # The model under test is the point of the chart; the rest is context.
    colors = [vs.BLUE if n == "Embedding MLP" else "#b6d5f8"
              for n in all_models.index]
    ax.barh(all_models.index, all_models["RMSE"], color=colors, height=0.68)

    for name, row in all_models.iterrows():
        ax.annotate(f"{row['RMSE']:.4f}", xy=(row["RMSE"], name),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9,
                    color=vs.INK if name == "Embedding MLP" else vs.INK_SOFT,
                    fontweight="semibold" if name == "Embedding MLP" else "normal")

    ax.set_xlim(0, all_models["RMSE"].max() * 1.16)
    ax.set_xlabel("test RMSE  (lower is better)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    winner = all_models["RMSE"].idxmin()
    vs.titled(ax, f"{winner} gives the lowest error",
              f"same {scheme} split, same test set, identical scoring")
    vs.save(fig, FIG_DIR / f"10_model_comparison_{scheme}.png")


# --------------------------------------------------------------------------
def write_comparison(scheme):
    base = pd.read_csv(OUT_DIR / f"baselines_{scheme}.csv", index_col=0)
    deep = pd.read_csv(OUT_DIR / f"deep_{scheme}.csv", index_col=0)
    out = pd.concat([base, deep]).sort_values("RMSE")

    mean_rmse = base.loc["Mean", "RMSE"]
    out["vs_mean_%"] = ((1 - out["RMSE"] / mean_rmse) * 100).round(1)

    path = OUT_DIR / f"comparison_{scheme}.csv"
    out.to_csv(path)
    print(f"\n--- all models, scheme = {scheme} ---")
    print(out.to_string())
    print(f"\nsaved {path.name}")
    return out


def main(scheme="random"):
    vs.apply_style()
    fig_training_curve(scheme)
    fig_pred_vs_actual(scheme)
    fig_residuals(scheme)
    fig_model_comparison(scheme)
    write_comparison(scheme)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "random")
