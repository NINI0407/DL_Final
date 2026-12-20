"""Project the learned embeddings with t-SNE and ask whether they recovered biology.

The model was never told what a drug does - only an integer id and a pathway
label. If drugs that share a mechanism end up near each other in embedding
space, the network learned something about pharmacology rather than just
memorising a lookup table.

A scatter plot alone is suggestive, not evidence, so each figure also reports
**k-NN purity**: the share of each point's k nearest neighbours that carry the
same label, measured in the full embedding space, against the rate you would
expect if the vectors were arranged at random.

Run:  python tsne.py [random|cell|drug]
"""
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from config import FIG_DIR, OUT_DIR, SEED
from data import load_raw
from model import DrugResponseNet
from preprocess import build
import viz_style as vs

N_PANELS = 8          # top labels to highlight; the rest become context
K_NEIGHBOURS = 10

# "Unclassified" and "Other" are not mechanisms - they are the absence of an
# annotation. Counting two such drugs as sharing a label would inflate purity
# while meaning nothing, so they are scored and panelled as context only.
NON_LABELS = {"Unclassified", "Other", "Other, kinases", "Unknown"}


# --------------------------------------------------------------------------
def load_model(scheme):
    ckpt = torch.load(OUT_DIR / f"model_{scheme}.pt", weights_only=False)
    model = DrugResponseNet(ckpt["cardinalities"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def labelled_vectors(model, ds, raw, feature, key, label_col):
    """Embedding rows paired with a human-readable label.

    Row 0 of every table is the reserved UNK slot and is dropped - it was never
    trained against any real entity.
    """
    vectors = model.embedding_table(feature).numpy()
    index_to_key = {idx: k for k, idx in ds.encoders[feature].items()}

    lookup = raw.drop_duplicates(subset=key).set_index(key)[label_col]
    rows, labels, keys = [], [], []
    for idx in range(1, vectors.shape[0]):
        k = index_to_key.get(idx)
        if k is None or k not in lookup.index:
            continue
        rows.append(vectors[idx])
        labels.append(str(lookup.loc[k]))
        keys.append(k)
    return np.array(rows), np.array(labels), keys


def knn_purity(vectors, labels, k=K_NEIGHBOURS):
    """Share of nearest neighbours sharing a point's label, vs chance."""
    k = min(k, len(vectors) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(vectors)
    _, idx = nn.kneighbors(vectors)
    same = (labels[idx[:, 1:]] == labels[:, None]).mean()

    # Chance level: draw a neighbour at random from the rest of the set.
    _, counts = np.unique(labels, return_counts=True)
    n = len(labels)
    chance = float((counts * (counts - 1)).sum() / (n * (n - 1)))
    return float(same), chance


# --------------------------------------------------------------------------
def fig_small_multiples(xy, labels, top, title, sub, path):
    """One panel per frequent label: the whole cloud in grey, that label in blue.

    Twenty-four categories cannot be told apart by hue - no validated palette
    carries that many distinguishable colours - so identity is carried by
    position in the grid instead of by colour.
    """
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), sharex=True, sharey=True)
    for ax, name in zip(axes.ravel(), top):
        mask = labels == name
        ax.scatter(xy[~mask, 0], xy[~mask, 1], s=11, color="#e0e0e0",
                   linewidths=0, zorder=1)
        ax.scatter(xy[mask, 0], xy[mask, 1], s=26, color=vs.BLUE,
                   edgecolor=vs.SURFACE, linewidths=0.6, zorder=2)
        ax.set_title(f"{name}  (n={int(mask.sum())})", loc="left",
                     fontsize=10.5, color=vs.INK, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(visible=False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)

    for ax in axes.ravel()[len(top):]:
        ax.set_visible(False)

    fig.suptitle(title, x=0.012, y=0.985, ha="left",
                 fontsize=15, fontweight="semibold", color=vs.INK)
    fig.text(0.012, 0.938, sub, ha="left", fontsize=9.5, color=vs.INK_SOFT)
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    vs.save(fig, path)


def run(scheme="random"):
    vs.apply_style()
    ds = build(scheme=scheme, verbose=False)
    model = load_model(scheme)
    raw = load_raw()

    jobs = [
        dict(feature="DRUG_ID", key="DRUG_ID", label_col="TARGET_PATHWAY",
             what="drug", by="target pathway", n_fig=11),
        dict(feature="COSMIC_ID", key="COSMIC_ID", label_col="Site",
             what="cell line", by="tissue of origin", n_fig=12),
    ]

    summary = {}
    for job in jobs:
        vectors, labels, _ = labelled_vectors(
            model, ds, raw, job["feature"], job["key"], job["label_col"])

        # Score and panel only the labels that mean something.
        real = np.array([lab not in NON_LABELS for lab in labels])
        purity, chance = knn_purity(vectors[real], labels[real])
        ratio = purity / chance
        top = (pd.Series(labels[real]).value_counts()
               .head(N_PANELS).index.tolist())

        print(f"\n{job['what']} embeddings: {vectors.shape[0]} x {vectors.shape[1]}"
              f"  ({int(real.sum())} with an informative {job['label_col']})")
        print(f"  {K_NEIGHBOURS}-NN purity: {purity:.3f}   "
              f"chance {chance:.3f}   enrichment {ratio:.1f}x")

        xy = TSNE(n_components=2, perplexity=30, init="pca",
                  learning_rate="auto", random_state=SEED).fit_transform(vectors)

        # Let the number set the claim, not the other way round.
        if ratio >= 2.5:
            verdict = f"clear enrichment, {ratio:.1f}x above chance"
        elif ratio >= 1.5:
            verdict = f"weak enrichment, only {ratio:.1f}x above chance"
        else:
            verdict = "no structure beyond chance"

        fig_small_multiples(
            xy, labels, top,
            title=f"Learned {job['what']} embeddings, grouped by {job['by']}",
            sub=(f"t-SNE of the {vectors.shape[1]}-d embedding table   |   "
                 f"{K_NEIGHBOURS}-NN purity {purity:.2f} vs {chance:.2f} "
                 f"expected by chance - {verdict}"),
            path=FIG_DIR / f"{job['n_fig']}_tsne_{job['what'].replace(' ', '_')}_{scheme}.png",
        )
        summary[job["what"]] = {"label": job["label_col"], "purity": purity,
                                "chance": chance, "enrichment": ratio}

    pd.DataFrame(summary).T.to_csv(OUT_DIR / f"embedding_purity_{scheme}.csv")
    print(f"\nsaved embedding_purity_{scheme}.csv")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "random")
