"""Non-deep baselines the neural network has to beat.

Four models, deliberately ordered from "no learning at all" upward:

  Mean          predicts the training mean for everything. Its RMSE is the
                standard deviation of the target - the number any real model
                must come in under to have earned its keep.
  Ridge         one-hot encoding + regularised linear regression. Captures
                "this drug is potent" and "this cell line is sensitive" as
                additive offsets, but nothing about their interaction.
  RandomForest  axis-aligned splits over the integer codes.
  HistGB        gradient boosting with native categorical handling - usually
                the strongest tabular baseline, and the one to watch.

Run:  python baselines.py [random|cell|drug]
"""
import sys
import time

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from config import OUT_DIR, SEED
from metrics import score, table
from preprocess import FEATURES, build


def models(cat_idx):
    """Name -> estimator. Ridge needs one-hot; the trees read the codes directly.

    cat_idx: column positions HistGB may treat as unordered categories. It bins
    categoricals into at most 255 levels, so COSMIC_ID (969) and DRUG_ID (295)
    cannot be declared - they stay as ordinal codes, which trees can still carve
    into ranges but less cleanly. One-hot Ridge and the embedding model have no
    such ceiling, which is part of what the comparison is measuring.
    """
    return {
        "Mean": DummyRegressor(strategy="mean"),

        "Ridge (one-hot)": make_pipeline(
            OneHotEncoder(handle_unknown="ignore", dtype="float32"),
            Ridge(alpha=1.0, solver="sparse_cg"),
        ),

        "RandomForest": RandomForestRegressor(
            n_estimators=120, min_samples_leaf=4,
            n_jobs=-1, random_state=SEED,
        ),

        # Telling it which columns are categorical stops it from reading the
        # integer codes as an ordering (drug 7 is not "less than" drug 8).
        "HistGB": HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.1, early_stopping=True,
            validation_fraction=0.1, categorical_features=cat_idx,
            max_bins=255, random_state=SEED,
        ),
    }


def run(scheme="random"):
    ds = build(scheme=scheme)
    X_tr, y_tr = ds.xy("train")
    X_te, y_te = ds.xy("test")

    cat_idx = [i for i, c in enumerate(FEATURES) if ds.cardinalities[c] <= 255]
    print(f"\ntraining baselines on {len(X_tr):,} rows, "
          f"testing on {len(X_te):,}")
    print(f"HistGB categorical columns: "
          f"{[FEATURES[i] for i in cat_idx]}\n")

    results = {}
    for name, model in models(cat_idx).items():
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        results[name] = score(y_te, model.predict(X_te))
        results[name]["fit_sec"] = round(time.perf_counter() - t0, 1)
        print(f"  {name:<18} RMSE {results[name]['RMSE']:.4f}   "
              f"({results[name]['fit_sec']}s)")

    out = table(results)
    print(f"\n--- test-set results, scheme = {scheme} ---")
    print(out.to_string())

    path = OUT_DIR / f"baselines_{scheme}.csv"
    out.to_csv(path)
    print(f"\nsaved {path}")
    return out


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "random")
