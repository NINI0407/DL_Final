"""Turn the raw GDSC table into model-ready integer-coded splits.

Design decisions worth knowing before reading the code:

* **Split first, encode second.** Encoders are fitted on the training split
  only. Index 0 of every feature is reserved as UNK, so a value the model never
  saw during training has somewhere to land. Fitting on the full table instead
  would quietly leak the test set's vocabulary into training.

* **Missing is a category, not a dropped row.** The annotation columns are up to
  21% empty but LN_IC50 never is, so filling with "Unknown" keeps every one of
  the 242,035 measurements. "Unknown" (learned) and UNK (unseen) stay distinct.

* **Three split schemes.** 'random' answers "can we fill in the gaps of the
  screening matrix?". 'cell' and 'drug' hold out whole cell lines or whole drugs
  and answer the harder question - does this work on a patient, or a compound,
  the model has never met?

* **AUC and Z_SCORE are excluded.** They come off the same dose-response curve
  as LN_IC50; using them as features would be leakage, not prediction.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import CAT_COLS, ID_COLS, SEED, TARGET
from data import load_raw

FEATURES = ID_COLS + CAT_COLS
UNK = 0  # reserved index, shared by every feature

# Dropped on purpose:
#   AUC, Z_SCORE        - leak the target
#   CNA/Gene_Expression/Methylation - >95% a single value, and they only record
#                         whether an assay exists, not any measurement
#   cancer_type_tcga    - 21% missing and redundant with TCGA_DESC
#   DRUG_NAME           - 9 names map to 2 DRUG_IDs each; DRUG_ID is the real key
#   TARGET              - free text, 185 values, 11% missing; TARGET_PATHWAY is
#                         the cleaner summary of the same information


@dataclass
class Dataset:
    """Encoded splits plus everything the model needs to size its embeddings."""
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    cardinalities: dict[str, int]
    scheme: str
    encoders: dict[str, dict] = field(repr=False, default_factory=dict)

    @property
    def features(self) -> list[str]:
        return FEATURES

    def xy(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        df = getattr(self, split)
        return df[FEATURES].to_numpy(np.int64), df[TARGET].to_numpy(np.float32)


# --------------------------------------------------------------------------
# splitting
# --------------------------------------------------------------------------
def _split_by_group(df, group_col, fracs, seed):
    """Hold out whole groups, so no group appears in two splits."""
    rng = np.random.default_rng(seed)
    groups = df[group_col].unique()
    rng.shuffle(groups)

    n_tr = int(len(groups) * fracs[0])
    n_va = int(len(groups) * fracs[1])
    parts = (groups[:n_tr], groups[n_tr:n_tr + n_va], groups[n_tr + n_va:])
    return [df[df[group_col].isin(p)].copy() for p in parts]


def _split_rows(df, fracs, seed):
    """Plain row-wise shuffle."""
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_tr = int(len(shuffled) * fracs[0])
    n_va = int(len(shuffled) * fracs[1])
    return [shuffled.iloc[:n_tr].copy(),
            shuffled.iloc[n_tr:n_tr + n_va].copy(),
            shuffled.iloc[n_tr + n_va:].copy()]


def make_splits(df, scheme="random", fracs=(0.70, 0.15), seed=SEED):
    if scheme == "random":
        return _split_rows(df, fracs, seed)
    if scheme == "cell":
        return _split_by_group(df, "COSMIC_ID", fracs, seed)
    if scheme == "drug":
        return _split_by_group(df, "DRUG_ID", fracs, seed)
    raise ValueError(f"unknown scheme {scheme!r}; use random, cell or drug")


# --------------------------------------------------------------------------
# encoding
# --------------------------------------------------------------------------
def fit_encoders(train: pd.DataFrame) -> dict[str, dict]:
    """value -> index per feature, with 0 held back for unseen values."""
    return {
        col: {v: i for i, v in enumerate(sorted(train[col].unique()), start=1)}
        for col in FEATURES
    }


def apply_encoders(df: pd.DataFrame, encoders: dict[str, dict]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col, mapping in encoders.items():
        out[col] = df[col].map(mapping).fillna(UNK).astype("int64")
    out[TARGET] = df[TARGET].to_numpy(np.float32)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
def build(scheme: str = "random", seed: int = SEED, verbose: bool = True) -> Dataset:
    df = load_raw()

    # Missing annotation becomes its own category; the target is never missing.
    for col in CAT_COLS:
        df[col] = df[col].fillna("Unknown").astype(str)

    tr, va, te = make_splits(df, scheme=scheme, seed=seed)
    encoders = fit_encoders(tr)
    # +1 for the reserved UNK slot at index 0
    cards = {col: len(m) + 1 for col, m in encoders.items()}

    ds = Dataset(
        train=apply_encoders(tr, encoders),
        val=apply_encoders(va, encoders),
        test=apply_encoders(te, encoders),
        cardinalities=cards,
        scheme=scheme,
        encoders=encoders,
    )

    if verbose:
        _report(ds, tr, va, te)
    return ds


def _report(ds, tr, va, te):
    n = len(tr) + len(va) + len(te)
    print(f"scheme = {ds.scheme!r}")
    for name, part in (("train", tr), ("val", va), ("test", te)):
        print(f"  {name:<6} {len(part):>8,} rows ({100*len(part)/n:>4.1f}%)   "
              f"cell lines {part['COSMIC_ID'].nunique():>4}   "
              f"drugs {part['DRUG_ID'].nunique():>4}")

    # The guarantee the split scheme is supposed to provide.
    for col, label in (("COSMIC_ID", "cell lines"), ("DRUG_ID", "drugs")):
        shared = len(set(tr[col]) & set(te[col]))
        print(f"  {label} shared between train and test: {shared}")

    unseen = (ds.test[FEATURES] == UNK).sum()
    unseen = unseen[unseen > 0]
    if len(unseen):
        print("  test rows hitting the UNK index:")
        print(unseen.to_string().replace("\n", "\n    ").rjust(4))

    y = ds.train[TARGET]
    print(f"  train LN_IC50: mean {y.mean():.3f}  sd {y.std():.3f}  "
          f"(sd = the mean-only baseline RMSE)")


if __name__ == "__main__":
    for s in ("random", "cell", "drug"):
        build(scheme=s)
        print()
