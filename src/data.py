"""Loading and cleaning of the GDSC dataset.

The Kaggle archive holds three usable files, but only two carry information:

  GDSC_DATASET.csv    main table: GDSC2 screening results already joined with
                      cell-line annotation (242,035 rows, one per cell line x drug)
  GDSC2-dataset.csv   the same 242,035 experiments plus assay parameters; the
                      overlap on (COSMIC_ID, DRUG_ID) is complete, so it is unused
  Cell_Lines_Details.xlsx
                      sheet 'COSMIC tissue classification' adds Site and Histology,
                      which are absent from the main table and cover all 969 cell
                      lines with no missing values
"""
import warnings

import pandas as pd

from config import CELL_XLSX, MAIN_CSV, RENAME


def load_raw(merge_tissue: bool = True) -> pd.DataFrame:
    """Return the main table, optionally enriched with Site and Histology.

    No rows are dropped and no encoding is applied: this is the frame the EDA
    works on.
    """
    df = pd.read_csv(MAIN_CSV, low_memory=False)
    df = df.rename(columns=RENAME)

    if merge_tissue:
        df = df.merge(_load_tissue(), on="COSMIC_ID", how="left")

    return df


def _load_tissue() -> pd.DataFrame:
    """Site and Histology per cell line, from the Excel annotation file."""
    with warnings.catch_warnings():
        # openpyxl complains about a drawing extension it cannot parse; the
        # cell values we need are read correctly regardless.
        warnings.simplefilter("ignore", UserWarning)
        tis = pd.read_excel(CELL_XLSX, sheet_name="COSMIC tissue classification")

    tis = tis.dropna(subset=["COSMIC_ID"])
    tis["COSMIC_ID"] = tis["COSMIC_ID"].astype("int64")
    return tis[["COSMIC_ID", "Site", "Histology"]]


if __name__ == "__main__":
    frame = load_raw()
    print(f"{frame.shape[0]:,} rows x {frame.shape[1]} columns")
    print(f"cell lines: {frame['COSMIC_ID'].nunique()}   drugs: {frame['DRUG_ID'].nunique()}")
    missing = frame.isna().sum()
    print("\ncolumns with missing values:")
    print(missing[missing > 0].to_string())
