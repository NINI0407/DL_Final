"""Project-wide paths and constants."""
from pathlib import Path

# --- paths ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "archive"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"

MAIN_CSV = DATA_DIR / "GDSC_DATASET.csv"
CELL_XLSX = DATA_DIR / "Cell_Lines_Details.xlsx"

FIG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

# --- modelling ---
TARGET = "LN_IC50"
SEED = 42

# Columns that leak the target: AUC and Z_SCORE are derived from the same
# dose-response curve as LN_IC50, so using them as features is cheating.
LEAKY_COLS = ["AUC", "Z_SCORE"]

# High-cardinality IDs -> embeddings
ID_COLS = ["COSMIC_ID", "DRUG_ID"]

# Low-cardinality categoricals -> embeddings / one-hot
CAT_COLS = [
    "TCGA_DESC",
    "tissue_1",
    "tissue_2",
    "Site",
    "Histology",
    "TARGET_PATHWAY",
    "MSI",
    "Screen_Medium",
    "Growth_Properties",
]

# Readable names for the awkward original column headers
RENAME = {
    "GDSC Tissue descriptor 1": "tissue_1",
    "GDSC Tissue descriptor 2": "tissue_2",
    "Cancer Type (matching TCGA label)": "cancer_type_tcga",
    "Microsatellite instability Status (MSI)": "MSI",
    "Screen Medium": "Screen_Medium",
    "Growth Properties": "Growth_Properties",
    "Gene Expression": "Gene_Expression",
}
