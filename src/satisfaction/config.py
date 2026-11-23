"""Project-wide paths and constants.

Every path is resolved from the repository root so notebooks, scripts and tests
see exactly the same files regardless of the working directory.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --- Data -----------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_FILE = DATA_DIR / "raw" / "SatisfactionRawDataset.csv"
PROCESSED_DIR = DATA_DIR / "processed"
ATTRIBUTES_FILE = PROCESSED_DIR / "SatisfactionPreparedCleanAttributes.csv"
CLASSES_FILE = PROCESSED_DIR / "SatisfactionBinaryEncodedClasses.csv"
CHECKSUMS_FILE = PROCESSED_DIR / "checksums.json"
SPLITS_FILE = DATA_DIR / "splits" / "splits.json"
PREPARATION_NOTEBOOK = PROJECT_ROOT / "notebooks" / "01_PreparingSatisfactionDataset.ipynb"
TARGET_COLUMN = "Satisfaction"

# --- Partitioning ---------------------------------------------------------
SPLIT_SEED = 42
TRAIN_FRACTION = 0.80
DEV_FRACTION = 0.10
TEST_FRACTION = 0.10

# --- Problem reference levels ---------------------------------------------
# Bayes error given in the assignment: error of current state-of-the-art
# airline satisfaction predictors. Target accuracy is therefore 97 %.
BAYES_ERROR = 0.03

# --- Experiment tracking --------------------------------------------------
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RUNS_DIR = EXPERIMENTS_DIR / "runs"
REGISTRY_FILE = EXPERIMENTS_DIR / "registry.jsonl"
FINAL_SPEC_FILE = EXPERIMENTS_DIR / "final_spec.json"
MODELS_DIR = PROJECT_ROOT / "models"

# --- Documentation / report -----------------------------------------------
DOCS_DIR = PROJECT_ROOT / "docs"
LOGBOOK_FILE = DOCS_DIR / "logbook.md"
REPORT_DIR = PROJECT_ROOT / "report"
REPORT_FIGURES_DIR = REPORT_DIR / "figures"
REPORT_TABLES_DIR = REPORT_DIR / "tables"

# Paths whose modification makes a result non-reproducible from the recorded
# commit (used to compute the "dirty" flag stored with every run).
CODE_PATHS_FOR_DIRTY_CHECK = ("src", "data", "requirements.txt", "pyproject.toml")
