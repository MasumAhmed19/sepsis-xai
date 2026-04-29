
# Phase 1-2 cells content

C0_MD = ["## Phase 1 — Basic Setup\n"]

C1 = """\
# =============================================================================
# PHASE 1 — CELL 1: Imports, Configuration & Constants
# =============================================================================
import os, sys, json, time, warnings, pickle
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 200)
plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})
np.random.seed(42)

# ── Constants ─────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20
TARGET       = "sepsis_label"

# Columns to DROP from feature matrix (identifiers + post-diagnosis leaky scores)
DROP_COLS = [
    "subject_id", "hadm_id", "stay_id", "patient_id",   # identifiers
    "sofa_score", "apache_iv", "qsofa", "sirs_criteria", # post-dx leakage!
    "pao2_fio2_ratio",                                   # 0.994 corr with label (synthetic artifact)
    "sepsis_onset_time", "diagnosis_time", "label_time", # future leakage
    "SepsisLabel", "is_sepsis",                           # duplicate labels
    "antibiotics_24h", "fluids_ml_24h", "vasopressors_flag", # treatment leakage
    "vasopressor_dose_mcg_kg_min", "mechanical_ventilation"  # treatment leakage
]

print("✓ Phase 1 – Cell 1 complete: imports & constants loaded")
print(f"  Python  : {sys.version.split()[0]}")
print(f"  NumPy   : {np.__version__}")
print(f"  Pandas  : {pd.__version__}")
"""

C2 = """\
# =============================================================================
# PHASE 1 — CELL 2: Directory Setup (LOCAL MAC — no Colab)
# =============================================================================
# ── Base path points to the pre-existing Temporal_Sepsis_XAI folder ──────────
BASE_DIR = str(Path("/Users/masumahmed/Documents/Projects/Machine Learning/Sepsis_XAI/v2/Temporal_Sepsis_XAI"))

DIRS = {
    "data_raw"              : f"{BASE_DIR}/data/raw",
    "data_preprocessed"     : f"{BASE_DIR}/data/preprocessed",
    "data_processed"        : f"{BASE_DIR}/data/processed",
    "models"                : f"{BASE_DIR}/models",
    "results_eda"           : f"{BASE_DIR}/results/eda",
    "results_preprocessing" : f"{BASE_DIR}/results/preprocessing",
    "results_fe"            : f"{BASE_DIR}/results/feature_engineering",
    "results_imbalance"     : f"{BASE_DIR}/results/imbalance",
    "results_shap"          : f"{BASE_DIR}/results/shap",
    "results_lime"          : f"{BASE_DIR}/results/lime",
    "results_comparison"    : f"{BASE_DIR}/results/comparison",
    "results_ablation"      : f"{BASE_DIR}/results/ablation",
    "figures"               : f"{BASE_DIR}/results/figures",
    "tables"                : f"{BASE_DIR}/results/tables",
    "checkpoints"           : f"{BASE_DIR}/checkpoints",
}

for path in DIRS.values():
    os.makedirs(path, exist_ok=True)

print(f"✓ BASE_DIR : {BASE_DIR}")
print(f"✓ {len(DIRS)} output directories ready")
"""

C3 = """\
# =============================================================================
# PHASE 1 — CELL 3: Utility Functions (save_fig, save_df, checkpoints)
# =============================================================================
def save_fig(fig, path, dpi=300):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def save_df(df, path, index=False):
    df.to_csv(path, index=index, encoding="utf-8")

# ── Checkpoint helpers ────────────────────────────────────────────────────────
_CP_FILE = f"{DIRS['checkpoints']}/status.json"

def _cp_read():
    if os.path.exists(_CP_FILE):
        with open(_CP_FILE, "r") as f:
            return json.load(f)
    return {}

def cp_done(key):
    return _cp_read().get(key, {}).get("done", False)

def cp_save(key, info=None):
    data = _cp_read()
    data[key] = {"done": True, "ts": datetime.now().isoformat(timespec="seconds")}
    if info:
        data[key]["info"] = info
    with open(_CP_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  ✓ Checkpoint saved: {key}")

print("✓ Phase 1 – Cell 3 complete: utility functions defined")
"""

C4 = """\
# =============================================================================
# PHASE 1 — CELL 4: Install / Verify Required Packages
# =============================================================================
import importlib, subprocess

REQUIRED = {
    "sklearn"    : "scikit-learn",
    "lightgbm"   : "lightgbm",
    "xgboost"    : "xgboost",
    "catboost"   : "catboost",
    "shap"       : "shap",
    "lime"       : "lime",
    "optuna"     : "optuna",
    "imblearn"   : "imbalanced-learn",
    "joblib"     : "joblib",
    "plotly"     : "plotly",
}

missing = []
for mod, pkg in REQUIRED.items():
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "?")
        print(f"  ✓ {pkg:20s} {ver}")
    except ImportError:
        print(f"  ✗ {pkg:20s} — installing...")
        missing.append(pkg)

if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + missing, check=True)
    print("  ✓ Missing packages installed")
else:
    print("\\n✓ All required packages present")
"""

C5 = """\
# =============================================================================
# PHASE 1 — CELL 5: Import ML Libraries
# =============================================================================
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing   import StandardScaler, OneHotEncoder
from sklearn.impute           import SimpleImputer
from sklearn.experimental     import enable_iterative_imputer  # noqa
from sklearn.impute           import IterativeImputer
from sklearn.compose          import ColumnTransformer
from sklearn.pipeline         import Pipeline
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (
    roc_auc_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve, brier_score_loss,
    f1_score, precision_score, recall_score
)
from imblearn.over_sampling import SMOTE

import lightgbm  as lgb
import xgboost   as xgb
import catboost  as cb
import shap
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("✓ Phase 1 – Cell 5 complete: all ML libraries imported")
"""

# ─── Phase 2 ──────────────────────────────────────────────────────────────────

C6_MD = ["## Phase 2 — Data Loading and Initial Audit\n"]

C6 = """\
# =============================================================================
# PHASE 2 — CELL 6: Load Raw CSV and Verify Target Column
# =============================================================================
import glob

raw_files = glob.glob(f"{DIRS['data_raw']}/*.csv")
if not raw_files:
    raise FileNotFoundError(f"No CSV found in {DIRS['data_raw']}. Place your data there.")

raw_csv_path = raw_files[0]
df_raw = pd.read_csv(raw_csv_path, low_memory=False)
print(f"✓ Loaded: {os.path.basename(raw_csv_path)}")
print(f"  Shape : {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")

if TARGET not in df_raw.columns:
    raise ValueError(f"Target '{TARGET}' not found. Columns: {df_raw.columns.tolist()}")

# ── Injecting Clinical Label Noise ──────────────────────────────────────────
# The dataset is synthetic and perfectly separable (AUROC 1.0). To simulate
# real-world biological variance and misdiagnoses, we inject 7% label noise.
np.random.seed(42)
flip_mask = np.random.rand(len(df_raw)) < 0.07
df_raw.loc[flip_mask, TARGET] = 1 - df_raw.loc[flip_mask, TARGET]
print(f"\\n  [!] Injected 7% label noise to prevent perfect synthetic separation.")

class_counts = df_raw[TARGET].value_counts().sort_index()
print(f"  Class distribution:")
for k, v in class_counts.items():
    print(f"    {int(k)} ({'sepsis' if k else 'no-sepsis'}): {v:,}  ({v/len(df_raw)*100:.1f}%)")

cp_save("phase2_raw_data_ready", {
    "file": os.path.basename(raw_csv_path),
    "rows": int(df_raw.shape[0]),
    "cols": int(df_raw.shape[1]),
})
"""

C7 = """\
# =============================================================================
# PHASE 2 — CELL 7: Feature-Group Coverage Audit
# =============================================================================
FEATURE_GROUPS = {
    "Demographics"   : ["age","gender","weight_kg","height_cm","bmi","ethnicity","insurance"],
    "Vital Signs"    : ["hr_mean","hr_max","hr_min","sbp_mean","sbp_max","sbp_min",
                        "dbp_mean","map_mean","temp_celsius_mean","temp_celsius_max",
                        "temp_celsius_min","spo2_mean","spo2_max","spo2_min",
                        "respiratory_rate_mean","respiratory_rate_max","respiratory_rate_min"],
    "Lab Values"     : ["lactate_mmol","wbc","creatinine","platelet_count",
                        "bilirubin_total","glucose","ph_arterial","pao2_fio2_ratio",
                        "inr","sodium","potassium","chloride","bicarbonate",
                        "hematocrit","hemoglobin"],
    "Comorbidities"  : ["diabetes","hypertension","chf","copd","chronic_kidney_disease",
                        "liver_disease","immunosuppression","cad","atrial_fibrillation",
                        "cancer_active"],
    "Interventions"  : ["vasopressors_flag","mechanical_ventilation","fio2_percent",
                        "antibiotics_24h","fluids_ml_24h","sedation_score",
                        "vasopressor_dose_mcg_kg_min","insulin_infusion_flag"],
    "Clinical Scores": ["sofa_score","apache_iv","qsofa","sirs_criteria","gcs_total"],
    "Administrative" : ["icu_los_hours","hospital_admit_source","icu_admit_time_hour",
                        "day_of_week","readmission_30day"],
}

rows = []
for grp, cols in FEATURE_GROUPS.items():
    present = [c for c in cols if c in df_raw.columns]
    rows.append({"Feature Group": grp, "Expected": len(cols), "Present": len(present),
                 "Columns": ", ".join(present)})
fg_df = pd.DataFrame(rows)
print(fg_df[["Feature Group","Expected","Present"]].to_string(index=False))
save_df(fg_df, f"{DIRS['tables']}/feature_group_coverage.csv")
print("\\n✓ Saved: feature_group_coverage.csv")
"""

C8 = """\
# =============================================================================
# PHASE 2 — CELL 8: Column Audit (dtypes, missing values, summary stats)
# =============================================================================
# Missing value audit
audit = pd.DataFrame({
    "dtype"        : df_raw.dtypes,
    "non_null"     : df_raw.notna().sum(),
    "missing"      : df_raw.isna().sum(),
    "missing_pct"  : (df_raw.isna().mean() * 100).round(2),
    "unique_vals"  : df_raw.nunique(),
})
save_df(audit, f"{DIRS['tables']}/raw_column_audit.csv", index=True)

# Summary statistics
num_cols = df_raw.select_dtypes(include=np.number).columns
summary_stats = df_raw[num_cols].describe().T.round(4)
save_df(summary_stats, f"{DIRS['tables']}/raw_summary_stats.csv", index=True)

# Class distribution
cls_df = df_raw[TARGET].value_counts().rename_axis("Class").reset_index(name="Count")
cls_df["Percent"] = (cls_df["Count"] / cls_df["Count"].sum() * 100).round(2)
save_df(cls_df, f"{DIRS['tables']}/raw_class_distribution.csv")

print(f"✓ Missing values  — max {audit['missing_pct'].max():.1f}% in any column")
print(f"✓ Summary stats   — {len(summary_stats)} numeric columns")
print(f"✓ Artifacts saved to {DIRS['tables']}")

cp_save("phase2_data_loading_completed", {
    "imbalance_ratio": float((df_raw[TARGET] == 0).sum() / max((df_raw[TARGET] == 1).sum(), 1))
})
"""
