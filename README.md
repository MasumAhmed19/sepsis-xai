# Temporal Sepsis XAI (Explainable AI) Pipeline

## Project Overview

This Jupyter notebook implements a **machine learning pipeline for sepsis prediction and interpretability**. The workflow follows a rigorous, clinically-informed approach to build models that can explain their predictions—critical for healthcare applications.

**Target Application:** Sepsis detection in ICU patients using temporal vital signs, laboratory values, and clinical interventions.

**Key Deliverables:**
- Publication-ready figures and tables
- Preprocessed, balanced training data (SMOTE)
- Interpretable feature importance artifacts (SHAP, LIME)
- Ablation studies and model comparisons

---

## Project Structure

### Directory Layout

```
Temporal_Sepsis_XAI/
├── data/
│   ├── raw/                    # Original CSV files (user-provided)
│   ├── preprocessed/           # Cleaned, engineered data
│   └── temporal/               # Temporal features (reserved)
├── models/                     # Serialized preprocessing pipelines, trained models
├── results/
│   ├── eda/                    # Exploratory Data Analysis figures
│   ├── preprocessing/          # Cleaning logs, imputation summaries
│   ├── feature_engineering/    # Feature importance, correlation plots
│   ├── imbalance/             # Class distribution before/after SMOTE
│   ├── shap/                  # SHAP explainability artifacts
│   ├── lime/                  # LIME explainability artifacts
│   ├── comparison/            # Model comparison metrics
│   ├── ablation/              # Ablation study results
│   ├── figures/               # Publication-ready figures (high-DPI)
│   └── tables/                # CSV/LaTeX-formatted tables
└── checkpoints/               # Status.json tracking phase completion

```

### Configuration Constants

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `RANDOM_STATE` | 42 | Reproducibility across runs |
| `TEST_SIZE` | 0.20 | 80% train / 20% test split |
| `TARGET` | `sepsis_label` | Prediction target (binary: 0/1) |
| `DROP_COLS` | Patient IDs (subject_id, hadm_id, etc.) | Remove PHI and row identifiers |

---

## Notebook Phases Breakdown

### **Phase 1: Basic Setup** (Cells 1-5)
**Objective:** Initialize environment, install dependencies, define utility functions

**Key Tasks:**
- Import base libraries: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
- Detect Colab vs. local environment
- Create directory structure for outputs
- Install specialized packages: `shap==0.45.1`, `lime==0.2.0.1`, `tsfresh==0.20.2`, `lightgbm`, `catboost`

**Output Artifacts:**
- Directory structure created
- `checkpoints/status.json` initialized for phase tracking

**Key Functions:**
- `cp_load()`, `cp_save()`, `cp_done()`: Checkpoint utilities for resumable workflows
- `save_fig()`, `save_df()`: Standardized export functions for publication-ready outputs

---

### **Phase 2: Data Loading and Initial Audit** (Cells 6-9)
**Objective:** Validate raw data, document baseline statistics, assess data quality

**Key Tasks:**
1. Load first CSV from `data/raw/`
2. Verify target column (`sepsis_label`) exists
3. Generate baseline audit tables:
   - Column dtypes and missing value counts
   - Summary statistics (mean, std, percentiles)
   - Class distribution (target variable balance)
4. Organize features into clinical groups:
   - Demographics (age, gender, weight, BMI)
   - Vital signs (HR, BP, temperature, SpO₂, respiratory rate)
   - Laboratory values (lactate, WBC, creatinine, etc.)
   - Comorbidities and interventions
   - Clinical scores (SOFA, APACHE IV, qSOFA)

**Output Artifacts:**
- `tables/raw_column_audit.csv`: Column metadata
- `tables/raw_summary_stats.csv`: Numeric summaries
- `tables/raw_class_distribution.csv`: Target variable balance
- `tables/feature_group_coverage.csv`: Feature categories and counts

**Checkpoint:** `phase2_raw_data_ready`

---

### **Phase 3: Exploratory Data Analysis (EDA)** (Cells 10-20)
**Objective:** Generate publication-ready visualizations and correlation analyses

**Figures Generated:**

| Figure | File | Purpose |
|--------|------|---------|
| Figure 01 | `01_missing_values_heatmap.png` | Missing data by column (% bars) |
| Figure 02 | `02_class_distribution.png` | Target class balance (counts & pie) |
| Figure 03 | `03_vital_signs_distributions.png` | Vital signs by sepsis label (histograms) |
| Figure 04 | `04_lab_values_boxplots.png` | Lab values by sepsis label (boxplots) |
| Figure 05 | `05_correlation_heatmap.png` | Top 20 features correlation matrix |
| Figure 06 | `06_sepsis_vs_nonsepsis_comparison.png` | Mean difference (sepsis - non-sepsis) |
| Figure 07 | `07_age_hour_patterns.png` | Age distribution & admission hour trends |

**Tables Generated:**
- `tables/missing_values_overview_top.csv`
- `tables/top20_correlation_with_target.csv`
- `tables/summary_statistics_table.csv` (+ `.tex` for LaTeX)
- `tables/sepsis_vs_nonsepsis_means.csv`

**Checkpoint:** `phase3_eda_completed`

---

### **Phase 4: Data Cleaning and Outlier Handling** (Cells 21-23)
**Objective:** Fix data quality issues and enforce clinical plausibility ranges

**Cleaning Actions Logged:**

| Issue | Action | Clinical Rationale |
|-------|--------|-------------------|
| Gender harmonization | Map variants (male/Male/m) → M, (female/F) → F | Standardize categorical |
| Weight (lbs → kg) | Values > 150 kg assumed in lbs, converted ÷2.205 | Catch data entry errors |
| BMI recomputation | Recalculate from height_cm & weight_kg | Ensure consistency |
| Temperature artifacts | Set implausible values (< 32°C or > 42°C) to NaN | Remove instrumental errors |
| Systolic/diastolic swap | Fix reversed SBP/DBP pairs | Clinical validity |
| Vital sign clipping | Enforce ranges: HR [20-200], SBP [50-250], etc. | Physiological bounds |
| WBC text cleanup | Remove leading `<, >, spaces` and convert to numeric | Handle text-encoded values |
| GCS paradox flag | Create `gcs_documentation_error` when GCS=15 but sedated | Data quality indicator |

**Output Artifacts:**
- `results_preprocessing/cleaning_actions_log.csv`: Action-by-action log
- `results_preprocessing/outlier_summary.csv`: Before/after outlier counts
- `data_preprocessed/cleaned_data_phase4.csv`: Cleaned dataset

**Checkpoint:** `phase4_cleaning_completed`

---

### **Phase 5: Temporal and Clinical Feature Engineering** (Cells 24-26)
**Objective:** Create derived features capturing trends, variability, and clinical thresholds

**Feature Categories Created:**

#### 1. **Temporal Range/Variability**
```
hr_range = hr_max - hr_min
sbp_range = sbp_max - sbp_min
temp_range = temp_celsius_max - temp_celsius_min
spo2_range = spo2_max - spo2_min
resp_rate_range = respiratory_rate_max - respiratory_rate_min
```

#### 2. **Clinical Threshold Flags**
```
sbp_shock_flag = (sbp_mean < 90)                    # Hypotensive shock
map_shock_flag = (map_mean < 65)                    # Inadequate perfusion
lactate_elevated = (lactate_mmol > 2.0)             # Lactate threshold
wbc_abnormal = (wbc < 4) | (wbc > 12)              # Leukopenia/leukocytosis
temp_extreme = (temp < 36) | (temp > 38)           # Fever/hypothermia
gcs_low_flag = (gcs_total < 13)                     # Altered mental status
```

#### 3. **Interaction & Composite Features**
```
shock_index = hr_mean / sbp_mean                    # Circulatory compromise
pulse_pressure = sbp_mean - dbp_mean                # Arterial stiffness
map_recalc = (2*dbp_mean + sbp_mean) / 3           # Estimated mean arterial pressure
lactate_map_interaction = lactate / map              # Perfusion deficit severity
renal_risk = age + 5*creatinine                      # Acute kidney injury proxy
inflammation_score = wbc * temp_celsius_mean        # SIRS proxy
spo2_rr_ratio = spo2_mean / respiratory_rate        # Oxygenation efficiency
```

#### 4. **Burden/Complexity Features**
```
missing_lab_count = count of NaN in lab values      # Data availability
comorbidity_burden = sum of comorbidity flags       # Complexity index
```

#### 5. **Stratification Helpers**
```
bmi_category = ['Underweight', 'Normal', 'Overweight', 'Obese1', 'Obese2']
age_group = ['<40', '40-60', '60-75', '75+']
```

**Output Artifacts:**
- `results_feature_engineering/engineered_feature_correlations.csv`
- `results_feature_engineering/temporal_features_importance_preview.png`: Top correlations
- `results_feature_engineering/feature_list.txt`: All feature names
- `data_preprocessed/temporal_features.csv`: Full engineered dataset

**Checkpoint:** `phase5_feature_engineering_completed`

---

### **Phase 6: Preprocessing (Split, Imputation, Encoding)** (Cells 27-30)
**Objective:** Prepare data for machine learning with train-test split, missing value handling, and standardization

**Processing Pipeline:**

```
Raw Features
    ↓
[1] Train/Test Split (80/20, stratified on target)
    ↓
[2] Numerical Transformer
    ├─ Iterative Imputation (KNN-based, max_iter=10, median strategy)
    └─ StandardScaler (z-score normalization)
[3] Categorical Transformer
    ├─ Simple Imputation (fill_value="Unknown")
    └─ OneHotEncoder (handle_unknown="ignore")
    ↓
Preprocessed Features (Train & Test)
```

**Key Design Decisions:**
- **Fit preprocessing on train only** to prevent data leakage
- **Iterative imputation** for complex missing patterns
- **One-hot encoding** for low-cardinality categorical features

**Output Artifacts:**
- `data_preprocessed/X_train_preprocessed.csv`
- `data_preprocessed/X_test_preprocessed.csv`
- `data_preprocessed/preprocessed_data.csv` (full dataset transformed)
- `data_preprocessed/train_test_split.pkl` (cached split for reproducibility)
- `models/preprocessor.joblib` (fitted pipeline)
- `results_preprocessing/model_feature_manifest.csv` (feature dtype inventory)

**Statistics Logged:**
- Train set size, class balance, feature count
- Test set size, class balance, feature count
- Categorical and numerical feature counts

**Checkpoint:** `phase6_preprocessing_completed`

---

### **Phase 7: Handling Class Imbalance (SMOTE)** (Cells 31-32)
**Objective:** Oversample minority class (sepsis) to address class imbalance

**SMOTE Configuration:**
- **k-neighbors:** Adaptive (min(5, minority_count - 1))
- **Application:** Training data only; test remains untouched
- **Rationale:** Ensures unbiased evaluation metrics

**Output Artifacts:**
- `data_preprocessed/train_smote.npz`: Numpy archive with:
  - `X_train_smote`: Oversampled training features
  - `y_train_smote`: Corresponding labels
  - `feature_names`: Feature list for reference
- `results_imbalance/smote_class_distribution.csv`: Before/after counts
- `results_imbalance/smote_distribution.png`: Comparison bar chart

**Checkpoint:** `phase7_class_imbalance_completed`

---

## Data Flow & Key Dependencies

```
Raw CSV Input
    ↓
Phase 2: Load & Audit
    ↓
Phase 3: EDA (visualization only, no data modification)
    ├─→ Figures & Tables (Publication Artifacts)
    ↓
Phase 4: Cleaning & Outlier Handling
    ├─→ Cleaned Data Export
    ↓
Phase 5: Feature Engineering
    ├─→ Engineered Features Export
    ↓
Phase 6: Preprocessing
    ├─ Train/Test Split
    ├─ Fit Transformers (Imputation, Scaling, Encoding) on TRAIN
    ├─ Apply to Test
    ├─→ Preprocessed Train/Test/Full Exports
    ├─→ Serialized Preprocessor & Split Info
    ↓
Phase 7: SMOTE (Train Only)
    ├─→ Balanced Training Data (SMOTE)
    ├─→ Imbalance Summary
```

---

## Column Requirements

### Expected Raw CSV Columns

The notebook expects these columns (but gracefully handles missing ones):

**Demographics:**
- `subject_id`, `patient_id`, `hadm_id`, `stay_id` (will be dropped)
- `age`, `gender`, `weight_kg`, `height_cm`, `bmi`, `ethnicity`, `insurance`

**Vital Signs (hourly or daily means):**
- `hr_mean`, `hr_max`, `hr_min` (heart rate, bpm)
- `sbp_mean`, `sbp_max`, `sbp_min` (systolic BP, mmHg)
- `dbp_mean` (diastolic BP, mmHg)
- `map_mean` (mean arterial pressure, mmHg)
- `temp_celsius_mean`, `temp_celsius_max`, `temp_celsius_min`
- `spo2_mean`, `spo2_max`, `spo2_min` (pulse oximetry, %)
- `respiratory_rate_mean`, `respiratory_rate_max`, `respiratory_rate_min`

**Laboratory Values:**
- `lactate_mmol`, `wbc`, `creatinine`, `platelet_count`, `bilirubin_total`, `glucose`
- `ph_arterial`, `pao2_fio2_ratio`, `inr`
- `sodium`, `potassium`, `chloride`, `bicarbonate`
- `hematocrit`, `hemoglobin`

**Comorbidities (binary flags):**
- `diabetes`, `hypertension`, `chf`, `copd`, `chronic_kidney_disease`
- `liver_disease`, `immunosuppression`, `cad`, `atrial_fibrillation`, `cancer_active`

**Interventions (binary or dosage):**
- `vasopressors_flag`, `mechanical_ventilation`, `fio2_percent`
- `antibiotics_24h`, `fluids_ml_24h`, `sedation_score`
- `vasopressor_dose_mcg_kg_min`, `insulin_infusion_flag`

**Clinical Scores:**
- `sofa_score`, `apache_iv`, `qsofa`, `sirs_criteria`, `gcs_total`

**Administrative:**
- `icu_los_hours`, `hospital_admit_source`, `icu_admit_time_hour`
- `day_of_week`, `readmission_30day`

**Target (REQUIRED):**
- `sepsis_label` (binary: 0 = no sepsis, 1 = sepsis)

---

## Environment & Dependencies

### Python Version
- Python 3.8+

### Core Libraries
```
pandas >= 1.3
numpy == 1.26.4
scikit-learn >= 1.4.0
matplotlib (with seaborn >= 0.11)
```

### Specialized Libraries
```
shap == 0.45.1           # SHAP explainability
lime == 0.2.0.1          # LIME explanations
tsfresh == 0.20.2        # Temporal feature extraction
lightgbm == 4.3.0        # Gradient boosting
catboost == 1.2.5        # Categorical boosting
imbalanced-learn == 0.12.3  # SMOTE & imbalance handling
optuna == 3.6.1          # Hyperparameter optimization
xgboost                  # XGBoost models
plotly + kaleido         # Interactive plots + static export
joblib                   # Model serialization
```

### Installation
Run Cell 4 (pip install) to install all packages in one command.

---

## Usage Instructions

### Step 1: Prepare Data
1. Create `Temporal_Sepsis_XAI/data/raw/` directory
2. Place your CSV file there (e.g., `sepsis_cohort.csv`)
3. Ensure `sepsis_label` column is present and binary (0/1)

### Step 2: Run Notebook
Execute cells in order:
- **Phase 1:** Environment setup
- **Phase 2:** Load & validate data
- **Phase 3:** Generate EDA figures
- **Phase 4:** Clean data
- **Phase 5:** Engineer features
- **Phase 6:** Preprocess & split
- **Phase 7:** Apply SMOTE

### Step 3: Review Outputs
Check `results/` subdirectories:
- `eda/`: 7 publication-ready figures
- `tables/`: CSV & LaTeX-formatted tables
- `preprocessing/`: Cleaning logs & imputation summaries
- `imbalance/`: Class balance before/after SMOTE

### Step 4: Model Training (Phases 8+)
(Not included in current notebook—reserved for next phase)
- Use `data_preprocessed/train_smote.npz` as training data
- Use `data_preprocessed/X_test_preprocessed.csv` for evaluation
- Apply SHAP/LIME using saved features & models

---

## Checkpoint System

The notebook tracks completion via `checkpoints/status.json`:

```json
{
  "phase2_raw_data_ready": {
    "done": true,
    "ts": "2025-04-26T10:30:45",
    "info": {"file": "sepsis_cohort.csv", "rows": 50000, "cols": 95}
  },
  "phase3_eda_completed": {
    "done": true,
    "ts": "2025-04-26T10:35:12"
  },
  ...
}
```

**Purpose:** Resume interrupted workflows by skipping completed phases.

---

## Key Design Principles

### 1. **Reproducibility**
- Fixed random seed (42)
- Serialized preprocessor & train/test split
- Detailed logging of all transformations

### 2. **Data Leakage Prevention**
- Preprocessing fit on train only
- SMOTE applied to train only
- Test set remains untouched until final evaluation

### 3. **Clinical Rigor**
- Physiological range checks
- Artifact detection & flagging (e.g., GCS paradox)
- Comorbidity & intervention tracking
- Shock indicators & severity metrics

### 4. **Publication Quality**
- High-DPI figures (300 dpi)
- LaTeX-compatible tables
- Professional color palettes
- Comprehensive metadata logging

### 5. **Google Colab Compatibility**
- Auto-detect Colab environment
- Mount Google Drive for persistent storage
- Pip package install support

---

## Output Checklist

After running all phases, expect:

```
✓ 7 EDA figures (publication-ready PNG)
✓ 10+ summary tables (CSV & LaTeX)
✓ Cleaning audit log (actions & affected rows)
✓ Outlier summary (before/after counts)
✓ Feature engineering report (correlations & plots)
✓ Preprocessed train/test/full datasets (CSV)
✓ Serialized preprocessor (joblib)
✓ Train/test split cache (pickle)
✓ SMOTE-balanced training data (NPZ)
✓ Checkpoint status (JSON)
```

---

## Next Steps (Phases 8+)

Recommended future phases:

1. **Phase 8:** Train baseline models (Logistic Regression, LightGBM, XGBoost, CatBoost)
2. **Phase 9:** Hyperparameter optimization (Optuna)
3. **Phase 10:** SHAP explainability (force plots, summary plots, dependence)
4. **Phase 11:** LIME instance-level explanations
5. **Phase 12:** Ablation studies (remove features, observe impact)
6. **Phase 13:** Model comparison & clinical interpretation
7. **Phase 14:** Generate manuscript-ready tables & figures

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| CSV not found | Ensure file is in `Temporal_Sepsis_XAI/data/raw/` |
| Target column missing | Verify column name is exactly `sepsis_label` |
| SMOTE error | Check minority class has ≥2 samples |
| Out of memory | Process in batches or reduce data size |
| Missing dependencies | Re-run Cell 4 (`%pip install ...`) |

---

## Citation & References

**Clinical Context:**
- Sepsis-3 Consensus Definitions: [Singer et al., 2016, JAMA](https://jama.jamanetwork.com/articles/2187802)
- SOFA & qSOFA Scoring: [Vincent et al., 2016](https://ccforum.biomedcentral.com/articles/10.1186/s13054-016-1514-1)

**ML Methodology:**
- SMOTE: [Chawla et al., 2002, JMLR](https://dl.acm.org/doi/10.1613/jmlr.2002.16.1)
- SHAP: [Lundberg & Lee, 2017, NeurIPS](https://arxiv.org/abs/1705.07874)
- LIME: [Ribeiro et al., 2016, KDD](https://arxiv.org/abs/1602.04938)

---

## Author Notes

- **Version:** v2 (Sepsis_XAI)
- **Compatibility:** Google Colab + Local Jupyter
- **Framework:** Scikit-learn + XGBoost + SHAP
- **Target Audience:** Clinical ML researchers, healthcare data scientists

---

**Last Updated:** April 26, 2026
