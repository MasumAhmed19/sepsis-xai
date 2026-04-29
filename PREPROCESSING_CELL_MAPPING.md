# Sepsis XAI Preprocessing Pipeline - Cell Number Reference

## Complete Mapping of Preprocessing Steps

---

## **1. ✅ Removed Invalid Values and Outliers**
**Phase:** Phase 4 — Data Cleaning and Outlier Handling  
**Cell Number:** **CELL 15**  
**Notebook Cell ID:** `#VSC-fd26dd3a`  
**Lines:** 506-610

### What happens in this cell:
- **Gender harmonization** → standardizes male/female values
- **Weight unit conversion** → converts lbs to kg if weight > 150
- **BMI recalculation** → from height & weight
- **Temperature artifact removal** → clips impossible values (< 32°C or > 42°C)
- **Vital sign clipping** → HR [20-200], SBP [50-250], etc.
- **WBC text cleanup** → removes < and > symbols
- **SBP/DBP swap detection** → fixes reversed pressure readings
- **GCS paradox flagging** → detects documentation errors

### Key Function Used:
```python
VITAL_BOUNDS = {
    "hr_mean":([20,200],"bpm"),
    "sbp_mean":([50,250],"mmHg"),
    "temp_celsius_mean":([32,42],"C"),
    # ... etc
}
```

### Output Artifacts:
- `cleaned_data_phase4.csv` - cleaned dataset
- `cleaning_actions_log.csv` - log of all cleaning actions
- `outlier_summary.csv` - summary of outliers handled

---

## **2. ✅ Split Dataset into Train and Test Sets**
**Phase:** Phase 6 — Preprocessing: Split → Impute → Scale → Encode  
**Cell Number:** **CELL 18** (Part 1)  
**Notebook Cell ID:** `#VSC-fad739b2`  
**Lines:** 741-796

### What happens in this cell (Step 6.2):
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
```

### Key Features:
- **80/20 split** — 80% training, 20% testing
- **Stratified split** — maintains ~15% sepsis ratio in both train & test
- **Random state = 42** — ensures reproducibility

### Output:
```
Train: 4000 samples | Sepsis rate: ~15%
Test : 1000 samples | Sepsis rate: ~15%
```

---

## **3. ✅ Fixed Missing Values Using Imputation**
**Phase:** Phase 6 — Preprocessing (Part 2 of Cell 18)  
**Cell Number:** **CELL 18**  
**Notebook Cell ID:** `#VSC-fad739b2`  
**Lines:** 741-796

### What happens (Step 6.4 - Building Pipelines):
```python
num_pipeline = Pipeline([
    ("imputer", IterativeImputer(max_iter=10, random_state=42,
                                  initial_strategy="median")),
    ("scaler",  StandardScaler()),
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
```

### Imputation Methods:
- **Numerical Features:** `IterativeImputer` (KNN-based, multivariate)
  - Max iterations: 10
  - Initial strategy: median
  - Preserves statistical relationships between features

- **Categorical Features:** `SimpleImputer` with constant strategy
  - Fill value: "Unknown"

### Critical: Fit on TRAIN only (Step 6.5)
```python
X_train_pp = preprocessor.fit_transform(X_train)  # FIT on train
X_test_pp  = preprocessor.transform(X_test)       # APPLY to test
```

**Why?** Prevents data leakage — test statistics don't influence training

---

## **4. ✅ Standardized Numerical Values**
**Phase:** Phase 6 — Preprocessing (Part 3 of Cell 18)  
**Cell Number:** **CELL 18**  
**Notebook Cell ID:** `#VSC-fad739b2`  
**Lines:** 741-796

### What happens (Step 6.4 - Scaling):
```python
("scaler", StandardScaler())
```

### Standardization Details:
- **Formula:** `z = (x - mean) / std`
- **Effect:** Converts all numerical features to mean=0, std=1
- **Applied to:** All 85+ numerical features (vitals, labs, demographics)
- **Not applied to:** Categorical features (handled separately)

### Why Standardization Matters:
- Tree-based models (RF, XGBoost) don't need it, but doesn't hurt
- Distance-based algorithms benefit significantly
- Ensures features on different scales (HR: 0-200, lactate: 0-10) are comparable

---

## **5. ✅ Encoded Categorical Data**
**Phase:** Phase 6 — Preprocessing (Part 4 of Cell 18)  
**Cell Number:** **CELL 18**  
**Notebook Cell ID:** `#VSC-fad739b2`  
**Lines:** 741-796

### What happens (Step 6.4 - Categorical Encoding):
```python
("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
```

### Encoding Method: One-Hot Encoding
**Example:**
```
Original: gender = ['M', 'F', 'M', 'F']
Encoded:
  gender_M = [1, 0, 1, 0]
  gender_F = [0, 1, 0, 1]

Original: bmi_category = ['Normal', 'Obese1', 'Overweight', 'Normal']
Encoded:
  bmi_Normal      = [1, 0, 0, 1]
  bmi_Obese1      = [0, 1, 0, 0]
  bmi_Overweight  = [0, 0, 1, 0]
```

### Categorical Features Encoded:
- Gender (M/F)
- BMI category (Underweight, Normal, Overweight, Obese1, Obese2)
- Age group (<40, 40-60, 60-75, 75+)
- Any other categorical columns

### Result:
```
Before encoding: ~30 categorical columns
After encoding:  ~80 binary one-hot columns
Total features:  numerical (85) + categorical_ohe (80) = ~165 features
```

### Key Parameters:
- `handle_unknown="ignore"` — handles unknown categories in test set
- `sparse_output=False` — returns dense array (not sparse matrix)

---

## **6. ✅ Applied SMOTE on Training Data Only**
**Phase:** Phase 7 — Class Imbalance Handling (SMOTE)  
**Cell Number:** **CELL 20**  
**Notebook Cell ID:** `#VSC-019751f3`  
**Lines:** 841-906

### What happens:
```python
from imblearn.over_sampling import SMOTE

k_neighbors = min(5, minority_count - 1)
smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
X_train_smote, y_train_smote = smote.fit_resample(X_train_pp, y_train)
```

### SMOTE Details:

**Before SMOTE (Training Data):**
```
Class 0 (No Sepsis): 3,400 samples (~85%)
Class 1 (Sepsis):      600 samples (~15%)
Total: 4,000 samples
```

**After SMOTE (Training Data):**
```
Class 0 (No Sepsis): 3,400 samples (~50%)
Class 1 (Sepsis):    3,400 samples (~50%)  ← SYNTHETICALLY GENERATED
Total: 6,800 samples
```

### How SMOTE Works:
1. Find K=5 nearest neighbors of each minority sample
2. Generate synthetic samples between minority + neighbors (random interpolation)
3. Oversample until class balance achieved

**Example Synthetic Sample:**
```
Real sepsis patient:    [Age=65, HR=110, BP=85, Lactate=4.2]
Neighbor patient:       [Age=63, HR=115, BP=82, Lactate=4.5]
Synthetic patient:      [Age=64.2, HR=112.1, BP=83.8, Lactate=4.35]
                        (interpolated)
```

### Critical: SMOTE Applied ONLY on Train

**✅ CORRECT (Your Approach):**
```
1. Split data → 80% train, 20% test
2. Train data: Apply SMOTE → 6,800 balanced samples
3. Test data: LEFT UNCHANGED → 1,000 real imbalanced samples
4. Train models on balanced train, evaluate on real test
```

**❌ WRONG (Common Mistake):**
```
1. Apply SMOTE on entire dataset → creates synthetic on test data
2. Then split → train/test contaminated
3. Test statistics influence training (data leakage!)
```

### Output Artifacts:
- `train_smote.npz` — compressed X_train_smote and y_train_smote
- `smote_class_distribution.csv` — before/after counts
- `smote_distribution.png` — visualization of class balance

### Benefits:
- ✅ Prevents model bias toward majority class
- ✅ Improves minority class recall (catches sepsis cases)
- ✅ Better F1-score and AUROC
- ✅ No data leakage (SMOTE only on train)

---

## 📊 **FULL PREPROCESSING PIPELINE SEQUENCE**

```
CELL 1-3: Setup & utilities
    ↓
CELL 4-14: Data loading & EDA
    ↓
CELL 15: ✅ OUTLIER REMOVAL & DATA CLEANING (Phase 4)
         └─ cleaned_data_phase4.csv
    ↓
CELL 16: ✅ FEATURE ENGINEERING (Phase 5)
         └─ temporal_features.csv (~124 features)
    ↓
CELL 17: Build feature matrix (drop leaky columns)
    ↓
CELL 18: ✅ SPLIT, IMPUTE, SCALE, ENCODE (Phase 6)
         ├─ ✅ Step 6.2: TRAIN/TEST SPLIT (80/20, stratified)
         ├─ ✅ Step 6.4: IMPUTATION (IterativeImputer for numerics)
         ├─ ✅ Step 6.4: STANDARDIZATION (StandardScaler for numerics)
         ├─ ✅ Step 6.4: ENCODING (OneHotEncoder for categoricals)
         └─ X_train_preprocessed.csv, X_test_preprocessed.csv
    ↓
CELL 19: Save preprocessing artifacts
         └─ preprocessor.joblib (for production use)
    ↓
CELL 20: ✅ APPLY SMOTE (Phase 7 - Train only!)
         ├─ X_train_smote (balanced 6,800 samples)
         ├─ y_train_smote (balanced labels)
         └─ Test set untouched (1,000 real imbalanced samples)
    ↓
CELL 21+: Model training on SMOTE-balanced data
```

---

## 🎯 **QUICK REFERENCE TABLE**

| Step | Cell # | Operation | Key Function | Input | Output |
|------|--------|-----------|--------------|-------|--------|
| 1 | 15 | Outlier Removal | Data clipping, harmonization | cleaned_data_phase4.csv | `df_clean` |
| 2 | 18 | Train/Test Split | `train_test_split(stratify=y)` | feature matrix | X_train, X_test, y_train, y_test |
| 3 | 18 | Imputation | `IterativeImputer()` | train/test with NaN | imputed values |
| 4 | 18 | Standardization | `StandardScaler()` | raw numerics | z-scored features |
| 5 | 18 | Encoding | `OneHotEncoder()` | categorical values | binary one-hot columns |
| 6 | 20 | SMOTE (train only) | `SMOTE().fit_resample()` | X_train (4000→6800), y_train | X_train_smote, y_train_smote |

---

## 📍 **HOW TO FIND THESE IN THE NOTEBOOK**

Open `Sepsis_XAI_e2e.ipynb` and:

```
Press Ctrl+F (or Cmd+F on Mac) and search for:

1. "PHASE 4" → Cell 15 (outlier removal)
2. "PHASE 6 — CELL 18" → Cell 18 (split, impute, scale, encode)
3. "PHASE 7" → Cell 20 (SMOTE)
```

---

## ⚠️ **KEY BEST PRACTICES DEMONSTRATED**

✅ **Data Leakage Prevention:**
- Split BEFORE preprocessing
- Fit imputer/scaler on train only
- Apply to test separately

✅ **Stratified Split:**
- Maintains class ratio in train & test
- Critical for imbalanced data

✅ **SMOTE on Train Only:**
- Test set remains real & imbalanced
- Represents true deployment scenario

✅ **Comprehensive Cleaning:**
- Unit harmonization, artifact removal
- Outlier clipping to physiological bounds
- Documentation of all actions

✅ **Feature Engineering:**
- Temporal features (ranges, variability)
- Clinical thresholds (shock flags, lactate elevation)
- Interaction terms (shock index, etc.)

---

Generated: April 29, 2026
