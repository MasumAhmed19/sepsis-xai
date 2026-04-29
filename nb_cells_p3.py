
# Phase 5-6-7 cells content

# ─── Phase 5 ──────────────────────────────────────────────────────────────────

C16_MD = ["## Phase 5 — Temporal & Clinical Feature Engineering\n"]

C16 = """\
# =============================================================================
# PHASE 5 — CELL 16: Temporal & Clinical Feature Engineering
# =============================================================================
if not cp_done("phase5_feature_engineering_completed"):
    df_feat = df_clean.copy()
    new_feats = []

    def safe_add(name, series):
        df_feat[name] = series
        new_feats.append(name)

    print("[5.1] Temporal range / variability features...")
    pairs = [("hr","hr_max","hr_min"),
             ("sbp","sbp_max","sbp_min"),
             ("temp_celsius","temp_celsius_max","temp_celsius_min"),
             ("spo2","spo2_max","spo2_min"),
             ("resp_rate","respiratory_rate_max","respiratory_rate_min")]
    for name, hi, lo in pairs:
        if {hi, lo}.issubset(df_feat.columns):
            safe_add(f"{name}_range", df_feat[hi] - df_feat[lo])

    print("[5.2] Clinical threshold flags (Sepsis-3 criteria)...")
    if "sbp_mean"          in df_feat.columns: safe_add("sbp_shock_flag",    (df_feat["sbp_mean"] < 90).astype(int))
    if "map_mean"          in df_feat.columns: safe_add("map_shock_flag",    (df_feat["map_mean"] < 65).astype(int))
    if "lactate_mmol"      in df_feat.columns: safe_add("lactate_elevated",  (df_feat["lactate_mmol"] > 2.0).astype(int))
    if "wbc"               in df_feat.columns: safe_add("wbc_abnormal",      ((df_feat["wbc"] < 4) | (df_feat["wbc"] > 12)).astype(int))
    if "temp_celsius_mean" in df_feat.columns: safe_add("temp_extreme",      ((df_feat["temp_celsius_mean"] < 36) | (df_feat["temp_celsius_mean"] > 38)).astype(int))
    if "gcs_total"         in df_feat.columns: safe_add("gcs_low_flag",      (df_feat["gcs_total"] < 13).astype(int))

    print("[5.3] Interaction & composite features...")
    if {"hr_mean","sbp_mean"}.issubset(df_feat.columns):
        safe_add("shock_index", df_feat["hr_mean"] / df_feat["sbp_mean"].replace(0, np.nan))
    if {"sbp_mean","dbp_mean"}.issubset(df_feat.columns):
        safe_add("pulse_pressure", df_feat["sbp_mean"] - df_feat["dbp_mean"])
        safe_add("map_recalc",    (2*df_feat["dbp_mean"] + df_feat["sbp_mean"]) / 3)
    if {"lactate_mmol","map_mean"}.issubset(df_feat.columns):
        safe_add("lactate_map_interaction", df_feat["lactate_mmol"] / df_feat["map_mean"].replace(0, np.nan))
    if {"age","creatinine"}.issubset(df_feat.columns):
        safe_add("renal_risk",   df_feat["age"] + 5 * df_feat["creatinine"].fillna(0))
    if {"wbc","temp_celsius_mean"}.issubset(df_feat.columns):
        safe_add("inflammation_score", df_feat["wbc"] * df_feat["temp_celsius_mean"])
    if {"spo2_mean","respiratory_rate_mean"}.issubset(df_feat.columns):
        safe_add("spo2_rr_ratio", df_feat["spo2_mean"] / df_feat["respiratory_rate_mean"].replace(0, np.nan))

    print("[5.4] Burden / complexity features...")
    lab_cols = [c for c in ["lactate_mmol","wbc","creatinine","platelet_count",
                              "bilirubin_total","glucose","ph_arterial"] if c in df_feat.columns]
    if lab_cols:
        safe_add("missing_lab_count", df_feat[lab_cols].isna().sum(axis=1))
    comorbidity_cols = [c for c in ["diabetes","hypertension","chf","copd",
                                     "chronic_kidney_disease","liver_disease",
                                     "immunosuppression","cad"] if c in df_feat.columns]
    if comorbidity_cols:
        safe_add("comorbidity_burden", df_feat[comorbidity_cols].fillna(0).sum(axis=1))

    print("[5.5] Stratification helpers (BMI category, age group)...")
    if "bmi" in df_feat.columns:
        df_feat["bmi_category"] = pd.cut(
            df_feat["bmi"], bins=[0,18.5,25,30,35,np.inf],
            labels=["Underweight","Normal","Overweight","Obese1","Obese2"])
    if "age" in df_feat.columns:
        df_feat["age_group"] = pd.cut(
            df_feat["age"], bins=[0,40,60,75,np.inf],
            labels=["<40","40-60","60-75","75+"])

    # Preview correlations
    num_new = [f for f in new_feats if df_feat[f].dtype in [np.float64, np.int64, float, int]]
    if num_new and TARGET in df_feat.columns:
        corrs = df_feat[num_new + [TARGET]].corr()[TARGET].drop(TARGET).abs().sort_values(ascending=False)
        save_df(corrs.reset_index().rename(columns={"index":"Feature", TARGET:"Abs_Corr"}),
                f"{DIRS['results_fe']}/engineered_feature_correlations.csv")

        fig, ax = plt.subplots(figsize=(10, 6))
        corrs.head(15).plot.barh(ax=ax, color="#3498DB")
        ax.set_xlabel("Abs Correlation with sepsis_label")
        ax.set_title("Top 15 Engineered Feature Correlations with Target", fontweight="bold")
        plt.tight_layout()
        save_fig(fig, f"{DIRS['results_fe']}/temporal_features_importance_preview.png")

    save_df(df_feat, f"{DIRS['data_preprocessed']}/temporal_features.csv")
    with open(f"{DIRS['results_fe']}/feature_list.txt","w") as f:
        f.write("\\n".join(df_feat.columns.tolist()))

    cp_save("phase5_feature_engineering_completed", {"n_features_created": len(new_feats)})
    print(f"\\n✓ PHASE 5 COMPLETE — {len(new_feats)} new features created, total cols = {df_feat.shape[1]}")
else:
    df_feat = pd.read_csv(f"{DIRS['data_preprocessed']}/temporal_features.csv", low_memory=False)
    print("✓ Phase 5 already done – loaded temporal_features.csv")
"""

# ─── Phase 6 ──────────────────────────────────────────────────────────────────

C17_MD = ["## Phase 6 — Preprocessing: Split → Impute → Scale → Encode\n"]

C17 = """\
# =============================================================================
# PHASE 6 — CELL 17: Build Feature Matrix (Drop Leaky & ID Columns)
# =============================================================================
import joblib

print("=" * 70)
print("PHASE 6: PREPROCESSING (SPLIT, IMPUTATION, ENCODING)")
print("=" * 70)

# ── 6.1 Prepare feature matrix ────────────────────────────────────────────────
# Critical: drop target + all post-diagnosis leaky scores + identifiers
drop_from_features = [TARGET] + [c for c in DROP_COLS if c in df_feat.columns]
print(f"[6.1] Dropping {len(drop_from_features)} non-feature columns...")

feature_df = df_feat.drop(columns=drop_from_features, errors="ignore")

# Also remove any bool or object columns that are pure NaN
feature_df = feature_df[[c for c in feature_df.columns
                          if feature_df[c].notna().sum() > 0]]

X = feature_df.copy()
y = df_feat[TARGET].astype(int).values

print(f"  Feature matrix X : {X.shape}")
print(f"  Target vector  y : {y.shape}  |  Sepsis rate: {y.mean():.3f}")
print(f"  NOTE: Dropped leaky cols: sofa_score, apache_iv, qsofa, sirs_criteria")
"""

C18 = """\
# =============================================================================
# PHASE 6 — CELL 18: Train/Test Split & Preprocessing Pipeline
# =============================================================================
print("\\n[6.2] Stratified Train/Test Split (80/20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

print(f"  Train: {X_train.shape}  |  Sepsis rate: {y_train.mean():.3f}")
print(f"  Test : {X_test.shape}  |  Sepsis rate: {y_test.mean():.3f}")

# ── 6.3 Identify column types ─────────────────────────────────────────────────
numerical_cols   = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
print(f"\\n[6.3] Numerical features  : {len(numerical_cols)}")
print(f"      Categorical features : {len(categorical_cols)}")

# ── 6.4 Build Pipelines ───────────────────────────────────────────────────────
print("\\n[6.4] Building ColumnTransformer pipeline...")
num_pipeline = Pipeline([
    ("imputer", IterativeImputer(max_iter=10, random_state=RANDOM_STATE,
                                  initial_strategy="median")),
    ("scaler",  StandardScaler()),
])
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_pipeline,  numerical_cols),
        ("cat", cat_pipeline,  categorical_cols),
    ],
    remainder="drop",
)

# ── 6.5 Fit on TRAIN only → transform both ───────────────────────────────────
print("\\n[6.5] Fitting preprocessor on TRAIN only (data leakage prevention)...")
X_train_pp = preprocessor.fit_transform(X_train)
X_test_pp  = preprocessor.transform(X_test)

# Reconstruct feature names
if categorical_cols:
    ohe_names = preprocessor.named_transformers_["cat"]["onehot"].get_feature_names_out(categorical_cols).tolist()
else:
    ohe_names = []
feature_names_pp = numerical_cols + ohe_names

X_train_pp_df = pd.DataFrame(X_train_pp, columns=feature_names_pp)
X_test_pp_df  = pd.DataFrame(X_test_pp,  columns=feature_names_pp)
print(f"  Preprocessed shapes → Train: {X_train_pp_df.shape}  |  Test: {X_test_pp_df.shape}")

# Verify no NaN
assert X_train_pp_df.isna().sum().sum() == 0, "NaN found in train after preprocessing!"
assert X_test_pp_df.isna().sum().sum()  == 0, "NaN found in test after preprocessing!"
print("  ✓ Zero NaN values after preprocessing")
"""

C19 = """\
# =============================================================================
# PHASE 6 — CELL 19: Save Preprocessing Artifacts
# =============================================================================
print("\\n[6.6] Saving Phase 6 artifacts...")
save_df(X_train_pp_df, f"{DIRS['data_preprocessed']}/X_train_preprocessed.csv")
save_df(X_test_pp_df,  f"{DIRS['data_preprocessed']}/X_test_preprocessed.csv")

phase6_payload = {
    "X_train_pp"   : X_train_pp_df,
    "X_test_pp"    : X_test_pp_df,
    "y_train"      : y_train,
    "y_test"       : y_test,
    "feature_names": feature_names_pp,
    "preprocessor" : preprocessor,
}
joblib.dump(phase6_payload, f"{DIRS['data_preprocessed']}/train_test_split.pkl")
joblib.dump(preprocessor,   f"{DIRS['models']}/preprocessor.joblib")

manifest = pd.DataFrame({
    "Feature": feature_names_pp,
    "Type"   : ["numerical"] * len(numerical_cols) + ["categorical_ohe"] * len(ohe_names),
})
save_df(manifest, f"{DIRS['results_preprocessing']}/model_feature_manifest.csv")

print(f"  ✓ train_test_split.pkl     ({X_train_pp_df.shape[0]:,} train rows)")
print(f"  ✓ X_train/X_test CSVs")
print(f"  ✓ preprocessor.joblib")
print(f"  ✓ model_feature_manifest.csv ({len(feature_names_pp)} features)")

cp_save("phase6_preprocessing_completed", {
    "n_train"                  : int(X_train_pp_df.shape[0]),
    "n_test"                   : int(X_test_pp_df.shape[0]),
    "n_features_after_preprocessing": int(len(feature_names_pp)),
})
print("\\n✓ PHASE 6 COMPLETE")
"""

# ─── Phase 7 ──────────────────────────────────────────────────────────────────

C20_MD = ["## Phase 7 — Class Imbalance Handling (SMOTE)\n"]

C20 = """\
# =============================================================================
# PHASE 7 — CELL 20: Apply SMOTE on Training Data Only
# =============================================================================
print("=" * 70)
print("PHASE 7: CLASS IMBALANCE HANDLING (SMOTE)")
print("=" * 70)

class_counts = pd.Series(y_train).value_counts().sort_index()
print(f"\\n[7.1] Pre-SMOTE training class distribution:")
for k, v in class_counts.items():
    print(f"  Class {k}: {v:,}  ({v/len(y_train)*100:.1f}%)")

minority_count = int(class_counts.min())
if minority_count < 2:
    raise ValueError(f"Minority class has only {minority_count} samples — cannot apply SMOTE")

k_neighbors = min(5, minority_count - 1)
print(f"\\n[7.2] Applying SMOTE (k_neighbors={k_neighbors})...")
smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=k_neighbors)
X_train_smote, y_train_smote = smote.fit_resample(X_train_pp, y_train)

post_counts = pd.Series(y_train_smote).value_counts().sort_index()
print(f"\\n[7.3] Post-SMOTE training distribution:")
for k, v in post_counts.items():
    print(f"  Class {k}: {v:,}  ({v/len(y_train_smote)*100:.1f}%)")
print(f"  Total training samples: {len(y_train_smote):,}")

np.savez_compressed(
    f"{DIRS['data_preprocessed']}/train_smote.npz",
    X_train_smote=X_train_smote,
    y_train_smote=y_train_smote,
    feature_names=np.array(feature_names_pp),
)

smote_df = pd.DataFrame({
    "Class": ["No Sepsis","Sepsis","No Sepsis (after)","Sepsis (after)"],
    "Count": [class_counts[0], class_counts[1], post_counts[0], post_counts[1]],
    "Stage": ["Before","Before","After SMOTE","After SMOTE"],
})
save_df(smote_df, f"{DIRS['results_imbalance']}/smote_class_distribution.csv")

fig, ax = plt.subplots(figsize=(9, 5))
x    = np.arange(2)
w    = 0.35
b1 = ax.bar(x - w/2, [class_counts[0], class_counts[1]],  w, label="Before SMOTE", color=["#2ECC71","#E74C3C"], alpha=0.7)
b2 = ax.bar(x + w/2, [post_counts[0],  post_counts[1]],   w, label="After SMOTE",  color=["#27AE60","#C0392B"])
ax.set_xticks(x)
ax.set_xticklabels(["No Sepsis","Sepsis"])
ax.set_ylabel("Sample Count")
ax.set_title("Figure — SMOTE: Class Distribution Before vs After", fontweight="bold")
ax.legend()
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
save_fig(fig, f"{DIRS['results_imbalance']}/smote_distribution.png")

cp_save("phase7_class_imbalance_completed", {
    "k_neighbors"       : k_neighbors,
    "train_rows_before" : int(len(y_train)),
    "train_rows_after"  : int(len(y_train_smote)),
})
print("\\n✓ PHASE 7 COMPLETE")
print(f"  SMOTE data saved → train_smote.npz")
print(f"  Test set UNTOUCHED: {X_test_pp.shape[0]:,} rows")
"""
