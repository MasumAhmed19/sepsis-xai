import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings("ignore")

DIRS = {
    "data_preprocessed": "Temporal_Sepsis_XAI/data/preprocessed",
}
TARGET = "sepsis_label"
DROP_COLS = [
    "subject_id", "hadm_id", "stay_id", "patient_id",
    "sofa_score", "apache_iv", "qsofa", "sirs_criteria",
    "pao2_fio2_ratio",
    "sepsis_onset_time", "diagnosis_time", "label_time",
    "SepsisLabel", "is_sepsis",
    "antibiotics_24h", "fluids_ml_24h", "vasopressors_flag",
    "vasopressor_dose_mcg_kg_min", "mechanical_ventilation"
]

df_feat = pd.read_csv(f"{DIRS['data_preprocessed']}/temporal_features.csv", low_memory=False)
drop_from_features = [TARGET] + [c for c in DROP_COLS if c in df_feat.columns]
feature_df = df_feat.drop(columns=drop_from_features, errors="ignore")
feature_df = feature_df[[c for c in feature_df.columns if feature_df[c].notna().sum() > 0]]
X = feature_df.copy()
y = df_feat[TARGET].astype(int).values

for col in X.select_dtypes(include=['object']).columns:
    X[col] = X[col].astype('category')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=42, verbose=-1, n_jobs=-1)
lgb_model.fit(X_train, y_train)
y_prob = lgb_model.predict_proba(X_test)[:, 1]
print(f"AUROC original: {roc_auc_score(y_test, y_prob):.4f}")

# Try dropping the labs
X_train2 = X_train.drop(columns=['creatinine', 'lactate_mmol', 'ph_arterial', 'bicarbonate', 'lactate_map_interaction', 'lactate_elevated', 'renal_risk'], errors='ignore')
X_test2 = X_test.drop(columns=['creatinine', 'lactate_mmol', 'ph_arterial', 'bicarbonate', 'lactate_map_interaction', 'lactate_elevated', 'renal_risk'], errors='ignore')
lgb_model.fit(X_train2, y_train)
y_prob2 = lgb_model.predict_proba(X_test2)[:, 1]
print(f"AUROC without creatinine/lactate/ph: {roc_auc_score(y_test, y_prob2):.4f}")
