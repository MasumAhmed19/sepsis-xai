import pandas as pd
import numpy as np
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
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

lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=42, verbose=-1, n_jobs=-1)
lgb_model.fit(X, y)

imp = pd.DataFrame({'feature': X.columns, 'importance': lgb_model.feature_importances_})
print(imp.sort_values('importance', ascending=False).head(20))
