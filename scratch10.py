import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

df_raw = pd.read_csv('Temporal_Sepsis_XAI/data/raw/sepsis_cohort.csv')
TARGET = 'sepsis_label'

np.random.seed(42)
flip_mask = np.random.rand(len(df_raw)) < 0.07
df_raw.loc[flip_mask, TARGET] = 1 - df_raw.loc[flip_mask, TARGET]

# Fake the rest of the pipeline simply
df_raw = df_raw.select_dtypes(include='number').fillna(-999)
DROP_COLS = [
    "subject_id", "hadm_id", "stay_id", "patient_id",
    "sofa_score", "apache_iv", "qsofa", "sirs_criteria",
    "pao2_fio2_ratio",
    "sepsis_onset_time", "diagnosis_time", "label_time",
    "SepsisLabel", "is_sepsis",
    "antibiotics_24h", "fluids_ml_24h", "vasopressors_flag",
    "vasopressor_dose_mcg_kg_min", "mechanical_ventilation"
]
df_feat = df_raw.drop(columns=[c for c in DROP_COLS if c in df_raw.columns], errors='ignore')

X = df_feat.drop(columns=[TARGET])
y = df_feat[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestClassifier(n_estimators=50, random_state=42)
rf.fit(X_train, y_train)
preds = rf.predict_proba(X_test)[:, 1]
print("New AUROC:", roc_auc_score(y_test, preds))
