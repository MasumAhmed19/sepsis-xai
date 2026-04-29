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
# Original DROP_COLS from Sepsis_XAI_e2e.ipynb (without pao2_fio2_ratio)
DROP_COLS_OLD = [
    "subject_id", "hadm_id", "stay_id", "patient_id",
    "sofa_score", "apache_iv", "qsofa", "sirs_criteria",
    "sepsis_onset_time", "diagnosis_time", "label_time",
    "SepsisLabel", "is_sepsis"
]

df_feat = pd.read_csv(f"{DIRS['data_preprocessed']}/temporal_features.csv", low_memory=False)

drop_from_features = [TARGET] + [c for c in DROP_COLS_OLD if c in df_feat.columns]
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
print(f"AUROC with OLD DROP_COLS: {roc_auc_score(y_test, y_prob):.4f}")

# Now add pao2_fio2_ratio
DROP_COLS_NEW = DROP_COLS_OLD + ["pao2_fio2_ratio"]
drop_from_features2 = [TARGET] + [c for c in DROP_COLS_NEW if c in df_feat.columns]
feature_df2 = df_feat.drop(columns=drop_from_features2, errors="ignore")
feature_df2 = feature_df2[[c for c in feature_df2.columns if feature_df2[c].notna().sum() > 0]]
X2 = feature_df2.copy()
for col in X2.select_dtypes(include=['object']).columns:
    X2[col] = X2[col].astype('category')

X_train2, X_test2, y_train, y_test = train_test_split(X2, y, test_size=0.2, random_state=42)
lgb_model.fit(X_train2, y_train)
y_prob2 = lgb_model.predict_proba(X_test2)[:, 1]
print(f"AUROC with pao2_fio2_ratio dropped: {roc_auc_score(y_test, y_prob2):.4f}")

