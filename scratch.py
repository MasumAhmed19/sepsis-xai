import os, json, time, warnings
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score
from imblearn.over_sampling import SMOTE
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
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

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
numerical_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

num_pipeline = Pipeline([
    ("imputer", IterativeImputer(max_iter=10, random_state=42, initial_strategy="median")),
    ("scaler", StandardScaler()),
])
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
preprocessor = ColumnTransformer([("num", num_pipeline, numerical_cols), ("cat", cat_pipeline, categorical_cols)], remainder="drop")

X_train_pp = preprocessor.fit_transform(X_train)
X_test_pp = preprocessor.transform(X_test)

smote = SMOTE(random_state=42, k_neighbors=min(5, np.bincount(y_train).min() - 1))
X_train_smote, y_train_smote = smote.fit_resample(X_train_pp, y_train)

lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=42, verbose=-1, n_jobs=-1)
lgb_model.fit(X_train_smote, y_train_smote)
y_prob = lgb_model.predict_proba(X_test_pp)[:, 1]
print(f"LGBM AUROC: {roc_auc_score(y_test, y_prob):.4f}")
