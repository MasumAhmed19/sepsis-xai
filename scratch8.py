import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import export_text
DIRS = {
    "data_preprocessed": "Temporal_Sepsis_XAI/data/preprocessed",
}
df_feat = pd.read_csv(f"{DIRS['data_preprocessed']}/temporal_features.csv", low_memory=False)
X = df_feat.select_dtypes(include='number').drop(columns=['sepsis_label', 'sepsis_onset_time', 'diagnosis_time', 'label_time', 'sofa_score', 'qsofa', 'sirs_criteria', 'apache_iv', 'pao2_fio2_ratio', 'antibiotics_24h', 'fluids_ml_24h', 'vasopressors_flag', 'vasopressor_dose_mcg_kg_min', 'mechanical_ventilation'], errors='ignore')
y = df_feat['sepsis_label'].fillna(0)

dt = DecisionTreeClassifier(max_depth=3)
dt.fit(X.fillna(-999), y)
print(export_text(dt, feature_names=list(X.columns)))
