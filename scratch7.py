import pandas as pd
import numpy as np

DIRS = {
    "data_preprocessed": "Temporal_Sepsis_XAI/data/preprocessed",
}

try:
    df_feat = pd.read_csv(f"{DIRS['data_preprocessed']}/temporal_features.csv", low_memory=False)
    corr = df_feat.select_dtypes(include=np.number).corr()['sepsis_label'].abs().sort_values(ascending=False)
    print(corr.head(30))
except Exception as e:
    print(e)
