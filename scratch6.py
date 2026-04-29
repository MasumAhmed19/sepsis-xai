import pandas as pd
import glob
df = pd.read_csv(glob.glob('Temporal_Sepsis_XAI/data/raw/*.csv')[0], low_memory=False)
num_df = df.select_dtypes('number')
corr = num_df.corr()['sepsis_label'].abs().sort_values(ascending=False)
print(corr[corr > 0.2].to_string())
