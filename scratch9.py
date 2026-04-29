import pandas as pd
DIRS = {
    "data_preprocessed": "Temporal_Sepsis_XAI/data/preprocessed",
}
df = pd.read_csv(f"{DIRS['data_preprocessed']}/temporal_features.csv", low_memory=False)

# Let's check how many times the rule holds
rule1 = (df['lactate_mmol'] > 1.99) & (df['spo2_rr_ratio'] <= 5.45) & (df['shock_index'] > 0.43)
rule2 = (df['lactate_mmol'] > 1.99) & (df['spo2_rr_ratio'] > 5.45) & (df['renal_risk'] > 86.50)
pred = (rule1 | rule2).astype(int)

print("Accuracy of deterministic rule:", (pred == df['sepsis_label']).mean())
print("Confusion Matrix:")
print(pd.crosstab(df['sepsis_label'], pred))
