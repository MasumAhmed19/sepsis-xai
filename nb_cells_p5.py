
# Phase 10-11 cells content

# ─── Phase 10 ─────────────────────────────────────────────────────────────────

C26_MD = ["## Phase 10 — SHAP Explainability (Global & Local)\n"]

C26 = """\
# =============================================================================
# PHASE 10 — CELL 26: SHAP Global Explainability
# =============================================================================
import shap
shap.initjs()

print("=" * 70)
print("PHASE 10: SHAP EXPLAINABILITY")
print("=" * 70)

# Use best optimized model (LightGBM usually best)
best_auroc_name = max(
    {**{r["Model"]: r["AUROC"] for r in results_rows},
     **{"LightGBM_opt": roc_auc_score(y_test, optimized_models["LightGBM"].predict_proba(X_test_pp)[:,1]),
        "XGBoost_opt" : roc_auc_score(y_test, optimized_models["XGBoost"].predict_proba(X_test_pp)[:,1])}},
    key=lambda k: results_rows[[r["Model"] for r in results_rows].index(k)]["AUROC"] if k in [r["Model"] for r in results_rows] else (
        roc_auc_score(y_test, optimized_models["LightGBM"].predict_proba(X_test_pp)[:,1]) if k == "LightGBM_opt"
        else roc_auc_score(y_test, optimized_models["XGBoost"].predict_proba(X_test_pp)[:,1])
    )
)

# Default to LightGBM optimized for SHAP (tree-based, fast)
shap_model = optimized_models.get("LightGBM", list(models_dict.values())[1])
print(f"  Using LightGBM (optimized) for SHAP analysis")

# Use a subsample for speed (max 500 test samples)
n_shap = min(500, X_test_pp.shape[0])
idx    = np.random.choice(X_test_pp.shape[0], n_shap, replace=False)
X_shap = X_test_pp[idx]

print(f"  Computing SHAP values on {n_shap} test samples...")
explainer   = shap.TreeExplainer(shap_model)
shap_values = explainer.shap_values(X_shap)

# For binary classifiers, shap_values may be list [class0, class1]
if isinstance(shap_values, list):
    sv = shap_values[1]   # class 1 = sepsis
else:
    sv = shap_values

feature_arr = np.array(feature_names_pp)
print(f"  ✓ SHAP values computed: {sv.shape}")
"""

C27 = """\
# =============================================================================
# PHASE 10 — CELL 27: SHAP Summary Bar + Beeswarm Plots
# =============================================================================
print("\\n[10.1] SHAP Global Feature Importance (Bar Plot)...")
fig, ax = plt.subplots(figsize=(10, 8))
mean_shap = np.abs(sv).mean(axis=0)
top20_idx = np.argsort(mean_shap)[::-1][:20]
ax.barh(feature_arr[top20_idx[::-1]], mean_shap[top20_idx[::-1]], color="#E74C3C")
ax.set_xlabel("Mean |SHAP value|")
ax.set_title("Figure 10 — SHAP Global Feature Importance (Top 20)", fontsize=13, fontweight="bold")
plt.tight_layout()
save_fig(fig, f"{DIRS['results_shap']}/01_shap_summary_bar.png")
print("  ✓ SHAP bar chart saved")

# Beeswarm — note: shap.plots.beeswarm does NOT accept an ax kwarg
print("[10.2] SHAP Beeswarm Plot...")
shap_exp = shap.Explanation(
    values=sv,
    base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value,
    data=X_shap,
    feature_names=list(feature_arr),
)
plt.figure(figsize=(12, 10))
shap.plots.beeswarm(shap_exp, max_display=20, show=False, plot_size=None)
plt.title("Figure 11 — SHAP Beeswarm (Top 20 Features)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{DIRS['results_shap']}/02_shap_summary_beeswarm.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("  ✓ SHAP beeswarm saved")

# Save feature importance CSV
shap_fi = pd.DataFrame({
    "Feature"       : feature_arr,
    "Mean_Abs_SHAP" : mean_shap,
}).sort_values("Mean_Abs_SHAP", ascending=False)
save_df(shap_fi, f"{DIRS['results_shap']}/shap_feature_importance.csv")
print("  ✓ SHAP feature importance CSV saved")
"""

C28 = """\
# =============================================================================
# PHASE 10 — CELL 28: SHAP Force Plots (High-Risk & Low-Risk Patient)
# =============================================================================
print("\\n[10.3] SHAP Force Plots (individual patients)...")

y_prob_shap = shap_model.predict_proba(X_shap)[:, 1]

# High-risk patient (highest predicted sepsis probability)
high_risk_idx = int(np.argmax(y_prob_shap))
# Low-risk patient (lowest predicted sepsis probability)
low_risk_idx  = int(np.argmin(y_prob_shap))

base_val = explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value

for label, pidx in [("high_risk", high_risk_idx), ("low_risk", low_risk_idx)]:
    print(f"  Plotting {label} patient (predicted prob: {y_prob_shap[pidx]:.3f})...")
    force_plot = shap.force_plot(
        base_val,
        sv[pidx],
        X_shap[pidx],
        feature_names=list(feature_arr),
        matplotlib=True,
        show=False,
    )
    plt.savefig(f"{DIRS['results_shap']}/shap_force_{label}_patient.png",
                dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  ✓ Force plot saved: shap_force_{label}_patient.png")

# Waterfall for high-risk
print("[10.4] SHAP Waterfall plot (high-risk patient)...")
exp_single = shap.Explanation(
    values=sv[high_risk_idx],
    base_values=base_val,
    data=X_shap[high_risk_idx],
    feature_names=list(feature_arr)
)
plt.figure(figsize=(10, 8))
shap.plots.waterfall(exp_single, max_display=15, show=False)
plt.title("Figure 12 — SHAP Waterfall: High-Risk Patient", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{DIRS['results_shap']}/03_shap_waterfall_high_risk.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("  ✓ Waterfall plot saved")

cp_save("phase10_shap_completed", {"n_shap_samples": n_shap})
print("\\n✓ PHASE 10 COMPLETE")
"""

# ─── Phase 11 ─────────────────────────────────────────────────────────────────

C29_MD = ["## Phase 11 — LIME Instance-Level Explanations\n"]

C29 = """\
# =============================================================================
# PHASE 11 — CELL 29: LIME Setup & Explain 3 Patients
# =============================================================================
import lime
import lime.lime_tabular

print("=" * 70)
print("PHASE 11: LIME EXPLAINABILITY")
print("=" * 70)

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data  = X_train_smote,
    feature_names  = feature_names_pp,
    class_names    = ["No Sepsis", "Sepsis"],
    mode           = "classification",
    random_state   = RANDOM_STATE,
)

predict_fn = lambda x: shap_model.predict_proba(x)

y_prob_test = shap_model.predict_proba(X_test_pp)[:, 1]
high_idx    = int(np.argmax(y_prob_test))
low_idx     = int(np.argmin(y_prob_test))
border_idx  = int(np.argmin(np.abs(y_prob_test - 0.5)))

lime_results = []

for label, idx in [("high_risk", high_idx), ("low_risk", low_idx), ("borderline", border_idx)]:
    prob = y_prob_test[idx]
    print(f"  Explaining {label} patient (prob={prob:.3f})...")
    exp = lime_explainer.explain_instance(
        data_row       = X_test_pp[idx],
        predict_fn     = predict_fn,
        num_features   = 15,
        labels         = (1,),
    )
    # Save HTML
    exp.save_to_file(f"{DIRS['results_lime']}/lime_{label}_patient.html")

    # Static matplotlib figure
    feat_weights = exp.as_list(label=1)
    names  = [fw[0][:35] for fw in feat_weights][:10]
    values = [fw[1]      for fw in feat_weights][:10]
    colors = ["#E74C3C" if v > 0 else "#2ECC71" for v in values]

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = range(len(names))
    ax.barh(y_pos, values[::-1], color=colors[::-1])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names[::-1], fontsize=9)
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("LIME Weight (positive → sepsis)")
    ax.set_title(f"Figure 13{['a','b','c'][['high_risk','low_risk','borderline'].index(label)]} "
                 f"— LIME: {label.replace('_',' ').title()} Patient (prob={prob:.3f})",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, f"{DIRS['results_lime']}/lime_{label}_patient.png")
    print(f"  ✓ {label} LIME saved (HTML + PNG)")

    lime_results.append({"Patient": label, "Pred_Prob": round(prob,4),
                          "Top_Feature": names[0], "Top_Weight": round(values[0],4)})

lime_summary_df = pd.DataFrame(lime_results)
save_df(lime_summary_df, f"{DIRS['results_lime']}/lime_patient_summary.csv")

cp_save("phase11_lime_completed", {"n_patients_explained": 3})
print("\\n✓ PHASE 11 COMPLETE")
"""

C30 = """\
# =============================================================================
# PHASE 11 — CELL 30: SHAP vs LIME Feature Rank Comparison Table
# =============================================================================
print("[11.2] Building SHAP vs LIME feature rank comparison...")

# SHAP ranks (top 15)
shap_rank = shap_fi.head(15).reset_index(drop=True)
shap_rank.index += 1
shap_rank.index.name = "SHAP_Rank"

# LIME ranks from high-risk patient (most informative)
exp_hr = lime_explainer.explain_instance(
    data_row  = X_test_pp[high_idx],
    predict_fn= predict_fn,
    num_features=15,
)
lime_feats = [fw[0][:40] for fw in exp_hr.as_list(label=1)]
lime_rank  = pd.DataFrame({"Feature": lime_feats, "LIME_Rank": range(1, len(lime_feats)+1)})

# Merge
comparison_df = shap_rank[["Feature","Mean_Abs_SHAP"]].copy()
comparison_df["SHAP_Rank"] = comparison_df.index
comparison_df = comparison_df.merge(lime_rank, on="Feature", how="outer")
comparison_df["Rank_Diff"] = (comparison_df["SHAP_Rank"] - comparison_df["LIME_Rank"]).abs()
comparison_df = comparison_df.sort_values("SHAP_Rank")

save_df(comparison_df, f"{DIRS['results_lime']}/shap_vs_lime_rank_comparison.csv")
print(comparison_df[["Feature","SHAP_Rank","LIME_Rank","Rank_Diff"]].head(12).to_string(index=False))
print("\\n  ✓ SHAP vs LIME rank comparison saved")
"""
