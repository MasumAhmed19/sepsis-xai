
# Phase 8-9 cells content

# ─── Phase 8 ──────────────────────────────────────────────────────────────────

C21_MD = ["## Phase 8 — Baseline Model Training (5 Models + 5-Fold CV)\n"]

C21 = """\
# =============================================================================
# PHASE 8 — CELL 21: Load Preprocessed Data & Define Models
# =============================================================================
print("=" * 70)
print("PHASE 8: BASELINE MODEL TRAINING")
print("=" * 70)

import joblib

smote_data      = np.load(f"{DIRS['data_preprocessed']}/train_smote.npz", allow_pickle=True)
X_train_smote   = smote_data["X_train_smote"]
y_train_smote   = smote_data["y_train_smote"]
feature_names_pp = list(smote_data["feature_names"])

phase6_data = joblib.load(f"{DIRS['data_preprocessed']}/train_test_split.pkl")
X_test_pp   = phase6_data["X_test_pp"].values
y_test      = phase6_data["y_test"]

print(f"  SMOTE train : {X_train_smote.shape}  |  Sepsis rate: {y_train_smote.mean():.3f}")
print(f"  Test set    : {X_test_pp.shape}   |  Sepsis rate: {y_test.mean():.3f}")

# ── Model definitions ─────────────────────────────────────────────────────────
from lightgbm  import LGBMClassifier
from xgboost   import XGBClassifier
from catboost  import CatBoostClassifier

models_dict = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=0.1, random_state=RANDOM_STATE, n_jobs=-1),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=5,
        random_state=RANDOM_STATE, n_jobs=-1),
    "LightGBM": LGBMClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        num_leaves=31, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=RANDOM_STATE, eval_metric="logloss",
        verbosity=0, n_jobs=-1),
    "CatBoost": CatBoostClassifier(
        iterations=300, depth=6, learning_rate=0.05,
        random_seed=RANDOM_STATE, verbose=0),
}
print(f"\\n  {len(models_dict)} models defined and ready for training")
"""

C22 = """\
# =============================================================================
# PHASE 8 — CELL 22: Train Models + 5-Fold Stratified CV Evaluation
# =============================================================================
from sklearn.model_selection import StratifiedKFold

def evaluate_model(model, X_tr, y_tr, X_te, y_te):
    t0     = time.time()
    model.fit(X_tr, y_tr)
    elapsed = time.time() - t0
    y_prob  = model.predict_proba(X_te)[:, 1]
    thresh  = 0.5
    y_pred  = (y_prob >= thresh).astype(int)
    cm      = confusion_matrix(y_te, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "AUROC"          : round(roc_auc_score(y_te, y_prob), 4),
        "Sensitivity"    : round(tp / (tp + fn + 1e-9), 4),
        "Specificity"    : round(tn / (tn + fp + 1e-9), 4),
        "PPV"            : round(precision_score(y_te, y_pred, zero_division=0), 4),
        "NPV"            : round(tn / (tn + fn + 1e-9), 4),
        "F1"             : round(f1_score(y_te, y_pred, zero_division=0), 4),
        "Brier_Score"    : round(brier_score_loss(y_te, y_prob), 4),
        "Training_Time_s": round(elapsed, 2),
    }

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results_rows = []
cv_rows      = []

print("\\n[8.1] Training and evaluating models on held-out test set...")
print("-" * 70)

fig_roc, ax_roc = plt.subplots(figsize=(9, 7))
COLORS = ["#E74C3C","#3498DB","#2ECC71","#F39C12","#9B59B6"]

for i, (name, model) in enumerate(models_dict.items()):
    print(f"  📊 {name}...")
    metrics = evaluate_model(model, X_train_smote, y_train_smote, X_test_pp, y_test)

    # 5-fold CV on SMOTE training data
    cv_aurocs = []
    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train_smote, y_train_smote)):
        fold_model = type(model)(**model.get_params())
        fold_model.fit(X_train_smote[tr_idx], y_train_smote[tr_idx])
        fold_prob = fold_model.predict_proba(X_train_smote[val_idx])[:, 1]
        cv_aurocs.append(roc_auc_score(y_train_smote[val_idx], fold_prob))

    cv_mean = round(np.mean(cv_aurocs), 4)
    cv_std  = round(np.std(cv_aurocs), 4)
    metrics["CV_AUROC_Mean"] = cv_mean
    metrics["CV_AUROC_Std"]  = cv_std
    results_rows.append({"Model": name, **metrics})

    print(f"     Test AUROC: {metrics['AUROC']:.4f}  |  CV: {cv_mean:.4f}±{cv_std:.4f}  |  "
          f"Sensitivity: {metrics['Sensitivity']:.4f}  |  Time: {metrics['Training_Time_s']}s")

    # Save model
    joblib.dump(model, f"{DIRS['models']}/{name.replace(' ','_')}_baseline.joblib")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test_pp)[:, 1])
    ax_roc.plot(fpr, tpr, lw=2, color=COLORS[i],
                label=f"{name} (AUC={metrics['AUROC']:.4f})")

print("\\n✓ All models trained and saved")

# ROC figure
ax_roc.plot([0,1],[0,1],"k--",lw=1,label="Random (AUC=0.50)")
ax_roc.set_xlabel("False Positive Rate", fontsize=12)
ax_roc.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
ax_roc.set_title("Figure 08 — ROC Curves: All Baseline Models", fontsize=13, fontweight="bold")
ax_roc.legend(loc="lower right", fontsize=10)
ax_roc.grid(alpha=0.3)
save_fig(fig_roc, f"{DIRS['results_comparison']}/phase8_roc_curves_all_models.png")
"""

C23 = """\
# =============================================================================
# PHASE 8 — CELL 23: Save Results & Performance Table
# =============================================================================
results_df = pd.DataFrame(results_rows).sort_values("AUROC", ascending=False)

print("\\n" + "=" * 70)
print("BASELINE MODEL PERFORMANCE SUMMARY")
print("=" * 70)
print(results_df[["Model","AUROC","CV_AUROC_Mean","CV_AUROC_Std",
                   "Sensitivity","Specificity","F1","Brier_Score"]].to_string(index=False))

save_df(results_df, f"{DIRS['tables']}/phase8_baseline_performance.csv")
results_df[["Model","AUROC","CV_AUROC_Mean","CV_AUROC_Std",
            "Sensitivity","Specificity","F1","Brier_Score"]].to_latex(
    f"{DIRS['tables']}/phase8_baseline_performance.tex",
    index=False, float_format="%.4f", caption="Baseline Model Performance on Test Set")

cp_save("phase8_baseline_models_trained", {
    "models_trained" : list(results_df["Model"]),
    "best_model"     : results_df.iloc[0]["Model"],
    "best_auroc"     : float(results_df.iloc[0]["AUROC"]),
    "n_models"       : len(results_df),
})
print("\\n✓ PHASE 8 COMPLETE")
"""

# ─── Phase 9 ──────────────────────────────────────────────────────────────────

C24_MD = ["## Phase 9 — Hyperparameter Optimization (Optuna)\n"]

C24 = """\
# =============================================================================
# PHASE 9 — CELL 24: Optuna Hyperparameter Tuning (LightGBM + XGBoost)
# =============================================================================
import optuna
from sklearn.model_selection import train_test_split as tts
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("=" * 70)
print("PHASE 9: HYPERPARAMETER OPTIMIZATION (OPTUNA)")
print("=" * 70)

# Carve a validation set from SMOTE training data (never touch test)
X_trn, X_val, y_trn, y_val = tts(
    X_train_smote, y_train_smote,
    test_size=0.15, random_state=RANDOM_STATE, stratify=y_train_smote)
print(f"  Optuna train : {X_trn.shape}  |  Validation : {X_val.shape}")

N_TRIALS = 50
optimized_models = {}
opt_results      = []

# ── LightGBM objective ────────────────────────────────────────────────────────
def lgbm_objective(trial):
    params = {
        "n_estimators"  : trial.suggest_int("n_estimators",   100, 600),
        "max_depth"     : trial.suggest_int("max_depth",         3, 10),
        "learning_rate" : trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves"    : trial.suggest_int("num_leaves",       15,  63),
        "subsample"     : trial.suggest_float("subsample",      0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "random_state"  : RANDOM_STATE, "verbose": -1, "n_jobs": -1,
    }
    m = LGBMClassifier(**params)
    m.fit(X_trn, y_trn,
          eval_set=[(X_val, y_val)],
          callbacks=[lgb.early_stopping(30, verbose=False),
                     lgb.log_evaluation(-1)])
    return roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])

print("\\n[9.1] Optimizing LightGBM (50 trials)...")
lgbm_study = optuna.create_study(direction="maximize",
                                  sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
lgbm_study.optimize(lgbm_objective, n_trials=N_TRIALS, show_progress_bar=False)
best_lgbm  = LGBMClassifier(**lgbm_study.best_params, verbose=-1, n_jobs=-1,
                              random_state=RANDOM_STATE)
best_lgbm.fit(X_train_smote, y_train_smote)
lgbm_auroc = roc_auc_score(y_test, best_lgbm.predict_proba(X_test_pp)[:, 1])
optimized_models["LightGBM"] = best_lgbm
opt_results.append({"Model":"LightGBM","Val_AUROC": round(lgbm_study.best_value,4),
                    "Test_AUROC": round(lgbm_auroc,4), "N_Trials": N_TRIALS,
                    **lgbm_study.best_params})
print(f"  ✓ LightGBM best val AUROC : {lgbm_study.best_value:.4f}")
print(f"  ✓ LightGBM test AUROC     : {lgbm_auroc:.4f}")
joblib.dump(best_lgbm, f"{DIRS['models']}/LightGBM_optimized.joblib")
"""

C25 = """\
# =============================================================================
# PHASE 9 — CELL 25: XGBoost Optuna + Save Results
# =============================================================================
# ── XGBoost objective ─────────────────────────────────────────────────────────
def xgb_objective(trial):
    params = {
        "n_estimators"    : trial.suggest_int("n_estimators",   100, 600),
        "max_depth"       : trial.suggest_int("max_depth",         3, 10),
        "learning_rate"   : trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample"       : trial.suggest_float("subsample",      0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight",   1, 10),
        "gamma"           : trial.suggest_float("gamma",            0, 5),
        "random_state"    : RANDOM_STATE, "eval_metric":"logloss",
        "verbosity"       : 0, "n_jobs": -1,
    }
    m = XGBClassifier(**params)
    m.fit(X_trn, y_trn,
          eval_set=[(X_val, y_val)],
          verbose=False)
    return roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])

print("[9.2] Optimizing XGBoost (50 trials)...")
xgb_study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
xgb_study.optimize(xgb_objective, n_trials=N_TRIALS, show_progress_bar=False)
best_xgb  = XGBClassifier(**xgb_study.best_params, random_state=RANDOM_STATE,
                            eval_metric="logloss", verbosity=0, n_jobs=-1)
best_xgb.fit(X_train_smote, y_train_smote)
xgb_auroc = roc_auc_score(y_test, best_xgb.predict_proba(X_test_pp)[:, 1])
optimized_models["XGBoost"] = best_xgb
opt_results.append({"Model":"XGBoost", "Val_AUROC": round(xgb_study.best_value,4),
                    "Test_AUROC": round(xgb_auroc,4), "N_Trials": N_TRIALS,
                    **xgb_study.best_params})
print(f"  ✓ XGBoost best val AUROC : {xgb_study.best_value:.4f}")
print(f"  ✓ XGBoost test AUROC     : {xgb_auroc:.4f}")
joblib.dump(best_xgb, f"{DIRS['models']}/XGBoost_optimized.joblib")

# ── Save optimization results ─────────────────────────────────────────────────
opt_df = pd.DataFrame(opt_results)
save_df(opt_df, f"{DIRS['tables']}/phase9_optuna_results.csv")

# Optimization history plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
for study, name, ax in [(lgbm_study,"LightGBM",ax1),(xgb_study,"XGBoost",ax2)]:
    vals = [t.value for t in study.trials if t.value is not None]
    best = np.maximum.accumulate(vals)
    ax.plot(best, lw=2, color="#3498DB", label="Best so far")
    ax.scatter(range(len(vals)), vals, s=15, alpha=0.4, color="#E74C3C", label="Trial")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Validation AUROC")
    ax.set_title(f"{name} Optimization History")
    ax.legend(fontsize=9)
plt.suptitle("Figure 09 — Optuna Optimization History", fontsize=13, fontweight="bold")
plt.tight_layout()
save_fig(fig, f"{DIRS['results_comparison']}/phase9_optimization_history.png")

cp_save("phase9_hyperparameter_optimization_completed", {
    "models_optimized": list(optimized_models.keys()),
    "n_trials": N_TRIALS,
})
print("\\n✓ PHASE 9 COMPLETE")
"""
