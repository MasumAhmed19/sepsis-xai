## Phase - 8 Ouput
======================================================================
PHASE 8: MODEL TRAINING (BASELINE MODELS) - COLAB VERSION
======================================================================

[STEP 1] Verifying Colab environment...
  ✓ NumPy 2.0.2
  ✓ Pandas 2.2.2
  ✓ scikit-learn 1.6.1

[STEP 2] Checking directory setup...
  ✓ DIRS dictionary found
  ✓ RANDOM_STATE = 42

[STEP 3] Loading preprocessed data from Phase 6-7...
  ✓ SMOTE training data loaded: (6800, 124)
  ✓ Test data loaded: (1000, 124)
  ✓ Test sepsis rate: 0.150

[STEP 4] Importing ML libraries...
  ✓ Logistic Regression
  ✓ Random Forest
  ✗ LightGBM: empty_like method already has a different docstring
  ✓ XGBoost
  ✗ CatBoost error (expected in Colab):
     numpy.dtype size changed, may indicate binary incompatibility. Expected 96 from C header, got 88 from PyObject...

  💡 TIP: If you see 'numpy.dtype size changed', run this:
     !pip install --force-reinstall catboost==1.2.2
     Then: Runtime → Restart runtime

[STEP 5] Initializing models...
  ✓ 3 models ready to train

[STEP 6] Training baseline models...
======================================================================

  📊 Training Logistic Regression...
    ✗ Error: A task has failed to un-serialize. Please ensure that the arguments of the function are all picklable.

  📊 Training Random Forest...
    ✓ Time: 1.41s
    ✓ AUROC: 1.0000
    ✓ Sensitivity: 1.0000
    ✓ Specificity: 1.0000

  📊 Training XGBoost...
    ✓ Time: 0.92s
    ✓ AUROC: 1.0000
    ✓ Sensitivity: 1.0000
    ✓ Specificity: 1.0000

[STEP 7] Creating results summary...

======================================================================
BASELINE MODEL PERFORMANCE SUMMARY
======================================================================
        Model  AUROC  Sensitivity  Specificity  Training_Time_s
Random Forest    1.0          1.0          1.0             1.41
      XGBoost    1.0          1.0          1.0             0.92

[STEP 8] Saving models and results...
  ✓ Saved: phase8_baseline_model_results.csv
  ✓ Saved: 2 model files
  ✓ Saved: phase8_training_results.pkl
Checkpoint saved: phase8_baseline_models_trained
  ✓ Checkpoint saved

======================================================================
✓ PHASE 8 COMPLETED SUCCESSFULLY!
======================================================================

📊 Summary:
  • Models trained: 2/5
  • Best model: Random Forest
  • Best AUROC: 1.0000
  • Total time: 2.3s

⚠️  Note: Only 2 out of 5 models trained.
   This is OK! Phases 9-14 will work with what you have.
   If you want all 5 models, run the environment fix script.

✅ Ready for Phase 9 (Hyperparameter Optimization)
======================================================================




## Phase 9 output

======================================================================
PHASE 9: HYPERPARAMETER OPTIMIZATION (OPTUNA)
======================================================================

Tuning models: ['Random Forest', 'XGBoost']
Train-Val split: Train=5780, Val=1020

🔧 Optimizing Random Forest...
  Skipping Random Forest (optimization not implemented)

🔧 Optimizing XGBoost...
[I 2026-04-26 21:33:18,501] Trial 0 finished with value: 1.0 and parameters: {'n_estimators': 250, 'max_depth': 12, 'learning_rate': 0.08960785365368121, 'subsample': 0.7993292420985183, 'colsample_bytree': 0.5780093202212182, 'min_child_weight': 2}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:18,910] Trial 1 finished with value: 1.0 and parameters: {'n_estimators': 123, 'max_depth': 11, 'learning_rate': 0.06054365855469246, 'subsample': 0.8540362888980227, 'colsample_bytree': 0.5102922471479012, 'min_child_weight': 10}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:20,855] Trial 2 finished with value: 1.0 and parameters: {'n_estimators': 433, 'max_depth': 5, 'learning_rate': 0.017240892195821537, 'subsample': 0.5917022549267169, 'colsample_bytree': 0.6521211214797689, 'min_child_weight': 6}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:23,443] Trial 3 finished with value: 1.0 and parameters: {'n_estimators': 273, 'max_depth': 5, 'learning_rate': 0.06252287916406217, 'subsample': 0.569746930326021, 'colsample_bytree': 0.6460723242676091, 'min_child_weight': 4}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:27,864] Trial 4 finished with value: 1.0 and parameters: {'n_estimators': 282, 'max_depth': 10, 'learning_rate': 0.018187859051288217, 'subsample': 0.7571172192068059, 'colsample_bytree': 0.7962072844310213, 'min_child_weight': 1}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:38,213] Trial 5 finished with value: 1.0 and parameters: {'n_estimators': 343, 'max_depth': 4, 'learning_rate': 0.012151617026673379, 'subsample': 0.9744427686266666, 'colsample_bytree': 0.9828160165372797, 'min_child_weight': 9}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:41,608] Trial 6 finished with value: 1.0 and parameters: {'n_estimators': 222, 'max_depth': 3, 'learning_rate': 0.07766184280392888, 'subsample': 0.7200762468698007, 'colsample_bytree': 0.5610191174223894, 'min_child_weight': 5}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:43,539] Trial 7 finished with value: 1.0 and parameters: {'n_estimators': 113, 'max_depth': 12, 'learning_rate': 0.02171103454376615, 'subsample': 0.831261142176991, 'colsample_bytree': 0.6558555380447055, 'min_child_weight': 6}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:47,756] Trial 8 finished with value: 1.0 and parameters: {'n_estimators': 319, 'max_depth': 4, 'learning_rate': 0.18258230439200238, 'subsample': 0.8875664116805573, 'colsample_bytree': 0.9697494707820946, 'min_child_weight': 9}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:52,276] Trial 9 finished with value: 1.0 and parameters: {'n_estimators': 339, 'max_depth': 12, 'learning_rate': 0.01303561122512888, 'subsample': 0.5979914312095727, 'colsample_bytree': 0.522613644455269, 'min_child_weight': 4}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:54,479] Trial 10 finished with value: 0.9999999999999999 and parameters: {'n_estimators': 478, 'max_depth': 8, 'learning_rate': 0.15515102816015902, 'subsample': 0.6897100010581731, 'colsample_bytree': 0.8200442512337781, 'min_child_weight': 1}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:54,888] Trial 11 finished with value: 1.0 and parameters: {'n_estimators': 106, 'max_depth': 9, 'learning_rate': 0.039365723144715974, 'subsample': 0.8416909650214576, 'colsample_bytree': 0.5044109108664246, 'min_child_weight': 10}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:55,368] Trial 12 finished with value: 1.0 and parameters: {'n_estimators': 183, 'max_depth': 11, 'learning_rate': 0.09370655610000793, 'subsample': 0.9466214916740211, 'colsample_bytree': 0.5921060210266286, 'min_child_weight': 3}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:55,953] Trial 13 finished with value: 1.0 and parameters: {'n_estimators': 181, 'max_depth': 10, 'learning_rate': 0.03765356664610815, 'subsample': 0.7919182096355118, 'colsample_bytree': 0.734352609443921, 'min_child_weight': 8}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:56,440] Trial 14 finished with value: 1.0 and parameters: {'n_estimators': 213, 'max_depth': 7, 'learning_rate': 0.10746107006215319, 'subsample': 0.9148509985104304, 'colsample_bytree': 0.5937663157166836, 'min_child_weight': 7}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:33:58,571] Trial 15 finished with value: 1.0 and parameters: {'n_estimators': 393, 'max_depth': 12, 'learning_rate': 0.05317616631768982, 'subsample': 0.665289833992663, 'colsample_bytree': 0.733586097814358, 'min_child_weight': 2}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:00,720] Trial 16 finished with value: 1.0 and parameters: {'n_estimators': 149, 'max_depth': 10, 'learning_rate': 0.028966244720751502, 'subsample': 0.8672375179847615, 'colsample_bytree': 0.8903345089717967, 'min_child_weight': 3}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:01,311] Trial 17 finished with value: 1.0 and parameters: {'n_estimators': 249, 'max_depth': 7, 'learning_rate': 0.11680434866488863, 'subsample': 0.7804241154696392, 'colsample_bytree': 0.5715534934750341, 'min_child_weight': 10}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:01,748] Trial 18 finished with value: 1.0 and parameters: {'n_estimators': 151, 'max_depth': 11, 'learning_rate': 0.0694657635946747, 'subsample': 0.9897127958863722, 'colsample_bytree': 0.5028180600816718, 'min_child_weight': 7}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:02,519] Trial 19 finished with value: 1.0 and parameters: {'n_estimators': 383, 'max_depth': 8, 'learning_rate': 0.048245152338715985, 'subsample': 0.6435530345198919, 'colsample_bytree': 0.6955950631175323, 'min_child_weight': 5}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:03,022] Trial 20 finished with value: 1.0 and parameters: {'n_estimators': 244, 'max_depth': 11, 'learning_rate': 0.13711497685395113, 'subsample': 0.8213466515568294, 'colsample_bytree': 0.6186210798387148, 'min_child_weight': 2}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:04,032] Trial 21 finished with value: 1.0 and parameters: {'n_estimators': 480, 'max_depth': 6, 'learning_rate': 0.02667319732421495, 'subsample': 0.524738731986069, 'colsample_bytree': 0.6699097093691999, 'min_child_weight': 6}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:04,721] Trial 22 finished with value: 1.0 and parameters: {'n_estimators': 407, 'max_depth': 6, 'learning_rate': 0.0898777790267716, 'subsample': 0.7299931044372593, 'colsample_bytree': 0.5590520349254928, 'min_child_weight': 8}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:05,550] Trial 23 finished with value: 1.0 and parameters: {'n_estimators': 428, 'max_depth': 9, 'learning_rate': 0.03307457821768994, 'subsample': 0.5021287504999672, 'colsample_bytree': 0.6242060415132978, 'min_child_weight': 7}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:06,401] Trial 24 finished with value: 1.0 and parameters: {'n_estimators': 444, 'max_depth': 5, 'learning_rate': 0.056273951710196314, 'subsample': 0.6020914931801977, 'colsample_bytree': 0.546826485798975, 'min_child_weight': 4}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:07,513] Trial 25 finished with value: 0.9999999999999999 and parameters: {'n_estimators': 353, 'max_depth': 9, 'learning_rate': 0.015545025762510328, 'subsample': 0.7938001773951991, 'colsample_bytree': 0.6965799371297919, 'min_child_weight': 9}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:08,141] Trial 26 finished with value: 1.0 and parameters: {'n_estimators': 301, 'max_depth': 11, 'learning_rate': 0.07863098397097733, 'subsample': 0.9194474286160947, 'colsample_bytree': 0.6148417833104779, 'min_child_weight': 3}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:08,652] Trial 27 finished with value: 1.0 and parameters: {'n_estimators': 141, 'max_depth': 3, 'learning_rate': 0.02296862167396139, 'subsample': 0.6965652957665698, 'colsample_bytree': 0.5386222287246315, 'min_child_weight': 8}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:09,373] Trial 28 finished with value: 1.0 and parameters: {'n_estimators': 188, 'max_depth': 12, 'learning_rate': 0.04246930194825763, 'subsample': 0.8690757709853263, 'colsample_bytree': 0.7814390298698324, 'min_child_weight': 2}. Best is trial 0 with value: 1.0.
[I 2026-04-26 21:34:09,954] Trial 29 finished with value: 1.0 and parameters: {'n_estimators': 264, 'max_depth': 5, 'learning_rate': 0.06468357721576651, 'subsample': 0.5559806388689428, 'colsample_bytree': 0.6479202168549283, 'min_child_weight': 5}. Best is trial 0 with value: 1.0.
  ✓ Best validation AUROC: 1.0000
  ✓ Best parameters: {'n_estimators': 250, 'max_depth': 12, 'learning_rate': 0.08960785365368121, 'subsample': 0.7993292420985183, 'colsample_bytree': 0.5780093202212182, 'min_child_weight': 2}
  ✓ Test AUROC: 1.0000
Checkpoint saved: phase9_hyperparameter_optimization_completed



phase 10 error
AttributeError                            Traceback (most recent call last)
/tmp/ipykernel_23498/4261419366.py in <cell line: 0>()
      6 """
      7 
----> 8 import shap
      9 
     10 print("\n" + "=" * 70)

10 frames
/usr/local/lib/python3.12/dist-packages/numpy/__init__.py in __getattr__(attr)
    395             if len(w) > 0:
    396                 for _wn in w:
--> 397                     if _wn.category is exceptions.RankWarning:
    398                         # Ignore other warnings, they may not be relevant (see gh-25433).
    399                         error_message = f"{_wn.category.__name__}: {str(_wn.message)}"

AttributeError: `np.obj2sctype` was removed in the NumPy 2.0 release. Use `np.dtype(obj).type` instead.
