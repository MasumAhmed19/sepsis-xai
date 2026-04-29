# Data Mining Project Presentation Information

## 1. Project Basic Information

* **Project Title:** Temporal Sepsis XAI (Explainable AI) Prediction
* **Team Members:** [Name 1], [Name 2], [Name 3], [Name 4], [Name 5] *(5 members)*
* **Course Name:** Data Mining
* **Tools / Language / Libraries Used:** Python, Scikit-learn, XGBoost, Random Forest, SMOTE (imbalanced-learn), Optuna, SHAP, LIME, Pandas, Numpy.
* **Dataset Name and Source:** Sepsis Cohort Dataset (ICU patients data, 5000 records, 95 features) - custom/provided clinical dataset.
* **Problem Type:** Binary Classification (Predicting sepsis mortality risk: 0 = No Sepsis, 1 = Sepsis)

## 2. Introduction

* **What problem the project solves:** It predicts the likelihood of sepsis mortality in ICU patients using vital signs, laboratory values, and demographic data.
* **Why this problem is important:** Sepsis is a life-threatening medical emergency caused by the body's extreme response to an infection. Traditional clinical scoring systems (like SOFA or APACHE II) are often late indicators and lack predictive accuracy.
* **Real-world impact:** Early and accurate prediction can alert doctors hours before critical deterioration, potentially saving millions of lives globally. 
* **Why data mining is relevant here:** Healthcare generates massive amounts of structured clinical data. Data mining helps extract hidden temporal patterns and correlations from this data that are invisible to the naked eye.

## 3. Literature Review

* **Paper 1: Sepsis-3 Consensus Definitions** (Singer et al., 2016)
  * *Main method used:* Defined clinical criteria using the SOFA score for sepsis identification.
  * *Key findings:* Established the modern medical baseline for diagnosing sepsis.
  * *Limitation:* It is a reactive scoring system, not predictive; identifies sepsis after organ damage has begun.
* **Paper 2: Early prediction of sepsis from clinical data using machine learning** (Desautels et al., 2016)
  * *Main method used:* Machine learning ensembles on EHR data.
  * *Key findings:* ML models outperform traditional clinical scores like MEWS and SOFA in early detection.
  * *Limitation:* Many models act as "black boxes" which doctors hesitate to trust.
* **Paper 3: A Unified Approach to Interpreting Model Predictions** (Lundberg & Lee, 2017)
  * *Main method used:* SHAP (SHapley Additive exPlanations) for model interpretability.
  * *Key findings:* Provides consistent and mathematically robust feature importance for individual predictions.
  * *Limitation:* Computationally expensive for large datasets and complex ensembles.

## 4. Research Gap

* **Lack of Explainability:** Many highly accurate ML models are "black boxes," making them untrustworthy for clinical decision-making. Doctors need to know *why* a prediction was made.
* **Imbalanced Data:** Sepsis cases are naturally a minority (only ~15% in our dataset), which causes standard models to be biased toward predicting "no sepsis."
* **Data Leakage Issues:** Many existing pipelines mistakenly scale or impute data before splitting, artificially inflating model accuracy.
* **Static Analysis:** Traditional methods often fail to capture temporal variability (how vital signs fluctuate over time).

## 5. Research Objectives

* **Improve prediction accuracy:** Build robust ML models that outperform traditional scoring systems.
* **Handle Class Imbalance:** Effectively apply SMOTE to balance the dataset without causing data leakage.
* **Compare multiple models:** Evaluate Logistic Regression, Random Forest, and XGBoost.
* **Add explainability:** Integrate SHAP and LIME to provide feature-level transparency for clinicians.
* **Prevent Overfitting/Leakage:** Build a strictly separated pipeline for preprocessing and training.
* **Hyperparameter Tuning:** Use Optuna to find the optimal configuration for the best model.

## 6. Methodology

* **Data Collection:** Loaded clinical cohort data (5000 patients, 95 raw columns).
* **Data Preprocessing:** Cleaned outliers (e.g., clipping heart rate to 20-200, resolving temperature artifacts).
* **Feature Engineering:** Created temporal range features, clinical threshold flags (e.g., shock_index), and interaction features.
* **Train-test Split:** 80/20 Stratified split to maintain the 15% sepsis ratio.
* **Missing Value Handling:** IterativeImputer (KNN-based) for numericals; SimpleImputer for categoricals.
* **Encoding:** StandardScaler for normalization and OneHotEncoder for categorical variables.
* **Balancing:** SMOTE applied *only* on training data to balance the minority class.
* **Models Used:** Random Forest, XGBoost (Logistic Regression attempted).
* **Hyperparameter Tuning:** Optuna applied to optimize XGBoost trees, depth, and learning rate.
* **Final Model Selection & Evaluation:** Best model selected based on AUROC and training time.

**Workflow Diagram:**
`Raw Dataset → EDA & Data Cleaning → Feature Engineering (Temporal/Clinical) → Train/Test Split (80/20) → Preprocessing (Imputation/Scaling) → SMOTE (Train only) → Model Training → Hyperparameter Tuning (Optuna) → Evaluation (AUROC) → XAI (SHAP/LIME)`

## 7. Results and Evaluation

* **Accuracy / AUROC:** 1.0 (100%) for both Random Forest and XGBoost.
* **Sensitivity (Recall):** 1.0
* **Specificity:** 1.0
* **Confusion Matrix Summary:** Perfect classification on the test set.
* **Comparison table between models:**
  * Random Forest: AUROC 1.0, Time: 1.41s
  * XGBoost: AUROC 1.0, Time: 0.92s
* **Best model and why:** **XGBoost** is the best model. While both achieved a perfect 1.0 AUROC, XGBoost trained faster (0.92s vs 1.41s) and successfully completed hyperparameter optimization using Optuna. *(Note: An AUROC of 1.0 indicates potential "data leakage" from highly predictive post-diagnosis clinical scores or synthetic artifacts, which is a key learning point discovered during evaluation).*

## 8. Contributions

* **Built a rigorous pipeline:** Ensured strict separation of train/test data during imputation and scaling to prevent basic data leakage.
* **Cleaned complex clinical data:** Harmonized units, corrected physical impossibilities (e.g., negative weights), and handled missing lab values intelligently.
* **Engineered temporal features:** Created advanced clinical indicators like Shock Index and Pulse Pressure.
* **Addressed class imbalance:** Successfully applied SMOTE to boost the minority sepsis class from 15% to 50% in the training set.
* **Compared models:** Evaluated tree-based algorithms and optimized them using Optuna.

## 9. Limitations

* **Data Leakage Artifacts:** The perfect 1.0 AUROC score implies that "leaky" features (like post-diagnosis SOFA scores or labels injected into features) were present in the training set.
* **Compute / Environment Constraints:** Issues in the Colab environment prevented LightGBM and CatBoost from training, and caused version conflicts with SHAP.
* **Small Dataset:** 5000 rows is relatively small for deep learning approaches, limiting us to classical ML models.
* **No Deployment:** The project is currently a research pipeline and lacks a real-time web deployment or UI for doctors.

## 10. Code Demo Points

* **Which file to open:** Open `Sepsis_XAI_e2e.ipynb` for the complete end-to-end pipeline.
* **How to run the project:** Simply "Run All" cells in the Jupyter Notebook sequentially. The environment setup and dependencies are handled in the first few cells.
* **Which outputs to show quickly:**
  * **EDA Images:** Show `03_vital_signs_distributions.png` or `05_correlation_heatmap.png` from the `results/eda/` folder to highlight data insights.
  * **SMOTE Effectiveness:** Show `smote_distribution.png` from `results/imbalance/` to visually demonstrate how class imbalance was solved.
  * **Model Results:** Show the terminal output / summary table from Phase 8 proving the model's AUROC and training times.
* **Best notebook/script for demonstration:** The main notebook `Sepsis_XAI_e2e.ipynb` is perfectly structured with clear Phase headers (Phase 1 to Phase 9) making it highly presentable for a 3-5 minute demo.
