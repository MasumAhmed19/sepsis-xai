
# Phase 3-4 cells content

# ─── Phase 3: EDA ─────────────────────────────────────────────────────────────

C9_MD = ["## Phase 3 — Exploratory Data Analysis (Publication Figures)\n"]

C9 = """\
# =============================================================================
# PHASE 3 — CELL 9: Figure 01 – Missing Values Bar Chart
# =============================================================================
if not cp_done("phase3_eda_completed"):
    missing_pct = (df_raw.isna().mean() * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0].head(30)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#E74C3C" if p > 30 else "#F39C12" if p > 10 else "#3498DB"
              for p in missing_pct.values]
    ax.barh(missing_pct.index[::-1], missing_pct.values[::-1], color=colors[::-1])
    ax.axvline(30, color="#E74C3C", ls="--", lw=1.2, label="30% threshold")
    ax.axvline(10, color="#F39C12", ls="--", lw=1.2, label="10% threshold")
    ax.set_xlabel("Missing (%)", fontsize=12)
    ax.set_title("Figure 01 — Missing Value Rate by Feature (Top 30)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    save_fig(fig, f"{DIRS['results_eda']}/01_missing_values_heatmap.png")

    top25 = missing_pct.head(25).reset_index()
    top25.columns = ["Feature","Missing_Pct"]
    save_df(top25, f"{DIRS['tables']}/missing_values_overview_top.csv")
    print("✓ Figure 01 saved")
"""

C10 = """\
# =============================================================================
# PHASE 3 — CELL 10: Figure 02 – Class Distribution
# =============================================================================
if not cp_done("phase3_eda_completed"):
    counts = df_raw[TARGET].value_counts().sort_index()
    labels = ["No Sepsis", "Sepsis"]
    colors = ["#2ECC71", "#E74C3C"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    bars = ax1.bar(labels, counts.values, color=colors, width=0.5, edgecolor="white", lw=1.5)
    for bar, v in zip(bars, counts.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                 f"{v:,}", ha="center", va="bottom", fontweight="bold")
    ax1.set_ylabel("Patient Count")
    ax1.set_title("Class Counts")

    wedge_props = {"width": 0.45, "edgecolor": "white", "linewidth": 2}
    ax2.pie(counts.values, labels=[f"{l}\\n({v:,})" for l, v in zip(labels, counts.values)],
            colors=colors, autopct="%1.1f%%", startangle=90, wedgeprops=wedge_props)
    ax2.set_title("Class Proportion")

    fig.suptitle("Figure 02 — Target Class Distribution", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, f"{DIRS['results_eda']}/02_class_distribution.png")
    print("✓ Figure 02 saved")
"""

C11 = """\
# =============================================================================
# PHASE 3 — CELL 11: Figure 03 – Vital Signs Distribution (sepsis vs non-sepsis)
# =============================================================================
if not cp_done("phase3_eda_completed"):
    vitals = [c for c in ["hr_mean","sbp_mean","temp_celsius_mean","spo2_mean",
                           "respiratory_rate_mean","map_mean"] if c in df_raw.columns]
    if vitals:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()
        palette = {0: "#2ECC71", 1: "#E74C3C"}
        for i, col in enumerate(vitals[:6]):
            ax = axes[i]
            for label, grp in df_raw.groupby(TARGET)[col]:
                grp.dropna().plot.kde(ax=ax, label=f"{'Sepsis' if label else 'No-Sepsis'}",
                                      color=palette[label], lw=2)
            ax.set_title(col.replace("_", " ").title())
            ax.set_xlabel("")
            ax.legend(fontsize=8)
        for j in range(len(vitals), 6):
            axes[j].set_visible(False)
        fig.suptitle("Figure 03 — Vital Sign Distributions (Sepsis vs No-Sepsis)",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        save_fig(fig, f"{DIRS['results_eda']}/03_vital_signs_distributions.png")
        print("✓ Figure 03 saved")
"""

C12 = """\
# =============================================================================
# PHASE 3 — CELL 12: Figure 04 – Lab Values Boxplots
# =============================================================================
if not cp_done("phase3_eda_completed"):
    labs = [c for c in ["lactate_mmol","wbc","creatinine","platelet_count",
                         "bilirubin_total","glucose"] if c in df_raw.columns]
    if labs:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()
        palette = {0: "#2ECC71", 1: "#E74C3C"}
        for i, col in enumerate(labs[:6]):
            ax = axes[i]
            data_plot = df_raw[[TARGET, col]].dropna()
            groups = [data_plot[data_plot[TARGET]==k][col].values for k in [0,1]]
            bp = ax.boxplot(groups, patch_artist=True, widths=0.5,
                            medianprops={"color":"white","lw":2})
            for patch, k in zip(bp["boxes"], [0,1]):
                patch.set_facecolor(palette[k])
                patch.set_alpha(0.8)
            ax.set_xticklabels(["No Sepsis","Sepsis"])
            ax.set_title(col.replace("_"," ").title())
        for j in range(len(labs), 6):
            axes[j].set_visible(False)
        fig.suptitle("Figure 04 — Lab Value Distributions (Sepsis vs No-Sepsis)",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        save_fig(fig, f"{DIRS['results_eda']}/04_lab_values_boxplots.png")
        print("✓ Figure 04 saved")
"""

C13 = """\
# =============================================================================
# PHASE 3 — CELL 13: Figure 05 – Correlation Heatmap (Top 20 numeric features)
# =============================================================================
if not cp_done("phase3_eda_completed"):
    num_df = df_raw.select_dtypes(include=np.number)
    corr = num_df.corr()
    top20 = corr[TARGET].abs().nlargest(21).index.drop(TARGET, errors="ignore")[:20]
    sub_corr = num_df[top20].corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(sub_corr, dtype=bool))
    sns.heatmap(sub_corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, ax=ax, linewidths=0.5,
                annot_kws={"size": 7})
    ax.set_title("Figure 05 — Correlation Matrix (Top 20 Features)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, f"{DIRS['results_eda']}/05_correlation_heatmap.png")

    top_corr_df = corr[TARGET].abs().nlargest(21).reset_index()
    top_corr_df.columns = ["Feature","Abs_Corr_with_Target"]
    save_df(top_corr_df[top_corr_df["Feature"] != TARGET], f"{DIRS['tables']}/top20_correlation_with_target.csv")
    print("✓ Figure 05 saved")
"""

C14 = """\
# =============================================================================
# PHASE 3 — CELL 14: Figures 06 & 07 – Mean Comparison & Age/Hour Patterns
# =============================================================================
if not cp_done("phase3_eda_completed"):
    # Figure 06: Sepsis vs Non-Sepsis mean difference
    key_vars = [c for c in ["hr_mean","sbp_mean","lactate_mmol","creatinine",
                              "wbc","spo2_mean","respiratory_rate_mean",
                              "map_mean","gcs_total","platelet_count"]
                if c in df_raw.columns]
    if key_vars:
        sep_mean    = df_raw[df_raw[TARGET]==1][key_vars].mean()
        nonsep_mean = df_raw[df_raw[TARGET]==0][key_vars].mean()
        diff = ((sep_mean - nonsep_mean) / (nonsep_mean.abs() + 1e-9) * 100).sort_values()

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ["#E74C3C" if v > 0 else "#2ECC71" for v in diff.values]
        ax.barh(diff.index, diff.values, color=colors)
        ax.axvline(0, color="black", lw=1)
        ax.set_xlabel("% Difference vs Non-Sepsis")
        ax.set_title("Figure 06 — Sepsis vs Non-Sepsis: % Mean Difference", fontsize=13, fontweight="bold")
        plt.tight_layout()
        save_fig(fig, f"{DIRS['results_eda']}/06_sepsis_vs_nonsepsis_comparison.png")

        means_df = pd.DataFrame({"Feature": key_vars,
                                  "Sepsis_Mean": sep_mean.values,
                                  "NonSepsis_Mean": nonsep_mean.values})
        save_df(means_df, f"{DIRS['tables']}/sepsis_vs_nonsepsis_means.csv")
        print("✓ Figure 06 saved")

    # Figure 07: Age distribution
    if "age" in df_raw.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        for label, color in [(0,"#2ECC71"),(1,"#E74C3C")]:
            df_raw[df_raw[TARGET]==label]["age"].dropna().plot.hist(
                ax=ax, bins=30, alpha=0.6, color=color,
                label=f"{'Sepsis' if label else 'No-Sepsis'}")
        ax.set_xlabel("Age")
        ax.set_title("Figure 07 — Age Distribution by Sepsis Status", fontsize=13, fontweight="bold")
        ax.legend()
        plt.tight_layout()
        save_fig(fig, f"{DIRS['results_eda']}/07_age_patterns.png")
        print("✓ Figure 07 saved")

    # Summary stats table
    num_df = df_raw.select_dtypes(include=np.number)
    sstats = num_df.describe().T[["mean","std","min","50%","max"]].round(3)
    sstats.columns = ["Mean","Std","Min","Median","Max"]
    save_df(sstats, f"{DIRS['tables']}/summary_statistics_table.csv", index=True)
    sstats.head(20).to_latex(f"{DIRS['tables']}/summary_statistics_table.tex", float_format="%.3f")
    print("✓ Summary stats table saved (CSV + LaTeX)")

    cp_save("phase3_eda_completed", {"n_figures_saved": 7})
    print("\\n✓ PHASE 3 COMPLETE")
else:
    print("✓ Phase 3 already done – skipping")
"""

# ─── Phase 4 ──────────────────────────────────────────────────────────────────

C15_MD = ["## Phase 4 — Data Cleaning and Outlier Handling\n"]

C15 = """\
# =============================================================================
# PHASE 4 — CELL 15: Data Cleaning Pipeline
# =============================================================================
if not cp_done("phase4_cleaning_completed"):
    df_clean = df_raw.copy()
    cleaning_log = []

    def log_action(action, affected, detail=""):
        cleaning_log.append({"Action": action, "Affected_Rows": int(affected), "Detail": detail})
        print(f"  • {action}: {affected} rows  {detail}")

    print("\\n[STEP 1] Gender harmonization...")
    if "gender" in df_clean.columns:
        df_clean["gender"] = df_clean["gender"].astype(str).str.strip().str.upper()
        df_clean["gender"] = df_clean["gender"].replace({
            "MALE":"M","FEMALE":"F","1":"M","0":"F","MAN":"M","WOMAN":"F",
            "NAN":"Unknown","NONE":"Unknown",
        })
        n = (df_clean["gender"] == "Unknown").sum()
        log_action("Gender harmonization", n, "→ Unknown where unrecognized")

    print("[STEP 2] Weight unit conversion (lbs→kg if >150)...")
    if "weight_kg" in df_clean.columns:
        df_clean["weight_kg"] = pd.to_numeric(df_clean["weight_kg"], errors="coerce")
        mask = df_clean["weight_kg"] > 150
        df_clean.loc[mask, "weight_kg"] = df_clean.loc[mask, "weight_kg"] / 2.205
        log_action("Weight lbs→kg", mask.sum(), ">150 treated as lbs")

    print("[STEP 3] BMI recalculation...")
    if {"height_cm","weight_kg"}.issubset(df_clean.columns):
        h = pd.to_numeric(df_clean["height_cm"], errors="coerce") / 100
        w = pd.to_numeric(df_clean["weight_kg"], errors="coerce")
        valid = (h > 0.5) & (w > 0)
        df_clean.loc[valid,"bmi"] = (w / h**2).round(2)
        log_action("BMI recalculated", valid.sum(), "weight_kg / height_m^2")

    print("[STEP 4] Temperature artifact removal (<32 or >42 → NaN)...")
    for tcol in [c for c in df_clean.columns if "temp_celsius" in c]:
        col = pd.to_numeric(df_clean[tcol], errors="coerce")
        bad = (col < 32) | (col > 42)
        df_clean.loc[bad, tcol] = np.nan
        log_action(f"Temp artifact ({tcol})", bad.sum(), "set to NaN")

    print("[STEP 5] Vital sign clipping to physiological bounds...")
    VITAL_BOUNDS = {
        "hr_mean":([20,200],"bpm"), "hr_max":([20,200],"bpm"), "hr_min":([20,200],"bpm"),
        "sbp_mean":([50,250],"mmHg"), "sbp_max":([50,250],"mmHg"),
        "dbp_mean":([20,150],"mmHg"),
        "spo2_mean":([50,100],"%"), "spo2_min":([50,100],"%"),
        "respiratory_rate_mean":([4,60],"bpm"), "map_mean":([20,180],"mmHg"),
    }
    for col, (bounds, unit) in VITAL_BOUNDS.items():
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
            lo, hi = bounds
            n_out = ((df_clean[col] < lo) | (df_clean[col] > hi)).sum()
            df_clean[col] = df_clean[col].clip(lo, hi)
            if n_out > 0:
                log_action(f"Clip {col}", n_out, f"[{lo},{hi}] {unit}")

    print("[STEP 6] WBC text cleanup...")
    if "wbc" in df_clean.columns:
        df_clean["wbc"] = (df_clean["wbc"].astype(str)
                           .str.replace(r"[<>\\s]","", regex=True)
                           .pipe(pd.to_numeric, errors="coerce"))
        log_action("WBC text cleanup", df_clean["wbc"].isna().sum(), "stripped </>")

    print("[STEP 7] SBP/DBP swap detection...")
    if {"sbp_mean","dbp_mean"}.issubset(df_clean.columns):
        swap = df_clean["sbp_mean"] < df_clean["dbp_mean"]
        df_clean.loc[swap, ["sbp_mean","dbp_mean"]] = (
            df_clean.loc[swap, ["dbp_mean","sbp_mean"]].values)
        log_action("SBP/DBP swap fix", swap.sum(), "swapped reversed pairs")

    print("[STEP 8] GCS paradox flag (GCS=15 but sedated)...")
    if {"gcs_total","sedation_score"}.issubset(df_clean.columns):
        paradox = (df_clean["gcs_total"] == 15) & (df_clean["sedation_score"] > 0)
        df_clean["gcs_documentation_error"] = paradox.astype(int)
        log_action("GCS paradox flag", paradox.sum(), "GCS=15 & sedated")

    # Save log & cleaned data
    log_df = pd.DataFrame(cleaning_log)
    save_df(log_df, f"{DIRS['results_preprocessing']}/cleaning_actions_log.csv")
    save_df(df_clean, f"{DIRS['data_preprocessed']}/cleaned_data_phase4.csv")

    outlier_summary = pd.DataFrame([{
        "Stage": "Before cleaning",
        "Total_Outlier_Actions": len(cleaning_log),
        "Total_Affected_Rows": log_df["Affected_Rows"].sum()
    }])
    save_df(outlier_summary, f"{DIRS['results_preprocessing']}/outlier_summary.csv")

    cp_save("phase4_cleaning_completed", {
        "actions_logged": len(cleaning_log),
        "total_outliers_before": int(log_df["Affected_Rows"].sum())
    })
    print("\\n✓ PHASE 4 COMPLETE — Cleaned dataset saved")
else:
    df_clean = pd.read_csv(f"{DIRS['data_preprocessed']}/cleaned_data_phase4.csv", low_memory=False)
    print("✓ Phase 4 already done – loaded cleaned_data_phase4.csv")
"""
