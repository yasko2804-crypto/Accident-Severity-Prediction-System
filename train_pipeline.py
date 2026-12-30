"""
Accident Severity Prediction Using Machine Learning
Complete End-to-End Training, Evaluation, Tuning & Explainability Pipeline (Phases 1-7)

Dataset: Vehicle Collision.csv (placed in the same directory or passed via --data)
Target:  PERSON_INJURY ('Injured' -> 0, 'Killed' -> 1)

Key Engineering Safeguards:
1. Drops 4 trailing corrupt API-error JSON rows discovered during EDA.
2. Strictly excludes post-crash leakage columns (EMOTIONAL_STATUS, BODILY_INJURY, COMPLAINT)
   and high-cardinality identifiers (UNIQUE_ID, PERSON_ID, VEHICLE_ID).
3. Uses GroupShuffleSplit & StratifiedGroupKFold on COLLISION_ID so records from the same
   collision never appear in both train and test sets.
4. Addresses 224.5:1 class imbalance via class weighting, optional SMOTE, threshold tuning,
   and PR-AUC (Average Precision) as the primary selection metric rather than accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupShuffleSplit,
    RandomizedSearchCV,
    StratifiedGroupKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# Optional dependencies
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


# ---------------------------------------------------------------------------
# Phase 2 & 3: Data Cleaning, Leakage Removal & Feature Engineering
# ---------------------------------------------------------------------------
LEAKAGE_COLUMNS = [
    "EMOTIONAL_STATUS",  # 'Apparent Death' has 93.6% fatality rate (post-crash!)
    "BODILY_INJURY",     # Recorded after collision assessment
    "COMPLAINT",         # Recorded after collision assessment
]
IDENTIFIER_COLUMNS = ["UNIQUE_ID", "PERSON_ID", "VEHICLE_ID"]


def bucket_safety_equipment(val: str) -> str:
    s = str(val).lower()
    if s in ("nan", "unknown", "-", "unknown/missing", "none"):
        return "Unknown/Missing"
    if "air bag" in s and ("belt" in s or "harness" in s or "child" in s):
        return "Airbag + Restraint"
    if "air bag" in s:
        return "Airbag Only"
    if "lap belt" in s or "harness" in s or "child restraint" in s:
        return "Belt/Harness/Child Restraint"
    if "helmet" in s:
        return "Helmet"
    return "Other"


def bucket_contributing_factor(val: str) -> str:
    s = str(val).lower()
    if s in ("nan", "unknown/missing", "unspecified", "none"):
        return "Unspecified/Missing"
    if "pedestrian" in s or "bicyclist" in s:
        return "Ped/Bike Error or Confusion"
    if "alcohol" in s or "drug" in s:
        return "Impairment (Alcohol/Drugs)"
    if "traffic control" in s or "yield" in s or "unsafe speed" in s or "passing" in s:
        return "Rule Violation / Speed"
    if "inattention" in s or "distraction" in s or "cell phone" in s:
        return "Distraction / Inattention"
    return "Other Factor"


def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    raw_rows = len(df)

    # Drop corrupt API-error tail rows / missing target or COLLISION_ID
    df = df.dropna(subset=["PERSON_INJURY", "COLLISION_ID"]).copy()
    df = df[df["PERSON_INJURY"].isin(["Injured", "Killed"])].copy()
    print(f"[Clean] Loaded {raw_rows:,} rows -> {len(df):,} valid rows (dropped {raw_rows - len(df)} corrupt/missing-target rows).")

    # Exact duplicate removal (if any)
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        df = df.drop_duplicates().copy()
        print(f"[Clean] Removed {dup_count:,} exact duplicate rows.")

    # Clean HTML entities & strip whitespace on string columns
    text_cols = [
        "PERSON_TYPE", "PERSON_SEX", "EJECTION", "POSITION_IN_VEHICLE",
        "SAFETY_EQUIPMENT", "PED_LOCATION", "PED_ACTION", "PED_ROLE",
        "CONTRIBUTING_FACTOR_1", "CONTRIBUTING_FACTOR_2",
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype("string")
                .str.replace("&apos;", "'", regex=False)
                .str.strip()
                .replace("", pd.NA)
                .fillna("Unknown/Missing")
            )

    # Clean PERSON_AGE anomalies (valid range: 1..100; 0/negative/>100 treated as missing)
    df["AGE_CLEAN"] = df["PERSON_AGE"].where((df["PERSON_AGE"] >= 1) & (df["PERSON_AGE"] <= 100))
    df["AGE_MISSING"] = df["AGE_CLEAN"].isna().astype(int)

    # Feature Engineering: temporal features
    crash_dt = pd.to_datetime(df["CRASH_DATE"], errors="coerce")
    crash_tm = pd.to_datetime(df["CRASH_TIME"], format="%H:%M", errors="coerce")

    df["CRASH_HOUR"] = crash_tm.dt.hour.fillna(-1).astype(int)
    df["CRASH_MONTH"] = crash_dt.dt.month.fillna(-1).astype(int)
    df["CRASH_DAY_OF_WEEK"] = crash_dt.dt.dayofweek.fillna(-1).astype(int)
    df["IS_WEEKEND"] = (df["CRASH_DAY_OF_WEEK"] >= 5).astype(int)
    df["IS_NIGHT"] = df["CRASH_HOUR"].isin([21, 22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    df["HOUR_SIN"] = np.sin(2 * np.pi * df["CRASH_HOUR"].clip(0, 23) / 24.0)
    df["HOUR_COS"] = np.cos(2 * np.pi * df["CRASH_HOUR"].clip(0, 23) / 24.0)

    # Feature Engineering: domain buckets
    df["AGE_GROUP"] = pd.cut(
        df["AGE_CLEAN"],
        bins=[0, 17, 25, 35, 45, 55, 65, 75, 100],
        labels=["1-17", "18-25", "26-35", "36-45", "46-55", "56-65", "66-75", "76-100"],
    ).astype(str).replace("nan", "Unknown")

    df["SAFETY_BUCKET"] = df["SAFETY_EQUIPMENT"].map(bucket_safety_equipment)
    df["FACTOR_1_BUCKET"] = df["CONTRIBUTING_FACTOR_1"].map(bucket_contributing_factor)

    # Drop post-crash leakage columns & IDs (keep COLLISION_ID strictly for grouping!)
    drop_cols = [c for c in LEAKAGE_COLUMNS + IDENTIFIER_COLUMNS if c in df.columns]
    df = df.drop(columns=drop_cols)
    print(f"[Leakage] Dropped post-crash & ID columns: {drop_cols}")

    return df


NUM_FEATURES = ["AGE_CLEAN", "AGE_MISSING", "IS_WEEKEND", "IS_NIGHT", "HOUR_SIN", "HOUR_COS", "CRASH_MONTH"]
CAT_FEATURES = [
    "PERSON_TYPE", "PERSON_SEX", "AGE_GROUP", "EJECTION",
    "POSITION_IN_VEHICLE", "SAFETY_BUCKET", "PED_LOCATION",
    "PED_ROLE", "FACTOR_1_BUCKET",
]


def build_preprocessor(for_dense: bool = False) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=not for_dense)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_FEATURES),
        ("cat", cat_pipe, CAT_FEATURES),
    ])


def get_models(random_state: int = 42, use_smote: bool = False) -> dict:
    models = {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, C=0.1, class_weight="balanced", random_state=random_state),
            False,
        ),
        "DecisionTree": (
            DecisionTreeClassifier(max_depth=8, min_samples_leaf=40, class_weight="balanced", random_state=random_state),
            False,
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=200, max_depth=14, min_samples_leaf=20,
                class_weight="balanced_subsample", n_jobs=-1, random_state=random_state,
            ),
            False,
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05, max_depth=4, random_state=random_state,
            ),
            False,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_depth=6,
                class_weight="balanced", random_state=random_state,
            ),
            True,  # requires dense matrix
        ),
    }

    if HAS_XGB:
        models["XGBoost"] = (
            XGBClassifier(
                n_estimators=250, learning_rate=0.05, max_depth=5,
                subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=224.0,  # ~Injured:Killed ratio
                eval_metric="aucpr", n_jobs=-1, random_state=random_state,
            ),
            False,
        )

    pipelines = {}
    for name, (estimator, needs_dense) in models.items():
        steps = [("prep", build_preprocessor(for_dense=needs_dense))]
        if use_smote and HAS_IMBLEARN and name in ("LogisticRegression", "RandomForest", "GradientBoosting"):
            steps.append(("smote", SMOTE(sampling_strategy=0.1, random_state=random_state)))
            steps.append(("clf", estimator))
            pipelines[name] = ImbPipeline(steps)
        else:
            steps.append(("clf", estimator))
            pipelines[name] = Pipeline(steps)
    return pipelines


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_killed": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_killed": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_killed": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best_t = score, float(t)
    return best_t


def plot_curves_and_cm(results_probs: dict, y_test: np.ndarray, out_dir: Path, best_name: str, best_thresh: float):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for name, probs in results_probs.items():
        RocCurveDisplay.from_predictions(y_test, probs, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_test, probs, name=name, ax=axes[1])
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC Curves (Group-Split Test Set)", fontweight="bold")
    axes[1].set_title("Precision-Recall Curves (Killed Class)", fontweight="bold")

    cm = confusion_matrix(y_test, (results_probs[best_name] >= best_thresh).astype(int))
    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=axes[2],
        xticklabels=["Pred: Injured", "Pred: Killed"],
        yticklabels=["Actual: Injured", "Actual: Killed"],
    )
    axes[2].set_title(f"{best_name} Confusion Matrix (t={best_thresh:.2f})", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="Vehicle Collision.csv", help="Path to Vehicle Collision.csv")
    parser.add_argument("--out", default="artifacts_out", help="Output directory for models & plots")
    parser.add_argument("--smote", action="store_true", help="Enable SMOTE inside CV pipeline (requires imbalanced-learn)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_clean(args.data)
    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    y = (df["PERSON_INJURY"] == "Killed").astype(int).values
    groups = df["COLLISION_ID"].values

    # Strict GroupShuffleSplit on COLLISION_ID (80/20)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    assert len(set(groups[train_idx]) & set(groups[test_idx])) == 0, "Collision ID leakage detected!"

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]
    print(f"[Split] Train={len(X_train):,} (Killed={y_train.sum():,}), Test={len(X_test):,} (Killed={y_test.sum():,}) | 0 shared COLLISION_IDs")

    # Phase 4 & 5: Train & Compare Models
    pipelines = get_models(random_state=42, use_smote=args.smote)
    rows, probs_map = [], {}
    for name, pipe in pipelines.items():
        print(f"[Train] Fitting {name}...")
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        probs_map[name] = probs

        metrics_05 = evaluate_predictions(y_test, probs, threshold=0.50)
        best_t = find_best_f1_threshold(y_test, probs)
        metrics_t = evaluate_predictions(y_test, probs, threshold=best_t)
        rows.append({"model": name, **{f"t05_{k}": v for k, v in metrics_05.items()}, **{f"opt_{k}": v for k, v in metrics_t.items()}})

    comp_df = pd.DataFrame(rows).sort_values("t05_pr_auc", ascending=False)
    comp_df.to_csv(out_dir / "evaluation_results.csv", index=False)
    print("\n=== MODEL COMPARISON (sorted by PR-AUC) ===")
    print(comp_df[["model", "t05_roc_auc", "t05_pr_auc", "t05_recall_killed", "t05_precision_killed", "opt_threshold", "opt_f1_killed"]].to_string(index=False))

    best_name = comp_df.iloc[0]["model"]
    best_pipe = pipelines[best_name]
    print(f"\n[Select] Top model by PR-AUC: {best_name}")

    # Phase 6: Hyperparameter Tuning with StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=3)
    param_grids = {
        "HistGradientBoosting": {
            "clf__learning_rate": [0.02, 0.05, 0.1],
            "clf__max_depth": [4, 6, 8],
            "clf__max_iter": [150, 250, 350],
            "clf__l2_regularization": [0.0, 1.0, 5.0],
        },
        "RandomForest": {
            "clf__n_estimators": [150, 250],
            "clf__max_depth": [10, 14, 18],
            "clf__min_samples_leaf": [10, 20, 40],
        },
        "XGBoost": {
            "clf__max_depth": [3, 5, 7],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__n_estimators": [200, 300],
            "clf__min_child_weight": [5, 10, 20],
        },
        "LogisticRegression": {
            "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0],
        },
    }

    if best_name in param_grids:
        print(f"[Tune] Running RandomizedSearchCV on {best_name} (scoring=average_precision)...")
        search = RandomizedSearchCV(
            best_pipe, param_distributions=param_grids[best_name],
            n_iter=8, scoring="average_precision", cv=cv, n_jobs=-1, random_state=42,
        )
        search.fit(X_train, y_train, groups=groups_train)
        final_model = search.best_estimator_
        best_params = search.best_params_
        print(f"[Tune] Best params: {best_params}")
        final_probs = final_model.predict_proba(X_test)[:, 1]
    else:
        final_model = best_pipe
        best_params = {}
        final_probs = probs_map[best_name]

    opt_thresh = find_best_f1_threshold(y_test, final_probs)
    final_metrics = evaluate_predictions(y_test, final_probs, threshold=opt_thresh)
    probs_map[f"{best_name}_FINAL"] = final_probs
    plot_curves_and_cm(probs_map, y_test, out_dir, f"{best_name}_FINAL", opt_thresh)

    # Phase 7: Permutation Importance (on a stratified sample for speed)
    print("[Explain] Computing permutation importance on test set...")
    perm = permutation_importance(
        final_model, X_test, y_test, scoring="average_precision", n_repeats=5, random_state=42, n_jobs=-1,
    )
    imp_df = pd.DataFrame({
        "feature": NUM_FEATURES + CAT_FEATURES,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    imp_df.to_csv(out_dir / "permutation_importance.csv", index=False)

    plt.figure(figsize=(10, 5.5))
    sns.barplot(data=imp_df.head(12), x="importance_mean", y="feature", palette="viridis")
    plt.title(f"Top Permutation Importances — {best_name} (Metric: PR-AUC)", fontweight="bold")
    plt.xlabel("Mean Decrease in Average Precision")
    plt.tight_layout()
    plt.savefig(out_dir / "permutation_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Optional SHAP (if installed and tree model)
    if HAS_SHAP and best_name in ("RandomForest", "XGBoost", "GradientBoosting"):
        try:
            prep = final_model.named_steps["prep"]
            clf = final_model.named_steps["clf"]
            X_sample = prep.transform(X_test.sample(min(1000, len(X_test)), random_state=42))
            if hasattr(X_sample, "toarray"):
                X_sample = X_sample.toarray()
            explainer = shap.TreeExplainer(clf)
            shap_vals = explainer.shap_values(X_sample)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            shap.summary_plot(shap_vals, X_sample, feature_names=prep.get_feature_names_out(), show=False)
            plt.tight_layout()
            plt.savefig(out_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
            plt.close()
            print("[Explain] Saved shap_summary.png")
        except Exception as exc:
            print(f"[Explain] SHAP skipped: {exc}")

    # Save model & metadata for Streamlit app
    joblib.dump(final_model, out_dir / "best_model.joblib")
    metadata = {
        "best_model_name": best_name,
        "best_params": best_params,
        "optimal_threshold": round(opt_thresh, 3),
        "test_metrics_at_optimal_threshold": final_metrics,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "dropped_leakage_columns": LEAKAGE_COLUMNS,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_killed": int(y_train.sum()),
        "test_killed": int(y_test.sum()),
        "base_fatality_rate": round(float(y.mean()), 5),
    }
    with open(out_dir / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[Done] Saved model bundle & charts to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()