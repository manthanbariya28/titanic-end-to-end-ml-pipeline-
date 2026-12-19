# =============================================================================
# END-TO-END ML PIPELINE — TITANIC CLASSIFICATION
# Style: Senior ML Engineer
# Author: Your Name
# =============================================================================

# ── IMPORTS ───────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)

import joblib
import os

# ── CONFIG ────────────────────────────────────────────────────────────────────
# Senior tip: Keep all settings in one place — easy to change later
CONFIG = {
    "random_state": 42,
    "test_size": 0.2,
    "cv_folds": 5,
    "target_column": "Survived",
    "model_save_path": "models/best_model.pkl",
}

# ── STEP 1: DATA LOADING ──────────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    """
    Load dataset.
    Senior tip: Always wrap loading in a function with error handling.
    Using seaborn's built-in Titanic dataset for demo.
    """
    print("=" * 60)
    print("STEP 1: LOADING DATA")
    print("=" * 60)

    df = sns.load_dataset("titanic")

    print(f"✅ Data loaded successfully!")
    print(f"   Shape      : {df.shape}")
    print(f"   Columns    : {list(df.columns)}")
    print(f"   Memory     : {df.memory_usage().sum() / 1024:.2f} KB\n")

    return df


# ── STEP 2: EXPLORATORY DATA ANALYSIS (EDA) ───────────────────────────────────
def perform_eda(df: pd.DataFrame) -> None:
    """
    Quick EDA — Senior engineers always understand data before modeling.
    """
    print("=" * 60)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Basic stats
    print("\n📊 Basic Info:")
    print(df.describe(include="all").T[["count", "unique", "mean", "std"]].to_string())

    # Missing values
    print("\n🔍 Missing Values (%):")
    missing = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    missing = missing[missing > 0]
    print(missing.to_string())

    # Target distribution
    print(f"\n🎯 Target Distribution:")
    print(df[CONFIG["target_column"]].value_counts(normalize=True).mul(100).round(2).to_string())
    print(f"   → Class Imbalance Ratio: {df[CONFIG['target_column']].value_counts()[0] / df[CONFIG['target_column']].value_counts()[1]:.2f}:1")

    # Visualizations
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Titanic Dataset — EDA Overview", fontsize=16, fontweight="bold")

    # 1. Target distribution
    df[CONFIG["target_column"]].value_counts().plot(
        kind="bar", ax=axes[0, 0], color=["#e74c3c", "#2ecc71"], edgecolor="black"
    )
    axes[0, 0].set_title("Survival Count")
    axes[0, 0].set_xticklabels(["Did Not Survive", "Survived"], rotation=0)

    # 2. Age distribution
    df["age"].hist(ax=axes[0, 1], bins=30, color="#3498db", edgecolor="black")
    axes[0, 1].set_title("Age Distribution")

    # 3. Survival by class
    df.groupby("pclass")[CONFIG["target_column"]].mean().plot(
        kind="bar", ax=axes[0, 2], color="#9b59b6", edgecolor="black"
    )
    axes[0, 2].set_title("Survival Rate by Pclass")
    axes[0, 2].set_ylabel("Survival Rate")

    # 4. Survival by sex
    df.groupby("sex")[CONFIG["target_column"]].mean().plot(
        kind="bar", ax=axes[1, 0], color=["#e67e22", "#1abc9c"], edgecolor="black"
    )
    axes[1, 0].set_title("Survival Rate by Sex")

    # 5. Fare distribution
    df["fare"].hist(ax=axes[1, 1], bins=40, color="#f39c12", edgecolor="black")
    axes[1, 1].set_title("Fare Distribution")

    # 6. Correlation heatmap (numeric only)
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), ax=axes[1, 2], annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    axes[1, 2].set_title("Correlation Heatmap")

    plt.tight_layout()
    plt.savefig("eda_overview.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\n✅ EDA complete. Plot saved as 'eda_overview.png'\n")


# ── STEP 3: FEATURE ENGINEERING ───────────────────────────────────────────────
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create meaningful features from raw data.
    Senior tip: Domain knowledge + creativity = better features = better model.
    """
    print("=" * 60)
    print("STEP 3: FEATURE ENGINEERING")
    print("=" * 60)

    df = df.copy()

    # Feature 1: Family size
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    print("✅ Created: 'family_size' (sibsp + parch + 1)")

    # Feature 2: Is alone?
    df["is_alone"] = (df["family_size"] == 1).astype(int)
    print("✅ Created: 'is_alone' (1 if traveling alone)")

    # Feature 3: Fare per person
    df["fare_per_person"] = df["fare"] / df["family_size"]
    print("✅ Created: 'fare_per_person'")

    # Feature 4: Age group
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=["child", "teen", "young_adult", "adult", "senior"]
    )
    print("✅ Created: 'age_group' (categorical age bins)")

    print(f"\n   New shape: {df.shape}\n")
    return df


# ── STEP 4: PREPROCESSING PIPELINE ───────────────────────────────────────────
def build_preprocessor(numeric_features: list, categorical_features: list) -> ColumnTransformer:
    """
    Build a sklearn ColumnTransformer.
    Senior tip: Use Pipelines — they prevent data leakage and are production-ready.
    """
    # Numeric pipeline: fill missing → scale
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),  # fill NaN with median
        ("scaler", StandardScaler()),                    # normalize to mean=0, std=1
    ])

    # Categorical pipeline: fill missing → one-hot encode
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ])

    return preprocessor


# ── STEP 5: MODEL TRAINING & SELECTION ───────────────────────────────────────
def train_and_select_model(X_train, y_train, preprocessor) -> dict:
    """
    Train multiple models, compare with cross-validation, pick the best.
    Senior tip: NEVER train just one model. Always compare.
    """
    print("=" * 60)
    print("STEP 5: MODEL TRAINING & CROSS-VALIDATION")
    print("=" * 60)

    # Define candidate models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=CONFIG["random_state"]),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=CONFIG["random_state"]),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=CONFIG["random_state"]),
    }

    cv = StratifiedKFold(n_splits=CONFIG["cv_folds"], shuffle=True, random_state=CONFIG["random_state"])
    results = {}

    for name, model in models.items():
        # Full pipeline: preprocess + model
        full_pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ])

        # Cross-validation scores
        scores = cross_val_score(full_pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

        results[name] = {
            "model": full_pipeline,
            "cv_scores": scores,
            "mean_auc": scores.mean(),
            "std_auc": scores.std(),
        }

        print(f"📌 {name}")
        print(f"   CV AUC : {scores.mean():.4f} ± {scores.std():.4f}")

    # Pick best model
    best_name = max(results, key=lambda x: results[x]["mean_auc"])
    print(f"\n🏆 Best Model: {best_name} (AUC = {results[best_name]['mean_auc']:.4f})\n")

    return results, best_name


# ── STEP 6: FINAL EVALUATION ──────────────────────────────────────────────────
def evaluate_model(best_pipeline, X_train, X_test, y_train, y_test, best_name: str) -> None:
    """
    Train best model on full train set, evaluate on test set.
    """
    print("=" * 60)
    print("STEP 6: FINAL EVALUATION ON TEST SET")
    print("=" * 60)

    # Train on full training data
    best_pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]

    # Metrics
    print(f"\n📋 Classification Report ({best_name}):")
    print(classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))

    auc = roc_auc_score(y_test, y_proba)
    print(f"🎯 ROC-AUC Score: {auc:.4f}")

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Model Evaluation — {best_name}", fontsize=14, fontweight="bold")

    # 1. Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["Did Not Survive", "Survived"],
        cmap="Blues",
        ax=axes[0]
    )
    axes[0].set_title("Confusion Matrix")

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[1].plot(fpr, tpr, color="#e74c3c", lw=2, label=f"AUC = {auc:.4f}")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Classifier")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("model_evaluation.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\n✅ Evaluation plots saved as 'model_evaluation.png'\n")

    return best_pipeline


# ── STEP 7: FEATURE IMPORTANCE ───────────────────────────────────────────────
def plot_feature_importance(pipeline, numeric_features, categorical_features) -> None:
    """
    Show which features mattered most.
    Senior tip: Feature importance builds trust and helps debugging.
    """
    print("=" * 60)
    print("STEP 7: FEATURE IMPORTANCE")
    print("=" * 60)

    classifier = pipeline.named_steps["classifier"]

    # Get feature names after one-hot encoding
    cat_encoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(categorical_features))
    all_feature_names = numeric_features + cat_feature_names

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        feat_df = pd.DataFrame({
            "Feature": all_feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=False).head(15)

        plt.figure(figsize=(10, 6))
        sns.barplot(data=feat_df, x="Importance", y="Feature", palette="viridis")
        plt.title("Top 15 Feature Importances", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("✅ Feature importance plot saved.\n")
    else:
        print("ℹ️  This model doesn't support feature_importances_ directly.\n")


# ── STEP 8: SAVE MODEL ────────────────────────────────────────────────────────
def save_model(pipeline, path: str) -> None:
    """
    Save trained pipeline to disk.
    Senior tip: Save the FULL pipeline (not just the model) so preprocessing is included.
    """
    print("=" * 60)
    print("STEP 8: SAVING MODEL")
    print("=" * 60)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipeline, path)
    print(f"✅ Model saved to: {path}\n")


# ── MAIN ORCHESTRATOR ─────────────────────────────────────────────────────────
def main():
    print("\n🚀 STARTING END-TO-END ML PIPELINE\n")

    # Step 1: Load
    df = load_data()

    # Step 2: EDA
    perform_eda(df)

    # Step 3: Feature Engineering
    df = feature_engineering(df)

    # Step 4: Define features & target
    # Senior tip: Drop leaky, redundant, or irrelevant columns deliberately
    COLUMNS_TO_DROP = ["survived", "alive", "who", "adult_male", "embark_town", "deck"]
    df_model = df.drop(columns=[c for c in COLUMNS_TO_DROP if c in df.columns], errors="ignore")

    TARGET = CONFIG["target_column"]
    NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare", "family_size", "fare_per_person"]
    CATEGORICAL_FEATURES = ["sex", "embarked", "age_group"]

    # Keep only needed columns
    keep_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    df_model = df_model[[c for c in keep_cols if c in df_model.columns]]

    X = df_model.drop(columns=[TARGET])
    y = df_model[TARGET]

    print(f"📌 Features used  : {list(X.columns)}")
    print(f"📌 Target         : {TARGET}")
    print(f"📌 Dataset size   : {X.shape}\n")

    # Train-test split (stratified = keeps class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=CONFIG["test_size"],
        random_state=CONFIG["random_state"],
        stratify=y  # ← Senior move!
    )
    print(f"✅ Train: {X_train.shape}, Test: {X_test.shape}\n")

    # Build preprocessor
    preprocessor = build_preprocessor(
        numeric_features=[c for c in NUMERIC_FEATURES if c in X.columns],
        categorical_features=[c for c in CATEGORICAL_FEATURES if c in X.columns],
    )

    # Step 5: Train & Select
    results, best_name = train_and_select_model(X_train, y_train, preprocessor)

    # Step 6: Evaluate best model
    best_pipeline = results[best_name]["model"]
    final_pipeline = evaluate_model(best_pipeline, X_train, X_test, y_train, y_test, best_name)

    # Step 7: Feature importance
    plot_feature_importance(final_pipeline, 
                             [c for c in NUMERIC_FEATURES if c in X.columns],
                             [c for c in CATEGORICAL_FEATURES if c in X.columns])
    # Step 8: Save
    save_model(final_pipeline, CONFIG["model_save_path"])

    print("=" * 60)
    print("✅ PIPELINE COMPLETE! Sab kuch ho gaya bhai! 🎉")
    print("=" * 60)


# ── ENTRY POINT ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
