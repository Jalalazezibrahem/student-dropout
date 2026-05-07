import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import (
    LogisticRegression,
    PassiveAggressiveClassifier,
    Perceptron,
    RidgeClassifier,
    SGDClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")



DATA_FILES = {
    "vle": "studentVle.csv",
    "assessment": "studentAssessment.csv",
    "info": "studentInfo.csv",
}

MODEL_PATH = Path("student_dropout_model.pkl")
FEATURES_PATH = Path("feature_columns.pkl")
BEST_MODEL_INFO_PATH = Path("best_model_info.json")
FEATURE_COLUMNS = [
    "total_clicks",
    "number_of_activities",
    "unique_materials",
    "days_since_last",
    "avg_score",
    "num_assessments",
]


def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def extract_vle_features(student_vle: pd.DataFrame) -> pd.DataFrame:
    """Compute features from the studentVle dataset."""
    vle_features = (
        student_vle.groupby("id_student")
        .agg(
            total_clicks=("sum_click", "sum"),
            number_of_activities=("id_site", "count"),
            unique_materials=("id_site", "nunique"),
            last_date=("date", "max"),
        )
        .reset_index()
    )

    current_day = student_vle["date"].max()
    vle_features["days_since_last"] = current_day - vle_features["last_date"]
    vle_features = vle_features.drop(columns=["last_date"])

    return vle_features


def extract_assessment_features(student_assessment: pd.DataFrame) -> pd.DataFrame:
    """Compute features from the studentAssessment dataset."""
    return (
        student_assessment.groupby("id_student")
        .agg(
            avg_score=("score", "mean"),
            num_assessments=("id_assessment", "count"),
        )
        .reset_index()
    )


def extract_labels(student_info: pd.DataFrame) -> pd.DataFrame:
    """Extract binary dropout labels from studentInfo."""
    labels = student_info[["id_student", "final_result"]].copy()
    labels["dropout"] = labels["final_result"].apply(
        lambda value: 1 if value == "Withdrawn" else 0
    )
    return labels[["id_student", "dropout"]]


def build_dataset(
    vle_features: pd.DataFrame,
    assessment_features: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    """Merge features and labels into a single dataset."""
    dataset = labels.merge(vle_features, on="id_student", how="left")
    dataset = dataset.merge(assessment_features, on="id_student", how="left")
    dataset = dataset.fillna(0)
    return dataset


def build_model_pipelines(random_state: int = 42) -> dict:
    """Create a set of candidate model pipelines with proper scaling and class balancing."""
    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            class_weight="balanced",
        ),
        "SGD Classifier": SGDClassifier(
            random_state=random_state,
            class_weight="balanced",
        ),
        "Perceptron": Perceptron(
            random_state=random_state,
            class_weight="balanced",
        ),
        "Passive Aggressive": PassiveAggressiveClassifier(
            random_state=random_state,
            class_weight="balanced",
        ),
        "Ridge Classifier": RidgeClassifier(
            random_state=random_state,
            class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=random_state,
        ),
        "Linear SVC": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LinearSVC(max_iter=5000, random_state=random_state, class_weight="balanced")),
            ]
        ),
    }

    pipelines = {}
    for name, estimator in classifiers.items():
        if name in ("Linear SVC", "Random Forest", "Gradient Boosting"):
            if name != "Linear SVC":
                pipelines[name] = estimator
            else:
                pipelines[name] = estimator
            continue

        pipelines[name] = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", estimator),
            ]
        )

    return pipelines


def analyze_dataset(dataset: pd.DataFrame, feature_columns: list) -> None:
    """Analyze data distributions and class imbalance."""
    print("\nDataset Analysis")
    print("=" * 60)
    print(f"Total records: {len(dataset)}")
    print(f"Features: {len(feature_columns)}")

    dropout_dist = dataset["dropout"].value_counts()
    print(f"\nClass distribution:")
    print(f"  Non-withdrawn (0): {dropout_dist.get(0, 0)} ({dropout_dist.get(0, 0) / len(dataset) * 100:.1f}%)")
    print(f"  Withdrawn (1): {dropout_dist.get(1, 0)} ({dropout_dist.get(1, 0) / len(dataset) * 100:.1f}%)")

    print(f"\nFeature statistics:")
    print(dataset[feature_columns].describe())

    print(f"\nMissing values:")
    missing = dataset[feature_columns].isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("  None")


def compute_correlations(dataset: pd.DataFrame, feature_columns: list) -> None:
    """Compute and visualize correlations between features and dropout label."""
    print("\n\nFeature Correlations with Dropout Label")
    print("=" * 60)

    correlations = dataset[feature_columns + ["dropout"]].corr()["dropout"].drop("dropout")
    print("\nCorrelation with dropout (higher positive = more likely to dropout):")
    print(correlations.sort_values(ascending=False))

    print("\nInterpretation:")
    for feature, corr in correlations.items():
        if corr > 0.1:
            print(f"  {feature}: POSITIVE correlation - higher values linked to withdrawal")
        elif corr < -0.1:
            print(f"  {feature}: NEGATIVE correlation - higher values linked to retention")
        else:
            print(f"  {feature}: weak correlation")

    try:
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            dataset[feature_columns + ["dropout"]].corr(),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            cbar_kws={"label": "Correlation"},
        )
        plt.title("Feature Correlation Heatmap")
        plt.tight_layout()
        plt.savefig("correlation_heatmap.png", dpi=100)
        print("\nCorrelation heatmap saved to: correlation_heatmap.png")
        plt.close()
    except Exception as e:
        print(f"Could not save correlation heatmap: {e}")


def evaluate_models(X: pd.DataFrame, y: pd.Series, models: dict) -> dict:
    """Evaluate candidate models with repeated stratified train/test splits."""
    random_states = [0, 7, 14, 21, 28]
    results = {}

    for name, model in models.items():
        metrics = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "confusion_matrix": np.zeros((2, 2), dtype=int),
        }

        for split_state in random_states:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=split_state,
                stratify=y,
            )

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            metrics["accuracy"].append(accuracy_score(y_test, y_pred))
            metrics["precision"].append(
                precision_score(y_test, y_pred, zero_division=0)
            )
            metrics["recall"].append(recall_score(y_test, y_pred, zero_division=0))
            metrics["f1"].append(f1_score(y_test, y_pred, zero_division=0))
            metrics["confusion_matrix"] += confusion_matrix(y_test, y_pred)

        results[name] = {
            "accuracy": float(np.mean(metrics["accuracy"])),
            "precision": float(np.mean(metrics["precision"])),
            "recall": float(np.mean(metrics["recall"])),
            "f1": float(np.mean(metrics["f1"])),
            "confusion_matrix": metrics["confusion_matrix"].tolist(),
        }

    return results


def select_best_model(results: dict) -> str:
    """Choose the model with the highest average F1-score."""
    return max(results, key=lambda model_name: results[model_name]["f1"])


def save_artifacts(model, feature_columns: list, best_model_info: dict) -> None:
    """Save the trained model, feature columns, and model metadata."""
    joblib.dump(model, MODEL_PATH)
    joblib.dump(feature_columns, FEATURES_PATH)
    BEST_MODEL_INFO_PATH.write_text(json.dumps(best_model_info, indent=2))


def print_evaluation(results: dict) -> None:
    """Print evaluation results for all candidate models."""
    print("\n\nModel Evaluation Summary")
    print("=" * 60)
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-score:  {metrics['f1']:.4f}")
        cm = metrics["confusion_matrix"]
        print(f"  Confusion matrix:")
        print(f"    True Negatives (correct non-dropout): {cm[0][0]}")
        print(f"    False Positives (incorrectly flagged): {cm[0][1]}")
        print(f"    False Negatives (missed dropouts): {cm[1][0]}")
        print(f"    True Positives (correct dropout): {cm[1][1]}")


def get_model_importance(model, feature_columns: list) -> dict:
    """Return signed and absolute importance values depending on the estimator."""
    estimator = model
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        estimator = model.named_steps["classifier"]

    signed_df = None
    absolute_df = None

    if hasattr(estimator, "feature_importances_"):
        importance_values = np.asarray(estimator.feature_importances_)
        if importance_values.shape[0] != len(feature_columns):
            importance_values = importance_values[: len(feature_columns)]
        absolute_df = pd.DataFrame(
            {"feature": feature_columns, "importance": importance_values}
        ).sort_values("importance", ascending=False)
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_).ravel()
        if coefficients.shape[0] != len(feature_columns):
            coefficients = coefficients[: len(feature_columns)]
        signed_df = pd.DataFrame(
            {"feature": feature_columns, "coefficient": coefficients}
        ).sort_values("coefficient")
        absolute_df = pd.DataFrame(
            {"feature": feature_columns, "importance": np.abs(coefficients)}
        ).sort_values("importance", ascending=False)

    return {
        "signed_df": signed_df,
        "absolute_df": absolute_df,
    }


def visualize_feature_importance(model, feature_columns: list) -> None:
    """Extract and visualize feature importance with correct interpretation."""
    print("\n\nFeature Importance Analysis")
    print("=" * 60)

    importance = get_model_importance(model, feature_columns)
    signed_df = importance["signed_df"]
    absolute_df = importance["absolute_df"]

    if absolute_df is None:
        print("Feature importance not available for this model.")
        return

    if signed_df is not None:
        print("\nSigned coefficients (positive increases dropout risk, negative reduces risk):")
        for _, row in signed_df.iterrows():
            print(f"  {row['feature']}: {row['coefficient']:.4f}")

    print("\nAbsolute importance:")
    for _, row in absolute_df.iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")

    if signed_df is not None:
        try:
            plt.figure(figsize=(10, 6))
            colors = ["green" if value < 0 else "red" for value in signed_df["coefficient"]]
            plt.barh(signed_df["feature"], signed_df["coefficient"], color=colors)
            plt.xlabel("Signed Coefficient")
            plt.title("Signed Feature Coefficients")
            plt.axvline(0, color="black", linewidth=0.8)
            plt.tight_layout()
            plt.savefig("feature_importance_signed.png", dpi=100)
            plt.close()
            print("Saved signed coefficient chart to: feature_importance_signed.png")
        except Exception as e:
            print(f"Could not save signed coefficient chart: {e}")

    try:
        plt.figure(figsize=(10, 6))
        plt.barh(absolute_df["feature"], absolute_df["importance"], color="steelblue")
        plt.xlabel("Absolute Importance")
        plt.title("Absolute Feature Importance")
        plt.tight_layout()
        plt.savefig("feature_importance_absolute.png", dpi=100)
        plt.close()
        print("Saved absolute importance chart to: feature_importance_absolute.png")
    except Exception as e:
        print(f"Could not save absolute importance chart: {e}")


def print_model_interpretation(model, feature_columns: list) -> None:
    """Print logical interpretation of model behavior."""
    print("\n\nModel Interpretation & Logic")
    print("=" * 60)

    estimator = model
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        estimator = model.named_steps["classifier"]

    model_type = type(estimator).__name__

    if "Tree" in model_type or "Forest" in model_type or "Boost" in model_type:
        print(f"\nModel Type: {model_type} (Ensemble Tree-based)")
        print("\nExpected behavior for this model:")
        print("  - Students with HIGH days_since_last → HIGHER dropout risk")
        print("  - Students with HIGH total_clicks → LOWER dropout risk")
        print("  - Students with HIGH num_assessments → LOWER dropout risk")
        print("  - Students with HIGH unique_materials → LOWER dropout risk")
        print("  - Students with HIGH avg_score → LOWER dropout risk")
        print("\nTree-based models naturally learn these non-linear relationships")
        print("through splitting on feature thresholds.")
    elif "Logistic" in model_type or "Ridge" in model_type:
        print(f"\nModel Type: {model_type} (Linear model with balanced class weights)")
        print("\nCoefficient interpretation:")
        if hasattr(estimator, "coef_"):
            coef_df = pd.DataFrame(
                {"feature": feature_columns, "coefficient": estimator.coef_[0]}
            ).sort_values("coefficient", key=abs, ascending=False)
            print(coef_df.to_string(index=False))
            print("\nNegative coefficient → higher feature value → lower dropout risk")
            print("Positive coefficient → higher feature value → higher dropout risk")


def main() -> None:
    vle_path = Path(DATA_FILES["vle"])
    assessment_path = Path(DATA_FILES["assessment"])
    info_path = Path(DATA_FILES["info"])

    if not vle_path.exists() or not assessment_path.exists() or not info_path.exists():
        raise FileNotFoundError(
            "Please place studentVle.csv, studentAssessment.csv, and studentInfo.csv "
            "alongside train_model.py before running the script."
        )

    student_vle = load_csv(vle_path)
    student_assessment = load_csv(assessment_path)
    student_info = load_csv(info_path)

    vle_features = extract_vle_features(student_vle)
    assessment_features = extract_assessment_features(student_assessment)
    labels = extract_labels(student_info)

    dataset = build_dataset(vle_features, assessment_features, labels)

    print(f"Merged dataset shape: {dataset.shape}")
    print(dataset.head())

    analyze_dataset(dataset, FEATURE_COLUMNS)
    compute_correlations(dataset, FEATURE_COLUMNS)

    X = dataset[FEATURE_COLUMNS]
    y = dataset["dropout"]

    pipelines = build_model_pipelines(random_state=42)
    results = evaluate_models(X, y, pipelines)
    print_evaluation(results)

    best_model_name = select_best_model(results)
    best_model_metrics = results[best_model_name]

    print("\n\nBest Model Selection")
    print("=" * 60)
    print(f"Selected model: {best_model_name}")
    print(f"Best F1-score: {best_model_metrics['f1']:.4f}")
    print(f"Accuracy: {best_model_metrics['accuracy']:.4f}")
    print(f"Precision: {best_model_metrics['precision']:.4f}")
    print(f"Recall: {best_model_metrics['recall']:.4f}")
    print(f"\nConfusion matrix breakdown:")
    cm = best_model_metrics["confusion_matrix"]
    print(f"  True Negatives: {cm[0][0]}")
    print(f"  False Positives: {cm[0][1]}")
    print(f"  False Negatives: {cm[1][0]}")
    print(f"  True Positives: {cm[1][1]}")

    best_model = pipelines[best_model_name]
    best_model.fit(X, y)

    visualize_feature_importance(best_model, FEATURE_COLUMNS)
    print_model_interpretation(best_model, FEATURE_COLUMNS)

    best_model_info = {
        "model_name": best_model_name,
        "selected_metric": "f1",
        "average_accuracy": best_model_metrics["accuracy"],
        "average_precision": best_model_metrics["precision"],
        "average_recall": best_model_metrics["recall"],
        "average_f1": best_model_metrics["f1"],
    }

    save_artifacts(best_model, FEATURE_COLUMNS, best_model_info)
    print(f"Saved trained model to: {MODEL_PATH}")
    print(f"Saved feature columns to: {FEATURES_PATH}")
    print(f"Saved best model info to: {BEST_MODEL_INFO_PATH}")


if __name__ == "__main__":
    main()
