"""
KAN-11: Feature engineering and comparison of two models
(Logistic Regression vs. Random Forest).

Run from the project root:
    python src/model_comparison.py

What it does:
1. Builds several feature sets from data/clean_diabetes.csv (feature engineering).
2. Evaluates BOTH models on EVERY feature set with the same
   repeated stratified 5-fold cross-validation (5 folds x 10 repeats = 50 runs),
   so the comparison is fair and not luck of one 80/20 split.
3. Saves the comparison table to results/model_comparison.csv
   and a chart to results/model_comparison.png.
4. Prints the best model and feature set, ranked by recall
   (for screening, missing a diabetic patient is the worst mistake).
"""

import os
import warnings

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "clean_diabetes.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "..", "results")

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


class FeatureEngineer:
    """Creates different versions of the feature table."""

    # Features with the weakest correlation to the class (|r| < 0.12, see KAN-2)
    WEAK_FEATURES = ["Itching", "delayed healing", "Age", "Obesity", "muscle stiffness"]

    def __init__(self, X):
        self.X = X
        self.symptoms = [c for c in X.columns if c not in ("Age", "Gender")]

    def baseline(self):
        """All 16 original features."""
        return self.X.copy()

    def add_symptom_count(self):
        """Adds how many of the 14 symptoms a patient has."""
        X = self.X.copy()
        X["symptom_count"] = X[self.symptoms].sum(axis=1)
        return X

    def add_interaction(self):
        """Adds 1 when a patient has BOTH Polyuria and Polydipsia (the two strongest signs)."""
        X = self.X.copy()
        X["polyuria_and_polydipsia"] = X["Polyuria"] * X["Polydipsia"]
        return X

    def age_bands(self):
        """Replaces raw Age with age groups (one-hot encoded)."""
        X = self.X.copy()
        bands = pd.cut(X["Age"], bins=[0, 30, 40, 50, 60, 200],
                       labels=["under30", "30-39", "40-49", "50-59", "60plus"])
        dummies = pd.get_dummies(bands, prefix="age", dtype=int)
        return pd.concat([X.drop(columns="Age"), dummies], axis=1)

    def drop_weak_features(self):
        """Removes the 5 features least correlated with the class."""
        return self.X.drop(columns=self.WEAK_FEATURES)

    def all_feature_sets(self):
        return {
            "Baseline (16 features)": self.baseline(),
            "+ Symptom count": self.add_symptom_count(),
            "+ Polyuria x Polydipsia": self.add_interaction(),
            "Age bands instead of Age": self.age_bands(),
            "Drop 5 weak features": self.drop_weak_features(),
        }


class ModelComparison:
    """Evaluates every model on every feature set with the same cross-validation."""

    def __init__(self, n_splits=5, n_repeats=10, random_state=42):
        self.cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                          random_state=random_state)
        self.models = {
            "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
            "Random Forest": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
        }
        self.results = None

    def run(self, feature_sets, y):
        rows = []
        for set_name, X in feature_sets.items():
            for model_name, make_model in self.models.items():
                print(f"Evaluating {model_name:<20} on {set_name} ...")
                scores = cross_validate(make_model(), X, y, cv=self.cv, scoring=METRICS)
                row = {"Feature set": set_name, "Model": model_name,
                       "Features": X.shape[1]}
                for m in METRICS:
                    row[m] = round(scores[f"test_{m}"].mean(), 3)
                row["recall_std"] = round(scores["test_recall"].std(), 3)
                rows.append(row)
        self.results = pd.DataFrame(rows)
        return self.results

    def best(self):
        """Highest recall; ties broken by F1, then by fewer features (simpler model)."""
        ranked = self.results.sort_values(["recall", "f1", "Features"],
                                          ascending=[False, False, True])
        return ranked.iloc[0]

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        csv_path = os.path.join(folder, "model_comparison.csv")
        self.results.to_csv(csv_path, index=False)
        print(f"Saved table  -> {csv_path}")
        try:
            self._plot(os.path.join(folder, "model_comparison.png"))
        except ImportError:
            print("matplotlib not installed - skipped chart")

    def _plot(self, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        pivot = self.results.pivot(index="Feature set", columns="Model", values="recall")
        pivot = pivot.loc[self.results["Feature set"].unique()]  # keep original order
        ax = pivot.plot(kind="barh", figsize=(9, 5), color=["#2563eb", "#16a34a"], width=0.75)
        ax.set_xlabel("Recall (mean of 50 cross-validation runs)")
        ax.set_ylabel("")
        ax.set_xlim(0.8, 1.0)
        ax.invert_yaxis()
        ax.set_title("Recall by model and feature set")
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8)
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Saved chart  -> {path}")


if __name__ == "__main__":
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        raise SystemExit(f"Dataset not found: {DATA_PATH}")

    X = df.drop(columns="class")
    y = df["class"]

    feature_sets = FeatureEngineer(X).all_feature_sets()
    comparison = ModelComparison()
    results = comparison.run(feature_sets, y)

    pd.set_option("display.width", 140)
    print("\n================ Model comparison (5-fold CV x 10 repeats) ================")
    print(results.to_string(index=False))

    best = comparison.best()
    print(f"\nBest: {best['Model']} with '{best['Feature set']}' "
          f"(recall {best['recall']:.3f}, F1 {best['f1']:.3f}, accuracy {best['accuracy']:.3f})")

    comparison.save(RESULTS_DIR)
