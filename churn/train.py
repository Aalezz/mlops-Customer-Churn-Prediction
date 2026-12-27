"""Compare models by cross-validation, tune the best one, and register it if it beats the current one.

    python -m churn.train
"""
import argparse
import json
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import CATEGORICAL, NUMERIC, split

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results.json"
MODEL_NAME = "customer-churn"
CHAMPION = "champion"
CONTACT_SHARE = 0.2

CANDIDATES = {
    "logistic_regression": (LogisticRegression(max_iter=2000), {"tol": [1e-4, 1e-5], "fit_intercept": [True, False]}),
    "random_forest": (
        RandomForestClassifier(random_state=0, n_jobs=1),
        {"n_estimators": [200, 400], "min_samples_leaf": [2, 5, 10, 20], "max_features": ["sqrt", 0.3]},
    ),
    "gradient_boosting": (
        HistGradientBoostingClassifier(random_state=0),
        {"learning_rate": [0.02, 0.05, 0.1], "max_leaf_nodes": [7, 15, 31], "l2_regularization": [0, 1, 10],
         "max_iter": [100, 200, 300]},
    ),
}


def pipeline(model):
    return make_pipeline(
        make_column_transformer(
            (StandardScaler(), NUMERIC),
            (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ),
        model,
    )


def evaluate(model, features, target) -> dict[str, float]:
    probability = model.predict_proba(features)[:, 1]
    contacted = probability.argsort()[::-1][: int(len(target) * CONTACT_SHARE)]
    flagged = [0] * len(target)
    for i in contacted:
        flagged[i] = 1
    return {
        "roc_auc": roc_auc_score(target, probability),
        "average_precision": average_precision_score(target, probability),
        "brier": brier_score_loss(target, probability),
        "expected_churners": probability.sum(),
        "actual_churners": target.sum(),
        "precision_top20": precision_score(target, flagged),
        "recall_top20": recall_score(target, flagged),
    }


def champion():
    try:
        return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")
    except MlflowException:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=12, help="settings tried per model")
    args = parser.parse_args()

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(MODEL_NAME)
    x_train, x_test, y_train, y_test = split()
    folds = StratifiedKFold(5, shuffle=True, random_state=0)

    searches = {}
    for name, (model, grid) in CANDIDATES.items():
        space = {f"{type(model).__name__.lower()}__{key}": values for key, values in grid.items()}
        size = 1
        for values in space.values():
            size *= len(values)
        with mlflow.start_run(run_name=name):
            search = RandomizedSearchCV(
                pipeline(model), space, n_iter=min(args.iterations, size), scoring="roc_auc", cv=folds, random_state=0,
                n_jobs=-1,
            ).fit(x_train, y_train)
            mlflow.log_params(search.best_params_)
            mlflow.log_metric("cv_roc_auc", search.best_score_)
        searches[name] = search
        print(f"{name:20} cross-validated ROC AUC {search.best_score_:.4f}")

    # The test set is used once, for the model that cross-validation chose.
    best = max(searches, key=lambda name: searches[name].best_score_)
    model = searches[best].best_estimator_
    metrics = evaluate(model, x_test, y_test)
    current = champion()
    current_auc = evaluate(current, x_test, y_test)["roc_auc"] if current else None

    with mlflow.start_run(run_name=f"release-{best}"):
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(
            model, name="model", registered_model_name=MODEL_NAME, input_example=x_train.head(2),
            signature=infer_signature(x_train, model.predict_proba(x_train)[:, 1]), pyfunc_predict_fn="predict_proba",
            serialization_format="cloudpickle",
        )
        promoted = current_auc is None or metrics["roc_auc"] > current_auc
        if promoted:
            mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION, info.registered_model_version)

    report = {
        "customers": len(y_train) + len(y_test),
        "test_customers": len(y_test),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "cross_validated_roc_auc": {name: round(s.best_score_, 4) for name, s in searches.items()},
        "chosen": best,
        "test": {key: round(float(value), 4) for key, value in metrics.items()},
    }
    RESULTS.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("Promoted to champion." if promoted else f"Kept the current champion (ROC AUC {current_auc:.4f}).")


if __name__ == "__main__":
    main()
