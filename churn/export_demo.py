"""Export the champion model and a sample of customers, so the demo page can run in the browser.

    python -m churn.export_demo
"""
import json

import mlflow
import pandas as pd

from churn.data import CATEGORICAL, NUMERIC, PATH, split
from churn.train import CHAMPION, MODEL_NAME, ROOT

OUTPUT = ROOT / "demo" / "model.json"
SAMPLE = ROOT / "demo" / "sample.csv"
SAMPLE_SIZE = 300
BACKGROUND_SIZE = 16


def export(model) -> dict:
    columns, booster = model[0], model[-1]
    if not hasattr(booster, "_predictors"):
        raise SystemExit("The demo page supports gradient boosting only, and the champion is another model.")
    scaler, encoder = columns.transformers_[0][1], columns.transformers_[1][1]
    trees = []
    for (predictor,) in booster._predictors:
        # Each node is [feature, threshold, left, right]; a leaf is [value].
        trees.append([
            [round(float(n["value"]), 6)] if n["is_leaf"]
            else [int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"])]
            for n in predictor.nodes
        ])
    x_train, x_test, _, _ = split()
    scores = sorted(float(p) for p in model.predict_proba(x_test)[:, 1])
    return {
        "numeric": [
            {"name": name, "mean": float(mean), "scale": float(scale)}
            for name, mean, scale in zip(NUMERIC, scaler.mean_, scaler.scale_, strict=True)
        ],
        "categorical": [
            {"name": name, "values": values.tolist()}
            for name, values in zip(CATEGORICAL, encoder.categories_, strict=True)
        ],
        "baseline": float(booster._baseline_prediction[0, 0]),
        "trees": trees,
        # Scores of the test customers at each percentile, to place a new customer among them.
        "percentiles": [round(scores[min(len(scores) - 1, i * len(scores) // 100)], 4) for i in range(101)],
        # Training customers to compare with when explaining a score.
        "background": json.loads(x_train.sample(BACKGROUND_SIZE, random_state=0).to_json(orient="records")),
    }


def main() -> None:
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")
    OUTPUT.write_text(json.dumps(export(model), separators=(",", ":")) + "\n")
    # Customers the model has not seen, without the answer.
    _, x_test, _, _ = split()
    pd.read_csv(PATH).loc[x_test.sample(SAMPLE_SIZE, random_state=0).index].drop(columns="Churn").to_csv(SAMPLE, index=False)
    print(f"Wrote {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
