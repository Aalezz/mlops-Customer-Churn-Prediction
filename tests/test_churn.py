import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn.data import CATEGORICAL, NUMERIC, PATH, load, split
from churn.monitor import THRESHOLD, drift
from churn.train import RESULTS, ROOT


def test_blank_total_charges_are_customers_not_billed_yet():
    raw = pd.read_csv(PATH)
    features, target = load()
    blank = raw["TotalCharges"].str.strip() == ""
    assert blank.sum() == 11 and (raw.loc[blank, "tenure"] == 0).all()
    assert not features.isna().any().any()
    assert len(features) == len(target) == 7043


def test_split_is_stable_and_keeps_the_churn_rate():
    x_train, x_test, y_train, y_test = split()
    assert not set(x_train.index) & set(x_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert split()[1].equals(x_test)


def test_same_population_has_no_drift_and_a_changed_one_does():
    x_train, x_test, *_ = split()
    assert max(drift(x_train, x_test).values()) < 0.1
    changed = x_test.assign(Contract="Two year", MonthlyCharges=x_test["MonthlyCharges"] * 1.5)
    shifted = {column for column, score in drift(x_train, changed).items() if score > THRESHOLD}
    assert shifted == {"Contract", "MonthlyCharges"}


@pytest.fixture(scope="module")
def client():
    if not (ROOT / "mlflow.db").exists():
        pytest.skip("run `python -m churn.train` first")
    from churn.serve import app

    with TestClient(app) as test_client:
        yield test_client


def test_api_matches_the_reported_result(client):
    _, x_test, _, y_test = split()
    raw = pd.read_csv(PATH).loc[x_test.index, NUMERIC + CATEGORICAL]
    raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0)
    body = client.post("/predict", json=json.loads(raw.to_json(orient="records"))).json()

    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(y_test, body["churn_probability"]) == pytest.approx(
        json.loads(RESULTS.read_text())["test"]["roc_auc"], abs=0.002
    )


def test_api_rejects_unknown_values(client):
    customer = json.loads((ROOT / "example.json").read_text())[0]
    assert client.post("/predict", json=[customer]).status_code == 200
    assert client.post("/predict", json=[{**customer, "Contract": "Weekly"}]).status_code == 422
    assert client.post("/predict", json=[]).json()["churn_probability"] == []
