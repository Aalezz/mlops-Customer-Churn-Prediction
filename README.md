# Customer Churn Prediction with MLflow

Predicts which telecom customers are about to leave, and covers the whole path: training, experiment tracking, model registry, prediction API and drift check.

**[Open the retention planner](https://aalezz.github.io/demos/churn/)**, in Arabic and English. Upload a customer file and see who to contact first, why each customer may leave, and the expected gain after the cost of contact. The file stays on your device.

## Results

7,043 customers from the [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) data. The test set is 1,409 customers used only once, after the model was chosen.

| Model | ROC AUC, 5-fold cross-validation |
|---|---|
| Logistic regression | 0.846 |
| Random forest | 0.848 |
| **Gradient boosting (chosen)** | **0.848** |

| Chosen model on the test set | |
|---|---|
| ROC AUC | **0.847** |
| Average precision | 0.661 (0.265 for random guessing) |
| Customers expected to leave / who really left | **375 / 374** |
| Churners found by contacting the riskiest 20% | **51%** |
| Contacted customers who would have left | 68% |

The three models are nearly equal. Logistic regression would be a reasonable choice if you need to explain each prediction.

## Run it

```bash
pip install -r requirements.txt
python -m churn.train                       # train, track and register
mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare runs at localhost:5000
uvicorn churn.serve:app                     # prediction API at localhost:8000/docs

curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @example.json
python -m churn.monitor new_customers.csv   # drift check
```

## How it works

- **Training** (`churn/train.py`) tunes each model by cross-validation on the training part only. All preprocessing is inside the saved model, so training and serving cannot differ.
- **Registry.** A new version gets the `champion` alias only if it scores higher than the current champion on the test set.
- **API** (`churn/serve.py`) loads the champion and rejects values the model has never seen.
- **Monitoring** (`churn/monitor.py`) compares new customers with the training data, column by column, and exits with an error when one has shifted. It can run on a schedule.

- **Retention planner** (`demo/`) is a static page that runs the exported model in the browser. It checks the uploaded file, explains each score by swapping groups of columns with those of 16 training customers, and ranks customers by `risk x success rate x months x monthly bill - cost`. The user sets the cost, success rate and months; the model does not measure them. `python -m churn.export_demo` updates it after training.

Tests check the data handling, the drift check, that the API gives the same score as reported here, and that the demo page gives the same scores as the API's model. CI retrains the model on every pull request.

## Limits

- The data is a public sample with no dates, so the test does not show how the model would do on future customers.
- Comparing many new versions on the same test set slowly makes its score too optimistic. With real data, use a fresh test period each time.

## Author

Alezz Aldumaini · [Portfolio](https://aalezz.github.io)
