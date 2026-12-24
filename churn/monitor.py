"""Compare new customers with the training data and flag columns whose distribution has shifted.

    python -m churn.monitor new_customers.csv

Exits with status 1 when any column's population stability index (PSI) is above 0.2.
"""
import sys

import numpy as np
import pandas as pd

from churn.data import NUMERIC, clean, split

THRESHOLD = 0.2


def psi(reference: pd.Series, current: pd.Series) -> float:
    """Population stability index. Below 0.1 is stable; above 0.2 is a clear shift."""
    if reference.name in NUMERIC:
        edges = np.unique(reference.quantile(np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        reference, current = pd.cut(reference, edges), pd.cut(current, edges)
    before = reference.value_counts(normalize=True)
    after = current.value_counts(normalize=True)
    before, after = before.align(after, fill_value=0)
    before, after = before.clip(lower=1e-4), after.clip(lower=1e-4)
    return float(((after - before) * np.log(after / before)).sum())


def drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, float]:
    scores = {column: psi(reference[column], current[column]) for column in reference}
    return dict(sorted(scores.items(), key=lambda item: -item[1]))


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m churn.monitor new_customers.csv")
    reference, *_ = split()
    scores = drift(reference, clean(pd.read_csv(sys.argv[1])))
    for column, score in scores.items():
        print(f"{column:18} {score:6.3f} {'SHIFTED' if score > THRESHOLD else ''}")
    raise SystemExit(int(max(scores.values()) > THRESHOLD))


if __name__ == "__main__":
    main()
