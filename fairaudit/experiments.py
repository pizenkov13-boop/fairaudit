"""Reproducible out-of-fold experiments; the audit implementation is unchanged."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .core import DEFAULT_RATIOS, audit


@dataclass
class Dataset:
    name: str
    features: pd.DataFrame
    target: pd.Series
    groups: np.ndarray
    categorical: list[str]
    numeric: list[str]


def load_dataset(name: str, data_dir: Path) -> Dataset:
    """Read the original local UCI files; reject unexpected schema/targets."""
    if name == "german":
        raw = pd.read_csv(data_dir / "german.data", sep=" ", header=None)
        if raw.shape != (1000, 21):
            raise ValueError(f"Unexpected German shape: {raw.shape}")
        raw.columns = [f"A{i}" for i in range(1, 21)] + ["target"]
        if set(raw.target.unique()) != {1, 2}:
            raise ValueError(f"Unexpected German target: {raw.target.unique()}")
        age = raw.A13
        y = (raw.target == 2).astype(int)
        x = raw.drop(columns=["A13", "target"])
        numeric = ["A2", "A5", "A8", "A11", "A16", "A18"]
        categorical = [c for c in x if c not in numeric]
    elif name == "taiwan":
        raw = pd.read_excel(data_dir / "default of credit card clients.xls", header=1)
        expected = (["ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
                    + ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
                    + [f"BILL_AMT{i}" for i in range(1, 7)]
                    + [f"PAY_AMT{i}" for i in range(1, 7)]
                    + ["default payment next month"])
        if raw.shape != (30000, 25) or raw.columns.tolist() != expected:
            raise ValueError(f"Unexpected Taiwan schema: {raw.shape}, {raw.columns.tolist()}")
        y = raw["default payment next month"]
        if set(y.unique()) != {0, 1}:
            raise ValueError(f"Unexpected Taiwan target: {y.unique()}")
        age = raw.AGE
        x = raw.drop(columns=["ID", "AGE", "default payment next month"])
        categorical = ["SEX", "EDUCATION", "MARRIAGE"]
        numeric = [c for c in x if c not in categorical]
    else:
        raise ValueError(f"Dataset not implemented in v0.3: {name}")
    if age.isna().any() or y.isna().any():
        raise ValueError(f"{name}: missing age or target; cannot define the audit population")
    x = x.copy()
    for column in numeric:
        x[column] = pd.to_numeric(x[column], errors="raise")
    # Numeric category codes are nominal for these three Taiwan fields.
    # Preserve missing entries so the fold-local mode imputer handles them.
    for column in categorical:
        x[column] = x[column].map(lambda v: str(v) if pd.notna(v) else np.nan)
    return Dataset(name, x, y.astype(int), np.where(age < 25, "young", "25plus"),
                   categorical, numeric)


def make_model(dataset: Dataset, seed: int) -> Pipeline:
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return Pipeline([
        ("prepare", ColumnTransformer([
            ("categorical", categorical, dataset.categorical),
            ("numeric", numeric, dataset.numeric),
        ])),
        ("model", LogisticRegression(max_iter=1000, random_state=seed)),
    ])


def run_seed(dataset: Dataset, seed: int):
    """One prediction per row, from a model that did not train on that row."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        risk = cross_val_predict(make_model(dataset, seed), dataset.features,
                                 dataset.target, cv=cv, method="predict_proba")[:, 1]
    if caught:
        messages = "\n".join(f"{w.category.__name__}: {w.message}" for w in caught)
        raise RuntimeError(f"{dataset.name} seed {seed}: model emitted warnings; stopped:\n{messages}")
    if not np.isfinite(risk).all() or len(risk) != len(dataset.target):
        raise ValueError(f"{dataset.name} seed {seed}: invalid out-of-fold predictions")
    frame = pd.DataFrame({"group": dataset.groups, "default": dataset.target.to_numpy(),
                          "risk": risk})
    result = audit(frame, "group", "young", "default", "risk", ratio=5, n_boot=200,
                   seed=0, ratios=DEFAULT_RATIOS if seed == 0 else (5,))
    young = dataset.groups == "young"
    metrics = dict(seed=seed, extra_cost=result.delta, lo=result.delta_ci[0],
                   hi=result.delta_ci[1], gap=result.gap,
                   model_risk=float(risk[young].mean()),
                   real_default=float(dataset.target.to_numpy()[young].mean()))
    metrics.update(opportunity_extra_cost=result.opportunity_delta,
                   opportunity_lo=result.opportunity_delta_ci[0],
                   opportunity_hi=result.opportunity_delta_ci[1],
                   opportunity_target=result.opportunity_target,
                   opportunity_achieved=result.opportunity_achieved)
    return metrics, result


def summarize(dataset: Dataset, metrics: list[dict], seed_zero) -> dict:
    table = pd.DataFrame(metrics)
    lo, hi = seed_zero.delta_ci
    interpretation = "supports a cost" if lo > 0 else (
        "supports savings" if hi < 0 else "cannot tell")
    return dict(dataset=dataset.name, status="run", reason="", rows=len(dataset.target),
                young_rows=int((dataset.groups == "young").sum()), seeds=len(table),
                positive_cost_seeds=int((table.extra_cost > 0).sum()),
                ci_above_zero_seeds=int((table.lo > 0).sum()),
                mean_extra_cost=float(table.extra_cost.mean()),
                mean_model_risk=float(table.model_risk.mean()),
                mean_real_default=float(table.real_default.mean()),
                seed0_extra_cost=seed_zero.delta, seed0_lo=lo, seed0_hi=hi,
                interpretation=interpretation,
                opportunity_positive_cost_seeds=int((table.opportunity_extra_cost > 0).sum()),
                opportunity_ci_above_zero_seeds=int((table.opportunity_lo > 0).sum()),
                opportunity_mean_extra_cost=float(table.opportunity_extra_cost.mean()))
