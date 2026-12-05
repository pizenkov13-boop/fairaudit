"""Builds examples/german_audit.csv from the real UCI German Credit data (id 144).
Age is NOT used by the model. It is kept only to define the group (under 25).
Run:  pip install ucimlrepo scikit-learn   then   python examples/make_german_example.py
"""
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ds = fetch_ucirepo(id=144)
X, y = ds.data.features.copy(), (ds.data.targets.iloc[:, 0] == 2).astype(int)  # 1 = bad loan
age = X["Attribute13"]
X = X.drop(columns=["Attribute13"])
Xtr, Xte, ytr, yte, _, age_te = train_test_split(X, y, age, test_size=0.2, stratify=y, random_state=42)
cat = X.select_dtypes(exclude="number").columns
num = X.select_dtypes(include="number").columns
model = Pipeline([("p", ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                                           ("n", StandardScaler(), num)])),
                  ("m", LogisticRegression(max_iter=1000))]).fit(Xtr, ytr)
out = pd.DataFrame({"group": (age_te < 25).map({True: "young", False: "25plus"}).values,
                    "default": yte.values, "risk": model.predict_proba(Xte)[:, 1]})
out.to_csv("examples/german_audit.csv", index=False)
print(out.groupby("group").agg(rows=("default", "size"), real=("default", "mean"), model=("risk", "mean")))
