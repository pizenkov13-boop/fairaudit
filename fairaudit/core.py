"""Core of fairaudit: what does it cost a lender to make decisions equal?

Rule: a loan is approved when predicted risk <= 1 / (1 + ratio).
Cost: an approved loan that defaults costs `ratio`; a rejected good loan costs 1.
"Equal approval": the group's approval rate is set equal to the approval rate
of everyone else under the base rule.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

DEFAULT_RATIOS = (1, 2, 3, 5, 10, 20)


def _cost(approved: np.ndarray, y: np.ndarray, ratio: float) -> float:
    bad_approved = np.sum(approved & (y == 1))
    good_rejected = np.sum(~approved & (y == 0))
    return ratio * bad_approved + good_rejected


def _decisions(risk, in_group, ratio):
    """Return (base_approved, equal_approved) boolean arrays."""
    t = 1.0 / (1.0 + ratio)
    base = risk <= t
    other_rate = base[~in_group].mean()
    equal = base.copy()
    idx = np.where(in_group)[0]
    n_app = int(round(other_rate * len(idx)))
    order = idx[np.argsort(risk[idx], kind="stable")]
    equal[idx] = False
    equal[order[:n_app]] = True
    return base, equal


def delta_per_100(risk, y, in_group, ratio):
    base, equal = _decisions(risk, in_group, ratio)
    n = len(y)
    return (_cost(equal, y, ratio) - _cost(base, y, ratio)) / n * 100


def gap(risk, y, in_group):
    """Real default rate minus mean model risk in the group (positive = model too optimistic)."""
    return float(y[in_group].mean() - risk[in_group].mean())


@dataclass
class SweepRow:
    ratio: float
    delta: float
    lo: float
    hi: float


@dataclass
class AuditResult:
    n_rows: int
    n_group: int
    n_other: int
    group_label: str
    ratio: float
    base_threshold: float
    base_cost_per_100: float
    equal_cost_per_100: float
    delta: float
    delta_ci: tuple
    gap: float
    gap_ci: tuple
    table: pd.DataFrame
    sweep: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    verdict: str = ""


def audit(df, group_col, group_value, y_col="default", risk_col="risk",
          ratio=5.0, n_boot=1000, seed=0, ratios=DEFAULT_RATIOS) -> AuditResult:
    for c in (group_col, y_col, risk_col):
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found. Columns: {list(df.columns)}")
    d = df[[group_col, y_col, risk_col]].dropna().copy()
    y = d[y_col].astype(int).to_numpy()
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError(f"'{y_col}' must contain only 0 and 1 (1 = defaulted).")
    risk = d[risk_col].astype(float).to_numpy()
    if risk.min() < 0 or risk.max() > 1:
        raise ValueError(f"'{risk_col}' must be a probability between 0 and 1.")
    in_group = (d[group_col].astype(str) == str(group_value)).to_numpy()
    n_g, n_o = int(in_group.sum()), int((~in_group).sum())
    if n_g < 20 or n_o < 20:
        raise ValueError(f"Each group needs at least 20 rows (group={n_g}, others={n_o}).")

    warnings = []
    if n_g < 100:
        warnings.append(f"The group has only {n_g} rows. Intervals are wide: read the result as a hint, not a proof.")
    if y[in_group].sum() < 10:
        warnings.append("Fewer than 10 defaults in the group. The estimate is very noisy.")

    rng = np.random.default_rng(seed)
    n = len(y)
    boots = {r: [] for r in set(ratios) | {ratio}}
    gaps = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yb, rb, gb = y[i], risk[i], in_group[i]
        if gb.sum() < 5 or (~gb).sum() < 5:
            continue
        for r in boots:
            boots[r].append(delta_per_100(rb, yb, gb, r))
        gaps.append(gap(rb, yb, gb))

    def ci(a):
        a = np.asarray(a)
        return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))

    point = delta_per_100(risk, y, in_group, ratio)
    base, equal = _decisions(risk, in_group, ratio)
    sweep = []
    for r in sorted(set(ratios) | {ratio}):
        lo, hi = ci(boots[r])
        sweep.append(SweepRow(r, delta_per_100(risk, y, in_group, r), lo, hi))

    g = gap(risk, y, in_group)
    g_ci = ci(gaps)
    d_ci = ci(boots[ratio])

    table = pd.DataFrame({
        "group": [str(group_value), "all others"],
        "rows": [n_g, n_o],
        "real default rate": [y[in_group].mean(), y[~in_group].mean()],
        "average model risk": [risk[in_group].mean(), risk[~in_group].mean()],
        "approval rate at base limit": [base[in_group].mean(), base[~in_group].mean()],
    }).round(3)

    if d_ci[0] > 0:
        v = (f"Making approval equal costs the lender about {point:+.2f} per 100 loans "
             f"(95% interval {d_ci[0]:+.2f} to {d_ci[1]:+.2f}). The interval stays above zero.")
    elif d_ci[1] < 0:
        v = (f"Making approval equal would SAVE about {-point:.2f} per 100 loans "
             f"(95% interval {d_ci[0]:+.2f} to {d_ci[1]:+.2f}).")
    else:
        v = (f"The measured change is {point:+.2f} per 100 loans, but the 95% interval "
             f"({d_ci[0]:+.2f} to {d_ci[1]:+.2f}) includes zero. This data cannot tell it from zero.")
    if g_ci[0] > 0:
        v += f" The model underestimates this group's risk (real minus model: {g:+.3f})."
    elif g_ci[1] < 0:
        v += f" The model overestimates this group's risk (real minus model: {g:+.3f})."

    return AuditResult(len(y), n_g, n_o, str(group_value), ratio, 1/(1+ratio),
                       _cost(base, y, ratio)/n*100, _cost(equal, y, ratio)/n*100,
                       point, d_ci, g, g_ci, table, sweep, warnings, v)
