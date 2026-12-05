import numpy as np, pandas as pd, pytest
from fairaudit import audit, build_html


def make(n=2000, young=300, bias=0.0, seed=1):
    rng = np.random.default_rng(seed)
    g = np.array(["young"] * young + ["old"] * (n - young))
    true_p = np.where(g == "young", 0.30, 0.20) * rng.uniform(0.5, 1.5, n)
    true_p = np.clip(true_p, 0.01, 0.95)
    y = (rng.uniform(size=n) < true_p).astype(int)
    risk = np.clip(true_p - np.where(g == "young", bias, 0) + rng.normal(0, 0.03, n), 0.001, 0.999)
    return pd.DataFrame({"group": g, "default": y, "risk": risk})


def test_perfect_equal_when_rates_same():
    df = make(young=1000, bias=0)  # half/half, same dist -> small delta
    r = audit(df, "group", "young", n_boot=200)
    assert r.n_group == 1000 and r.n_other == 1000


def test_underestimation_detected():
    r = audit(make(n=4000, young=800, bias=0.12), "group", "young", n_boot=300)
    assert r.gap > 0.05 and r.gap_ci[0] > 0
    assert "underestimates" in r.verdict


def test_small_group_warns():
    r = audit(make(young=40), "group", "young", n_boot=100)
    assert r.warnings


def test_errors():
    df = make()
    with pytest.raises(ValueError):
        audit(df, "nope", "young")
    with pytest.raises(ValueError):
        audit(df.assign(risk=df.risk * 5), "group", "young")
    with pytest.raises(ValueError):
        audit(df[df.group == "old"].head(500).assign(group="young").pipe(lambda d: pd.concat([d, d.head(5).assign(group="x")])), "group", "young")


def test_report_html():
    r = audit(make(), "group", "young", n_boot=100)
    h = build_html(r)
    assert "<img" in h and "Limits" in h and r.verdict[:20] in h


def test_sweep_has_all_ratios():
    r = audit(make(), "group", "young", n_boot=100)
    assert [s.ratio for s in r.sweep] == [1, 2, 3, 5, 10, 20]
    assert all(s.lo <= s.hi for s in r.sweep)
