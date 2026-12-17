import numpy as np
import pandas as pd
import pytest
from fairaudit import audit, build_html
from fairaudit.core import opportunity_decisions


def population():
    # Others approve all good and no defaults. Young defaults rank below goods.
    return pd.DataFrame({"group": ["young"]*40+["other"]*40,
                         "default": [1]*20+[0]*20+[0]*20+[1]*20,
                         "risk": [.05]*20+[.8]*20+[.1]*20+[.9]*20})


def test_definitions_differ_and_fields_present():
    r = audit(population(), "group", "young", n_boot=50)
    assert r.delta == 0
    assert r.opportunity_delta == -25
    assert r.opportunity_cost_per_100 == 125
    assert r.opportunity_delta_ci[0] <= r.opportunity_delta_ci[1]
    assert r.opportunity_target == r.opportunity_achieved == 1
    assert r.opportunity_good_approved == r.opportunity_good_total == 20
    assert [s.ratio for s in r.opportunity_sweep] == [1, 2, 3, 5, 10, 20]
    assert r.opportunity_warnings
    assert "target 1.000, achieved 1.000 (20 of 20)" in build_html(r)


def test_tiny_good_population_and_undefined_bootstraps():
    d = population()
    d.loc[:38, "default"] = 1  # one good young borrower
    r = audit(d, "group", "young", n_boot=50)
    assert r.opportunity_good_total == 1
    assert 0 < r.opportunity_bootstrap_samples < 50
    assert any("few good borrowers" in w for w in r.opportunity_warnings)
    d.loc[:39, "default"] = 1
    r = audit(d, "group", "young", n_boot=50)
    assert r.opportunity_delta is None and r.opportunity_target is None
    assert "unavailable" in build_html(r)
    with pytest.raises(ValueError, match="at least 20"):
        audit(pd.concat([d.iloc[:5], d.iloc[40:]]), "group", "young", n_boot=5)


def test_nearest_rate_ties_lower_and_equal_scores_stay_together():
    risk = np.array([.1, .2, .3, .4, .1, .8])
    y = np.zeros(6, dtype=int)
    group = np.array([True]*4+[False]*2)
    p = opportunity_decisions(risk, y, group, 5)
    assert p[2] == .2 and p[3] == p[4] == .5
    # Target 1/2, attainable rates 0, 1/4, 3/4, 1: prefer 1/4.
    risk[:4] = [.1, .2, .2, .4]
    p = opportunity_decisions(risk, y, group, 5)
    assert p[2] == .1 and p[4] == .25 and p[5] == 1

