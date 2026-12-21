# Changelog

## v0.5 - 2026-12-21: PyPI package and CI

- Publish on PyPI as `price-of-fairness` (the name `fairaudit` is taken by another project). The Python module and the command are still `fairaudit`.
- Add GitHub Actions tests (pytest on Python 3.10, 3.11, 3.12).
- No changes to calculations, results or tests.

## v0.4 - 2026-12-17: equal-opportunity definition

- Add nearest attainable good-borrower approval matching, with lower-threshold tie breaking and equal-score blocks.
- Preserve all existing equal-approval metrics, defaults, warnings and verdicts.
- Add EO costs, bootstrap intervals and sweeps, target/achieved rates and small-good-group warnings.
- Compare both definitions in the report and app; repeat German/Taiwan experiments with the same 30 seeds. GMSC remains unavailable.
- Add tests for differing policies, tiny and missing good populations, ties and new result fields.


## v0.3 - 2026-12-10: cross-validated results on German and Taiwan

- Add reproducible 5-fold stratified out-of-fold predictions for all German and Taiwan rows, repeated with seeds 0 through 29.
- Fit median/mode imputation, one-hot encoding, scaling, and logistic regression within each training fold; exclude age from features.
- Reuse the unchanged audit with cost ratio 5 and 200 bootstrap samples. Save per-seed metrics, a summary, complete console output, and seed-0 HTML reports.
- GMSC: not run in v0.3; dataset not downloaded. Earlier hackathon-notebook findings are not reproduced here.
- Keep raw datasets local in the ignored data/ directory. Preserve the earlier German 80/20 split results.
- No changes to core.py, report.py, existing tests, or audit calculations.
