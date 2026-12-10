# Changelog

## v0.3 - 2026-12-10: cross-validated results on German and Taiwan

- Add reproducible 5-fold stratified out-of-fold predictions for all German and Taiwan rows, repeated with seeds 0 through 29.
- Fit median/mode imputation, one-hot encoding, scaling, and logistic regression within each training fold; exclude age from features.
- Reuse the unchanged audit with cost ratio 5 and 200 bootstrap samples. Save per-seed metrics, a summary, complete console output, and seed-0 HTML reports.
- GMSC: not run in v0.3; dataset not downloaded. Earlier hackathon-notebook findings are not reproduced here.
- Keep raw datasets local in the ignored data/ directory. Preserve the earlier German 80/20 split results.
- No changes to core.py, report.py, existing tests, or audit calculations.
