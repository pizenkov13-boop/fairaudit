# The Price of Fairness: Auditing a Loan Model

![tests](https://github.com/pizenkov13-boop/fairaudit/actions/workflows/tests.yml/badge.svg)

Python package and command: fairaudit

A small open-source tool that audits a loan model. You give it a table of past loans with the model's risk
score, and it tells you **how much money it costs the lender to treat one group (for example, borrowers under 25)
the same as everyone else**, with 95% intervals and a downloadable report.

Started at the Veritas AI International High School Hackathon 2026 (AI + Finance track), where the project
received the **High Honors Award**. After the hackathon it was rebuilt as a standalone tool (v0.2).

**Live demo:** https://huggingface.co/spaces/hyrezyxx/loan-fairness-demo

## The question
A bank's model says yes to young borrowers less often. Is that unfair, or just correct risk pricing?
Instead of arguing, fairaudit measures: *if we force equal approval, what happens to the lender's cost?*

## How it works
- A loan is approved when predicted risk <= 1 / (1 + r), where r is how much worse a bad loan is than a lost good loan.
- "Equal approval" sets the group's approval rate equal to everyone else's.
- The tool reports the extra cost per 100 loans, a 95% bootstrap interval, and the gap between real default rate
  and model risk in the group.
- It repeats this for r = 1, 2, 3, 5, 10, 20, so the answer does not hide behind one assumed ratio.

## Use it
The PyPI package is called `price-of-fairness`. The Python module and the command are called `fairaudit` (`import fairaudit`). To install the newest code from GitHub instead: `pip install git+https://github.com/pizenkov13-boop/fairaudit`.

```bash
pip install price-of-fairness
fairaudit loans.csv --group-col group --group-value young --ratio 5 --out report.html
```
```python
import pandas as pd
from fairaudit import audit, build_html
res = audit(pd.read_csv("loans.csv"), "group", "young", "default", "risk", ratio=5)
print(res.verdict)
open("report.html", "w").write(build_html(res))
```
Input columns: a group column, `default` (1 = defaulted), `risk` (model probability, 0 to 1). Run the web app with `python app.py`.

## What we found (German Credit)

Using the attached UCI German Credit data, age was excluded from model features and used only to define young borrowers (age < 25). We trained one-hot/scaled logistic regression on stratified 80/20 splits.

At a cost ratio of 5 to 1, equal approval increased measured cost in **23 of 30 splits** (random states 0 through 29). Average extra cost was **4.716666666666667 per 100 loans**. Across splits, young borrowers had average predicted risk **0.37264156800208303** and average observed default rate **0.42888785655021283**. These are unweighted averages across splits.

For the reference split (random state 42), extra cost was **-0.5 per 100 loans**, with a 95% bootstrap interval **[-4.5, 10.012499999999989]**. The interval includes zero.

See [the full output](examples/results.txt), [test predictions](examples/german_audit.csv), [HTML report](examples/german_audit.html) and [all split metrics](examples/split_results.csv). Intervals use 1000 bootstrap samples with the package default seed 0. Costs are measured in the rejected-good-loan cost unit, not a currency amount.

## Two definitions of fairness

**Equal approval (EA)** matches the overall approval rate of the other borrowers, using the existing whole-borrower rounding rule.
**Equal opportunity for good borrowers (EO)** matches the approval rate among borrowers who did not default. It uses the **nearest attainable rate** with a single `risk <= limit` threshold. Equal scores stay together; equally close choices use the lower threshold.

These are different definitions of fairness, and their costs can differ. The report shows the target and achieved good-borrower approval rates and the approved/total good counts. With fewer than 30 good borrowers in the group it warns: "few good borrowers in this group, the equal-opportunity result is rough". If either population has no good borrowers, EO is unavailable; bootstrap samples with this problem are excluded only from the EO interval and reported separately.

Both costs use the same units per 100 loans. Positive extra cost means more cost than the base rule; negative means savings. The new comparison is retrospective: it uses observed defaults to estimate the policy and is not a deployable rule with access to future outcomes.

## Results across two datasets (5-fold cross-validation)

v0.4 runs German and Taiwan only. GMSC was not run in v0.3 and is not run in v0.4: dataset not downloaded.
All numerical entries below are copied verbatim from [crossval_summary.csv](results/crossval_summary.csv).
Costs are in the rejected-good-loan cost unit per 100 loans, not a currency amount.

**Age rule for both datasets: young = age under 25 (`age < 25`); age 25 is in `25plus`.**
For German, the original saved demo and the historical example-generation script use this same strict rule.
There are 149 German rows under 25 and 41 exactly age 25; 190 would be the different rule `age <= 25`.
The earlier reference test split has 39 rows under 25 (44 would be age 25 or younger).
The v0.4 experiments use this same rule; all earlier equal-approval per-seed metrics were verified unchanged.
See [the age-rule verification and earlier/current comparison](results/age_rule_check.txt).

| Dataset | Young rows | Seeds | EA cost > 0 | EA CI > 0 | EA mean extra cost / 100 | EO cost > 0 | EO CI > 0 | EO mean extra cost / 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| german | 149 | 30 | 30 | 18 | 4.0633333333333335 | 30 | 0 | 2.67 |
| taiwan | 2685 | 30 | 0 | 0 | -0.40922222222222226 | 0 | 0 | -0.3857777777777777 |
| gmsc |  |  |  |  |  |  |  |  |

EA and EO columns above refer to equal approval and equal opportunity respectively. GMSC numeric cells are intentionally empty. Young means **age under 25** for both datasets.

Interpretations below refer to the pooled seed-0 out-of-fold predictions at cost ratio 5.
An interval crossing zero means the data cannot tell; it does not prove zero cost.

| Dataset | Seed 0 extra cost | Seed 0 95% low | Seed 0 95% high | Seed 0 interpretation |
| --- | --- | --- | --- | --- |
| german | 3.4000000000000004 | 0.08500000000000033 | 7.012500000000004 | supports a cost |
| taiwan | -0.4 | -0.6808333333333333 | -0.06991666666666664 | supports savings |
| gmsc |  |  |  | not run in v0.4 |

- German: the seed-0 interval supports a cost of equal approval; 18 of 30 repeats have an interval fully above zero.
- Taiwan: the seed-0 interval supports savings rather than an added cost at this ratio; 23 of 30 repeats have an interval fully below zero.
- GMSC: not run in v0.4 because the dataset was not downloaded; no conclusion or numerical result is reported.

Any earlier GMSC result from the hackathon notebook is an earlier hackathon result, **not reproduced in v0.3**. No GMSC notebook numbers are included in these cross-validation tables.

### Reproduce v0.4

Put the original UCI `german.data` and `default of credit card clients.xls` in `data/` (ignored by Git). Taiwan uses its second row as the column header. No raw datasets are committed.

```bash
pip install -e ".[experiments]"
python examples/run_crossval.py
```

Each repeat uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)` and `cross_val_predict(method="predict_proba")` on all rows, with seeds 0 through 29. Every row receives an out-of-fold risk. Age is excluded from features and only defines `young` (age < 25) versus `25plus`.

Median/mode imputation is fitted inside each training fold, followed by `OneHotEncoder(handle_unknown="ignore")`, `StandardScaler`, and `LogisticRegression(max_iter=1000)`. German uses the original numeric/categorical attribute definitions. Taiwan excludes `ID`; `SEX`, `EDUCATION`, and `MARRIAGE` are categorical, repayment status codes are ordinal numeric, and the remaining non-age attributes are numeric. Original category codes are retained.

Both definitions use the same bootstrap row samples with `ratio=5`, `n_boot=200`, and bootstrap seed 0 for each repeat. A sweep over ratios 1, 2, 3, 5, 10, and 20 is printed once per dataset for the pooled seed-0 predictions. HTML reports also use those seed-0 predictions. Dataset sizes are unchanged; no subsampling is used for German or Taiwan. GMSC is skipped, so its proposed subsampling experiment was not run.

These repeats reuse the same observations and are not independent replications. Bootstrap intervals condition on fixed out-of-fold predictions; they do not capture model refitting uncertainty. The reported counts measure sensitivity to fold assignments, not independent confirmations of an effect. Averaging the real default rate across seeds leaves the same full-dataset young-group rate.

See [complete output and sweeps](results/crossval_results.txt), [German seed metrics](results/german_crossval_seeds.csv), [Taiwan seed metrics](results/taiwan_crossval_seeds.csv), [German HTML report](examples/german_report_cv.html), and [Taiwan HTML report](examples/taiwan_report_cv.html).

## Limits (read this)
- The cost ratio is an assumption, not a measurement.
- Small groups give wide intervals. The tool warns below 100 rows.
- Equal approval is one definition of fairness among several. This is a pattern in data, not a rule, and not legal advice.
- Other features may act as age proxies; removing age alone does not establish fairness.
- Bootstrap intervals resample test rows with fixed predictions; they do not capture model refitting uncertainty. The splits reuse the same dataset.
- Equal approval is rounded to a whole number of approvals, so achieved rates may differ slightly.

## Tests
`pip install pytest && pytest`

## License
MIT
