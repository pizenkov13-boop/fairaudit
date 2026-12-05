# The Price of Fairness: Auditing a Loan Model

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
```bash
pip install git+https://github.com/pizenkov13-boop/fairaudit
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
