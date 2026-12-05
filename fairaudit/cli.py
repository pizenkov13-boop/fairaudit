import argparse, pandas as pd
from .core import audit
from .report import build_html


def main(argv=None):
    p = argparse.ArgumentParser(prog="fairaudit", description="Audit what equal approval costs a lender.")
    p.add_argument("csv")
    p.add_argument("--group-col", default="group")
    p.add_argument("--group-value", required=True)
    p.add_argument("--default-col", default="default")
    p.add_argument("--risk-col", default="risk")
    p.add_argument("--ratio", type=float, default=5.0)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--out", default="fairaudit_report.html")
    a = p.parse_args(argv)
    res = audit(pd.read_csv(a.csv), a.group_col, a.group_value, a.default_col, a.risk_col, a.ratio, a.boot)
    open(a.out, "w", encoding="utf-8").write(build_html(res))
    print(res.verdict)
    for w in res.warnings:
        print("WARNING:", w)
    print("Report:", a.out)


if __name__ == "__main__":
    main()
