"""Single-file HTML report with two charts (inline, no external files)."""
import base64, io, html
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _sweep_chart(res):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    xs = [str(int(r.ratio)) if float(r.ratio).is_integer() else str(r.ratio) for r in res.sweep]
    ys = [r.delta for r in res.sweep]
    err = [[r.delta - r.lo for r in res.sweep], [r.hi - r.delta for r in res.sweep]]
    ax.errorbar(range(len(xs)), ys, yerr=err, fmt="o-", color="#2F5D62", capsize=4)
    ax.axhline(0, color="#999", lw=1, ls="--")
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([f"{x} to 1" for x in xs])
    ax.set_xlabel("How much worse a bad loan is than a lost good loan")
    ax.set_ylabel("Extra cost per 100 loans")
    ax.set_title("Cost of equal approval at different cost ratios (95% interval)")
    return _png(fig)


def _risk_chart(res):
    t = res.table
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    labels = list(t["group"])
    w = 0.35
    ax.bar([i - w/2 for i in range(2)], t["average model risk"], w, label="Model risk", color="#8fb3b0")
    ax.bar([i + w/2 for i in range(2)], t["real default rate"], w, label="Real default rate", color="#1F3A4D")
    ax.set_xticks(range(2)); ax.set_xticklabels(labels)
    ax.set_ylabel("Rate"); ax.legend(frameon=False)
    ax.set_title("What the model expects vs what happened")
    return _png(fig)


def opportunity_text(res):
    if res.opportunity_delta is None:
        return "Equal opportunity: unavailable (no good borrowers in one population)."
    interval = res.opportunity_delta_ci
    if interval is None:
        return f"Equal opportunity: {res.opportunity_delta:+.2f} extra cost per 100 loans; interval unavailable."
    lo, hi = interval
    conclusion = "supports a cost" if lo > 0 else "supports savings" if hi < 0 else "cannot tell it from zero"
    return (f"Equal opportunity: {res.opportunity_delta:+.2f} extra cost per 100 loans "
            f"(95% interval {lo:+.2f} to {hi:+.2f}); {conclusion}.")


def fairness_comparison(res):
    e = html.escape
    eo = opportunity_text(res)
    detail = ""
    if res.opportunity_target is not None:
        detail = (f"<p>Good-borrower approval: target {res.opportunity_target:.3f}, "
                  f"achieved {res.opportunity_achieved:.3f} "
                  f"({res.opportunity_good_approved} of {res.opportunity_good_total}).</p>")
    warnings = "".join(f"<p>{e(w)}</p>" for w in res.opportunity_warnings)
    cost = "unavailable" if res.opportunity_cost_per_100 is None else f"{res.opportunity_cost_per_100:.2f}"
    ci = "unavailable" if res.opportunity_delta_ci is None else f"[{res.opportunity_delta_ci[0]:+.2f}, {res.opportunity_delta_ci[1]:+.2f}]"
    delta = "unavailable" if res.opportunity_delta is None else f"{res.opportunity_delta:+.2f}"
    return ("<h2>Two definitions of fairness</h2>"
            "<p>These are two different definitions of fairness; their costs can differ. "
            "Intervals below are for extra cost relative to the base rule, per 100 loans.</p>"
            "<table><tr><th>Definition</th><th>Total cost / 100</th><th>Extra cost / 100</th><th>95% interval for extra cost</th></tr>"
            f"<tr><td>Equal approval</td><td>{res.equal_cost_per_100:.2f}</td><td>{res.delta:+.2f}</td><td>[{res.delta_ci[0]:+.2f}, {res.delta_ci[1]:+.2f}]</td></tr>"
            f"<tr><td>Equal opportunity</td><td>{cost}</td><td>{delta}</td><td>{ci}</td></tr></table>"
            "<p>Equal approval matches the overall approval rate, rounded to a whole number of borrowers.</p>"
            "<p>Equal opportunity matches approval among good borrowers using the nearest attainable rate; "
            "equal scores stay together and equal-distance ties use the lower threshold. "
            "This retrospective calculation uses observed outcomes and is not a deployable outcome-aware decision rule.</p>"
            f"<p>{e(eo)}</p>{detail}{warnings}")


def build_html(res, title="The Price of Fairness: loan model audit", ratio_note=True):
    e = html.escape
    tbl = res.table.to_html(index=False, border=0)
    warn = "".join(f"<li>{e(w)}</li>" for w in res.warnings) or "<li>No size warnings.</li>"
    s1, s2 = _sweep_chart(res), _risk_chart(res)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{e(title)}</title>
<style>body{{font-family:system-ui,sans-serif;background:#F6F3EC;color:#1F3A4D;max-width:780px;margin:32px auto;padding:0 16px;line-height:1.5}}
h1,h2{{color:#2F5D62}}table{{border-collapse:collapse;width:100%}}td,th{{padding:6px 10px;border-bottom:1px solid #ddd;text-align:left}}
.box{{background:#fff;border-radius:10px;padding:14px 18px;margin:14px 0}}img{{max-width:100%}}small{{color:#555}}</style></head><body>
<h1>{e(title)}</h1>
<p><small>Group audited: <b>{e(res.group_label)}</b> &middot; {res.n_rows} loans &middot; cost ratio {res.ratio:g} to 1 (reject if risk &gt; {res.base_threshold:.2f})</small></p>
<div class="box"><h2>Result</h2><p>{e(res.verdict)}</p>
<p>Cost per 100 loans: base rule <b>{res.base_cost_per_100:.1f}</b>, equal approval <b>{res.equal_cost_per_100:.1f}</b>.</p></div>
{fairness_comparison(res)}
<h2>Groups</h2>{tbl}
<img src="data:image/png;base64,{s2}" alt="model risk vs real default rate">
<h2>Does the answer depend on the cost ratio?</h2>
<img src="data:image/png;base64,{s1}" alt="cost of equal approval by cost ratio">
<p><small>If the bars cross the dashed zero line, the data cannot tell the effect from zero at that ratio.</small></p>
<h2>Warnings</h2><ul>{warn}</ul>
<h2>Limits</h2><ul>
<li>The cost ratio is an assumption, not a measurement. Check it with your own numbers.</li>
<li>"Equal approval" means the group gets the same approval rate as everyone else. It is one definition of fairness, not the only one.</li>
<li>This is a pattern in one dataset, not a rule. It is a decision-support tool, not legal advice.</li></ul>
</body></html>"""
