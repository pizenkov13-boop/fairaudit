"""The Price of Fairness: one-screen app. Run: python app.py"""
import os
import tempfile
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from fairaudit import audit, build_html
from fairaudit.report import opportunity_text
import html

EXAMPLE = "examples/german_audit.csv"
GROUP_NAMES = ("group", "age_group", "segment", "sensitive")
Y_NAMES = ("default", "target", "bad", "y", "defaulted", "label")
RISK_NAMES = ("risk", "prob", "proba", "score", "pd", "p_default")


def _pick(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def detect(df):
    """Guess the three columns and the group value to audit."""
    g, y, r = _pick(df.columns, GROUP_NAMES), _pick(df.columns, Y_NAMES), _pick(df.columns, RISK_NAMES)
    vals, val = [], None
    if g is not None:
        counts = df[g].astype(str).value_counts()
        vals = list(counts.index)
        val = "young" if "young" in vals else counts.index[-1]
    return g, y, r, vals, val


def plain_verdict(res):
    lo, hi, d = res.delta_ci[0], res.delta_ci[1], res.delta
    if lo > 0:
        return ("bad", "Equal approval costs the lender money",
                f"About {d:.1f} extra per 100 loans (95% range {lo:+.1f} to {hi:+.1f}).")
    if hi < 0:
        return ("good", "Equal approval would save money",
                f"About {-d:.1f} saved per 100 loans (95% range {lo:+.1f} to {hi:+.1f}).")
    return ("neutral", "This data cannot tell yet",
            f"The measured change is {d:+.1f} per 100 loans, but the 95% range ({lo:+.1f} to {hi:+.1f}) includes zero.")


def card_html(res):
    kind, head, sub = plain_verdict(res)
    color = {"bad": "#B5523B", "good": "#3C7A5B", "neutral": "#6B6F76"}[kind]
    gap_txt = ""
    if res.gap_ci[0] > 0:
        gap_txt = f"<p>The model <b>underestimates</b> this group's risk: it expects {res.table.iloc[0,3]:.0%}, reality was {res.table.iloc[0,2]:.0%}.</p>"
    elif res.gap_ci[1] < 0:
        gap_txt = f"<p>The model <b>overestimates</b> this group's risk: it expects {res.table.iloc[0,3]:.0%}, reality was {res.table.iloc[0,2]:.0%}.</p>"
    opportunity = f"<p>{html.escape(opportunity_text(res))}</p>"
    if res.opportunity_target is not None:
        opportunity += (f"<p>Good-borrower approval: target {res.opportunity_target:.3f}, "
                        f"achieved {res.opportunity_achieved:.3f} "
                        f"({res.opportunity_good_approved} of {res.opportunity_good_total}).</p>")
    opportunity += "".join(f"<p style='color:#7a5c10 !important'>{html.escape(w)}</p>" for w in res.opportunity_warnings)
    warn = "".join(f"<p style='color:#7a5c10 !important'>&#9888; {w}</p>" for w in res.warnings)
    return (f"<style>.pof p{{color:#1F3A4D !important;margin:6px 0}}.pof b{{color:#1F3A4D !important}}</style>"
            f"<div class='pof' style='border-left:8px solid {color};padding:14px 18px;background:#F6F3EC;color:#1F3A4D;border-radius:8px'>"
            f"<div style='font-size:22px;font-weight:700;color:{color}'>{head}</div>"
            f"<p style='font-size:16px;margin:6px 0'>{sub}</p>{opportunity}{gap_txt}{warn}"
            f"<p style='font-size:12px;opacity:.7'>Group: {res.group_label} &middot; {res.n_rows} loans &middot; "
            f"a bad loan assumed {res.ratio:g}x worse than a lost good loan. Prototype, not legal advice.</p></div>")


def figure(res):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    xs = [f"{s.ratio:g}:1" for s in res.sweep]
    ys = [s.delta for s in res.sweep]
    err = [[s.delta - s.lo for s in res.sweep], [s.hi - s.delta for s in res.sweep]]
    ax.errorbar(range(len(xs)), ys, yerr=err, fmt="o-", color="#2F5D62", capsize=4)
    ax.axhline(0, color="#999", lw=1, ls="--")
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs)
    ax.set_xlabel("How much worse a bad loan is than a lost good loan")
    ax.set_ylabel("Extra cost per 100 loans")
    ax.set_title("Does the answer depend on that assumption? (95% range)")
    fig.tight_layout()
    return fig


def load(file):
    if file is None:
        return gr.update(), gr.update(), gr.update(), gr.update(), "Upload a CSV or press an example button."
    path = file if isinstance(file, str) else file.name
    df = pd.read_csv(path)
    g, y, r, vals, val = detect(df)
    missing = [n for n, c in (("group", g), ("default", y), ("risk", r)) if c is None]
    msg = (f"Loaded {len(df)} rows." if not missing else
           f"Loaded {len(df)} rows, but could not find: {', '.join(missing)}. Choose them under Advanced.")
    return (gr.update(choices=list(df.columns), value=g), gr.update(choices=list(df.columns), value=y),
            gr.update(choices=list(df.columns), value=r), gr.update(choices=vals, value=val), msg)


def run(file, g, y, r, val, ratio):
    if file is None:
        return "<p>Upload a CSV or press an example button first.</p>", None, None, None, None
    path = file if isinstance(file, str) else file.name
    try:
        res = audit(pd.read_csv(path), g, val, y, r, float(ratio), n_boot=1000)
    except Exception as e:
        return f"<div style='color:#B5523B;padding:12px'>Could not run the audit: {e}</div>", None, None, None, None
    tmp = tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8")
    tmp.write(build_html(res)); tmp.close()
    sweep = pd.DataFrame([{"cost ratio": f"{s.ratio:g} to 1", "extra cost per 100 loans": round(s.delta, 2),
                           "95% low": round(s.lo, 2), "95% high": round(s.hi, 2)} for s in res.sweep])
    return card_html(res), figure(res), res.table, sweep, tmp.name


with gr.Blocks(title="The Price of Fairness") as demo:
    gr.Markdown("# The Price of Fairness\n**What does it cost a bank to treat young borrowers like everyone else?** "
                "Upload past loans with your model's risk score, or try the example. Prototype.")
    state_file = gr.State(None)
    with gr.Row():
        ex = gr.Button("Try the German Credit example", variant="primary", visible=os.path.exists(EXAMPLE))
        up = gr.UploadButton("Upload your CSV", file_types=[".csv"])
    status = gr.Markdown("Needs three columns: group, default (1 = defaulted), risk (0 to 1).")
    ratio = gr.Slider(1, 20, value=5, step=1, label="A bad loan costs this many times more than a lost good loan")
    go = gr.Button("Run audit", variant="primary")
    card = gr.HTML()
    plot = gr.Plot(show_label=False)
    with gr.Accordion("Details and report", open=False):
        t1 = gr.Dataframe(label="Groups")
        t2 = gr.Dataframe(label="By cost ratio")
        dl = gr.File(label="Download report (HTML)")
    with gr.Accordion("Advanced: choose columns", open=False):
        g = gr.Dropdown(label="Group column"); val = gr.Dropdown(label="Group to audit")
        y = gr.Dropdown(label="Default column"); r = gr.Dropdown(label="Risk column")

    def use_example():
        out = load(EXAMPLE)
        return (EXAMPLE, *out)

    def use_upload(f):
        out = load(f)
        return (f.name if f else None, *out)

    ex.click(use_example, None, [state_file, g, y, r, val, status]).then(
        run, [state_file, g, y, r, val, ratio], [card, plot, t1, t2, dl])
    up.upload(use_upload, up, [state_file, g, y, r, val, status]).then(
        run, [state_file, g, y, r, val, ratio], [card, plot, t1, t2, dl])
    go.click(run, [state_file, g, y, r, val, ratio], [card, plot, t1, t2, dl])

if __name__ == "__main__":
    demo.launch()
