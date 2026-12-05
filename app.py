"""Gradio app: audit your own table and download a report. Run: python app.py"""
import os
import tempfile
import gradio as gr
import pandas as pd
from fairaudit import audit, build_html


def run(file, group_col, group_value, y_col, risk_col, ratio):
    if file is None:
        return "Upload a CSV first.", None, None
    try:
        df = pd.read_csv(file if isinstance(file, str) else file.name)
        res = audit(df, group_col, group_value, y_col, risk_col, float(ratio), n_boot=1000)
    except Exception as e:  # show a clear message instead of a crash
        return f"Error: {e}", None, None
    f = tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8")
    f.write(build_html(res)); f.close()
    sweep = pd.DataFrame([{"cost ratio": f"{s.ratio:g} to 1", "extra cost per 100 loans": round(s.delta, 2),
                           "95% low": round(s.lo, 2), "95% high": round(s.hi, 2)} for s in res.sweep])
    txt = res.verdict + ("\n\nWarnings:\n- " + "\n- ".join(res.warnings) if res.warnings else "")
    return txt, pd.concat([res.table, ], axis=0), (sweep, f.name)


def run_ui(*a):
    txt, table, extra = run(*a)
    if extra is None:
        return txt, None, None, None
    sweep, path = extra
    return txt, table, sweep, path


with gr.Blocks(title="fairaudit: what does fairness cost a lender?") as demo:
    gr.Markdown("# fairaudit\nUpload a table with a **group** column, a **default** column (1 = defaulted) and a "
                "**risk** column (model probability 0 to 1). You get the cost of equal approval, with intervals, "
                "and a report you can download.\n\n*Prototype. The cost ratio is an assumption. Not legal advice.*")
    with gr.Row():
        f = gr.File(label="CSV", file_types=[".csv"])
        with gr.Column():
            g = gr.Textbox("group", label="Group column")
            gv = gr.Textbox("young", label="Group value to audit")
            y = gr.Textbox("default", label="Default column")
            r = gr.Textbox("risk", label="Risk column")
            ratio = gr.Slider(1, 20, value=5, step=1, label="A bad loan costs this many times more than a lost good loan")
    b = gr.Button("Run audit", variant="primary")
    out = gr.Textbox(label="Result", lines=5)
    t = gr.Dataframe(label="Groups")
    s = gr.Dataframe(label="Does it depend on the cost ratio?")
    dl = gr.File(label="Download report (HTML)")
    b.click(run_ui, [f, g, gv, y, r, ratio], [out, t, s, dl])
    if os.path.exists("examples/german_audit.csv"):
        gr.Examples([["examples/german_audit.csv", "group", "young", "default", "risk", 5]], [f, g, gv, y, r, ratio])

if __name__ == "__main__":
    demo.launch()
