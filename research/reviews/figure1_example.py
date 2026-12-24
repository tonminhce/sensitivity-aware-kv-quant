"""Render a 5.5-inch editorial alternative for Figure 1. Run with ReportLab."""
import json
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor as color
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

root = Path(__file__).resolve().parents[2]
raw = root / "benchmarks/baselines/j7_confirm_ppl_windows_x86_64.json"
cells = json.loads(raw.read_text(encoding="utf-8"))["cells"]
example = cells["qwen3-1.7b__half"]
out = root / "output/pdf/figure1_revision_example.pdf"
out.parent.mkdir(exist_ok=True, parents=True)
fonts = Path(reportlab.__file__).parent / "fonts"
for alias, font in (("V", "Vera.ttf"), ("B", "VeraBd.ttf")):
    pdfmetrics.registerFont(TTFont(alias, str(fonts / font)))

width, height = 396, 271
c = canvas.Canvas(str(out), pagesize=(width, height))
c.setTitle("Key-only and joint KV upgrades under matched byte budgets")
c.setAuthor("Codex - editorial example")
navy, teal, clay, gray = "#122E45", "#006C68", "#A24627", "#405566"
pale, rule = "#DDE5E9", "#C4D1D7"


def label(x, y, text, size=8, font="V", fill=navy, align="left"):
    c.setFont(font, size)
    c.setFillColor(color(fill))
    draw = dict(left=c.drawString, middle=c.drawCentredString, right=c.drawRightString)
    draw[align](x, height-y, text)


def line(x, y, x2, y2, stroke=rule, weight=.5):
    c.setLineWidth(weight)
    c.setStrokeColor(color(stroke))
    c.line(x, height-y, x2, height-y2)


label(3, 12, "A   Same budget, different layer coverage", 10, "B")
label(3, 26, f"Qwen3-1.7B   /   {example['expected_iso_bytes']:,} KV bytes per token   /   28 layers", 8.3, "V", gray)
label(392, 26, "PPL", 8, "B", gray, "right")
modes = (("P1_key", "Key only", "K8V4", teal), ("P1_joint", "Joint", "K8V8", clay))
for i, (arm, name, tag, ink) in enumerate(modes):
    y = 43+19*i
    layers = example["arms"][arm]["protected"]
    label(3, y, name, 8.5, "B", ink)
    label(55, y, f"{len(layers)} x {tag}", 8.2)
    for j in range(28):
        c.setFillColor(color(ink if j in layers else pale))
        c.rect(114+8.25*j, height-y-1, 7.1, 9, stroke=0, fill=1)
    label(392, y, f"{example['summaries'][arm]['pooled_ppl']:.2f}", 9, "B", ink, "right")
label(3, 79, "Gray indicates K4V4.", 8, "V", gray)
for j in (0, 6, 13, 20, 27):
    label(117.55+8.25*j, 76, str(j), 8, "V", gray, "middle")
label(229, 87, "Layer index", 8, "V", gray, "middle")
line(3, 96, 393, 96)
label(3, 112, "B   Change in loss with the layer ranking held fixed", 10, "B")
label(3, 126, "Key only minus joint, in nats per token. Negative values favor key only.", 8.3, "V", gray)
label(3, 144, "Model", 8, "B", gray)
label(86, 144, "K8 layers", 8, "B", gray)
label(146, 144, "n", 8, "B", gray, "right")
label(392, 144, "Change [95% CI]", 8, "B", gray, "right")


def scale(value):
    return 160 + (value+.5)*244


for tick in (-.4, -.2, 0):
    x = scale(tick)
    line(x, 148, x, 229, gray if tick == 0 else pale, .8)
    label(x, 240, f"{tick:g}", 8, "V", gray, "middle")
order = (("qwen3-1.7b__half", "Qwen3-1.7B"), ("qwen3-1.7b__tight", "Qwen3-1.7B"),
         ("phi4-mini__half", "Phi-4-mini"), ("smollm3-3b__half", "SmolLM3-3B"), ("qwen3-4b__half", "Qwen3-4B"))
for i, (key, name) in enumerate(order):
    y = 156+16*i
    cell = cells[key]
    pair = cell["contrasts"]["P1_key_vs_P1_joint"]
    delta = pair["delta_nll_a_minus_b"]
    left, right = pair["ci95_delta_nll"]
    count = [len(cell["arms"][k]["protected"]) for k in ("P1_key", "P1_joint")]
    label(3, y+3, name, 8.2)
    label(105, y+3, f"{count[0]} vs {count[1]}", 8.2, "V", navy, "middle")
    label(146, y+3, str(cell["n_articles"]), 8.2, "V", navy, "right")
    line(scale(left), y, scale(right), y, teal, 1.4)
    for end in (left, right):
        line(scale(end), y-2.8, scale(end), y+2.8, teal, .85)
    c.setFillColor(color(teal))
    c.circle(scale(delta), height-y, 1.85, fill=1, stroke=0)
    label(393, y+3, f"{delta:.3f}  [{left:.3f}, {right:.3f}]", 8, "V", navy, "right")
line(3, 247, 393, 247)
label(3, 258, "Both schedules rank layers by mean key scale. Intervals use paired article bootstraps.", 8, "V", gray)
label(3, 268, "The five settings reuse subsets of 60 distinct articles. Each n counts articles in that row.", 8, "V", gray)
c.showPage()
c.save()
print(out)
