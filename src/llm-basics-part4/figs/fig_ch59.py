"""Figure for chapter 59 (Janus-Pro)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

rows = [("Janus（1.3B）", 0.61, "s1"), ("JanusFlow（1.3B）", 0.63, "s1"), ("Janus-Pro-1B", 0.73, "s2"), ("Janus-Pro-7B", 0.80, "s2"),
        ("SDXL", 0.55, "s3"), ("DALL-E 3", 0.67, "s3"), ("SD3-Medium", 0.74, "s3")]
f = Fig(720, 300, "GenEval 总分：Janus、JanusFlow、Janus-Pro 与文生图模型对比")
X0, X1 = 170, 680
X = lambda v: X0 + v * (X1 - X0)
top, rh = 20, 36
for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
    f.raw(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top}" y2="{top+rh*len(rows)}"/>')
    f.text(X(v), top + rh * len(rows) + 18, f"{v:.1f}", "tick", "middle")
for i, (n, v, c) in enumerate(rows):
    y = top + i * rh + 8
    f.text(X0 - 10, y + 15, n, "lab2", "end")
    f.raw(f'<rect x="{X0}" y="{y}" width="{X(v)-X0:.1f}" height="20" rx="3" class="{c}f" style="opacity:.8"/>')
    f.text(X(v) + 6, y + 15, f"{v:.2f}", "lab2")
f.save(os.path.join(here, "ch59-geneval.svg"))
