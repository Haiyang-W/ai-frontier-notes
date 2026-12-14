"""Figure for chapter 38 (NSA)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

rows = [("H2O", .303, "s3"), ("InfLLM", .383, "s3"), ("Quest", .392, "s3"), ("Exact-Top", .423, "s3"), ("全注意力", .437, "s2"), ("NSA", .469, "s1")]
f = Fig(720, 280, "LongBench 平均分：NSA 高于全注意力和各稀疏基线")
X0, X1, lo, hi = 140, 690, .28, .48
X = lambda v: X0 + (v - lo) / (hi - lo) * (X1 - X0)
top, rh = 25, 34
for v in (.30, .35, .40, .45):
    f.raw(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top-5}" y2="{top+rh*len(rows)}"/>')
    f.text(X(v), top + rh * len(rows) + 18, f"{v:.2f}", "tick", "middle")
f.text((X0 + X1) / 2, top + rh * len(rows) + 40, "LongBench 平均分", "axl", "middle")
for i, (n, v, c) in enumerate(rows):
    y = top + i * rh + 14
    f.raw(f'<line x1="{X0}" x2="{X(v):.1f}" y1="{y}" y2="{y}" class="grid"/>')
    f.raw(f'<circle cx="{X(v):.1f}" cy="{y}" r="6" class="{c}f"/>')
    f.text(X0 - 10, y + 4, n, "lab" if c == "s1" else "lab2", "end")
    f.text(X(v) + 10, y + 4, f"{v:.3f}", "lab3")
f.save(os.path.join(here, "ch38-longbench.svg"))
