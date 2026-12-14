"""Figures for chapter 38 (DeepSeek math and reward-model papers)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig

here = os.path.dirname(__file__)

# IMO-ProofBench expert grading (DeepSeekMath-V2 paper, Figure 3)
rows = [
    ("Claude Sonnet 4", 27.1, 4.8, "s3"),
    ("DeepSeek-R1", 29.0, 3.8, "s3"),
    ("Qwen3-235B", 33.3, 5.2, "s3"),
    ("Grok 4", 46.7, 18.6, "s3"),
    ("Gemini 2.5 Pro", 55.2, 17.6, "s3"),
    ("GPT-5", 59.0, 20.0, "s3"),
    ("Gemini 2.5 Pro + 验证流程", 69.5, 24.8, "s3"),
    ("Gemini Deep Think（IMO lite）", 83.8, 37.6, "s2"),
    ("Gemini Deep Think（IMO Gold）", 89.0, 65.7, "s2"),
    ("DeepSeekMath-V2（Heavy）", 99.0, 61.9, "s1"),
]
f = Fig(720, 420, "IMO-ProofBench 专家评分：DeepSeekMath-V2 在基础集上最高，在高级集上略低于 Gemini Deep Think（IMO Gold）")
X0, X1 = 250, 690
top, rh, bh = 50, 33, 11
W = lambda v: v / 100 * (X1 - X0)
for v in (0, 25, 50, 75, 100):
    x = X0 + W(v)
    f.raw(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 8}" y2="{top + rh * len(rows)}"/>')
    f.text(x, top + rh * len(rows) + 16, str(v), "tick", "middle")
f.text((X0 + X1) / 2, top + rh * len(rows) + 38, "得分（%）", "axl", "middle")
f.text(X0, 23, "每个模型上面的深色条为 Basic 集（30 题），下面的浅色条为 Advanced 集（30 题）", "lab2")
for i, (name, b, a, st) in enumerate(rows):
    y = top + i * rh
    f.text(X0 - 10, y + 15, name, "lab" if st == "s1" else "lab2", "end")
    f.raw(f'<rect x="{X0}" y="{y + 2}" width="{W(b):.1f}" height="{bh}" class="{st}f"/>')
    f.raw(f'<rect x="{X0}" y="{y + 2 + bh + 2}" width="{W(a):.1f}" height="{bh}" class="{st}f" style="opacity:.4"/>')
    f.text(X0 + W(b) + 5, y + 11, f"{b:.1f}", "lab3")
    f.text(X0 + W(a) + 5, y + 24, f"{a:.1f}", "lab3")
f.raw(f'<line x1="{X0}" x2="{X0}" y1="{top - 8}" y2="{top + rh * len(rows)}" class="axis"/>')
f.save(os.path.join(here, "ch38-proofbench.svg"))
print("ok")
