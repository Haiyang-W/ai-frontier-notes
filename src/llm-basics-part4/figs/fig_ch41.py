"""Figure for chapter 41 (Math-Shepherd)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 300, "Math-Shepherd：从第 i 步续写 N 次，用最终答案估计这一步的好坏")
f.text(20, 24, "已有解答", "lab")
f.text(540, 290, "✓：与标准答案一致", "lab2")
for i, t in enumerate(["题目", "第 1 步", "…", "第 i 步"]):
    f.box(20, 40 + i * 52, 110, 36, t, "s1" if i == 3 else "soft", cls="lab2")
    if i: f.arrow(75, 40 + i * 52 - 16, 75, 40 + i * 52)
res = [("续写 1", "答案 = 42", True), ("续写 2", "答案 = 40", False), ("续写 3", "答案 = 42", True), ("续写 4", "答案 = 17", False)]
for k, (a, b, ok) in enumerate(res):
    y = 30 + k * 62
    f.arrow(130, 214, 220, y + 18)
    f.box(220, y, 150, 36, a + "（续写模型）", "soft", cls="lab2")
    f.arrow(370, y + 18, 410, y + 18)
    f.box(410, y, 110, 36, b, "s3" if ok else "s2", cls="lab2")
    f.text(530, y + 23, "✓" if ok else "✗", "lab2")
f.box(560, 120, 150, 70, "", "plain")
f.text(635, 145, "硬估计：好（有 ✓）", "lab2", "middle")
f.text(635, 172, "软估计：2/4 = 0.5", "lab2", "middle")
f.save(os.path.join(here, "ch41-mc.svg"))
