"""Figure for chapter 61 (DeepSeek-OCR 2)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 320, "DeepEncoder V2 的注意力掩码：视觉 token 双向，因果流查询因果")
n = 8; c = 30; x0, y0 = 200, 30
labs = ["v1", "v2", "v3", "v4", "q1", "q2", "q3", "q4"]
for i in range(n):
    f.text(x0 - 10, y0 + i * c + 20, labs[i], "lab2", "end")
    f.text(x0 + i * c + 15, y0 + n * c + 18, labs[i], "lab2", "middle")
    for j in range(n):
        on = (j < 4) or (i >= 4 and j <= i)
        kind = ("s1" if i < 4 else "s2") if on else "plain"
        f.box(x0 + j * c + 1, y0 + i * c + 1, c - 2, c - 2, "", kind, rx=3)
f.text(x0 + 4 * c, y0 + n * c + 40, "被看的位置 →", "lab2", "middle")
f.text(470, 80, "视觉 token：互相全可见（双向）", "lab2")
f.text(470, 200, "查询：看全部视觉 token", "lab2")
f.text(470, 220, "+ 自己及之前的查询（因果）", "lab2")
f.text(470, 260, "只有查询的输出送入解码器", "lab")
f.save(os.path.join(here, "ch61-mask.svg"))
