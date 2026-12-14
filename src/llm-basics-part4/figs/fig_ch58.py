"""Figure for chapter 58 (DeepSeek-VL2)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 270, "DeepSeek-VL2 的动态切图：按长宽比切成 384 的块，外加一张缩略图")
f.box(20, 60, 180, 120, "原图（宽图）", "soft", cls="lab2")
f.arrow(200, 120, 250, 120)
for r in range(2):
    for c in range(3):
        f.box(250 + c * 62, 70 + r * 52, 58, 48, f"{r*3+c+1}", "s1", cls="lab2")
f.text(342, 190, "3×2 个局部块（mn ≤ 9）", "lab2", "middle")
f.box(250, 210, 80, 40, "缩略图", "s3", cls="lab2")
f.box(470, 60, 220, 60, "每块 729 个特征", "plain", cls="lab2", sub="27 × 27")
f.box(470, 150, 220, 60, "2×2 像素重排 → 196 个", "s2", cls="lab2", sub="14 × 14，每行末加换行 token")
f.arrow(440, 120, 470, 90); f.arrow(580, 120, 580, 150)
f.text(580, 240, "缩略图 14×15 = 210 个 token", "lab2", "middle")
f.save(os.path.join(here, "ch58-tiling.svg"))
