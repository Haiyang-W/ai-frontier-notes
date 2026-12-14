"""Figure for chapter 37 (ESFT)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

pts = [("微调前", 33.6, 62.4, "s3"), ("FFT", 51.0, 58.8, "s2"), ("LoRA", 44.9, 59.1, "s2"),
       ("ESFT-Token", 49.4, 61.5, "s1"), ("ESFT-Gate", 50.2, 60.6, "s1")]
f = Fig(720, 320, "ESFT 的任务能力接近全参微调，通用能力下降最少")
ax = f.axes(x0=80, x1=690, y0=25, y1=260, xlim=(30, 55), ylim=(58, 63))
ax.grid(xticks=[30, 35, 40, 45, 50, 55], yticks=[58, 59, 60, 61, 62, 63], xlabel="任务能力平均（8 项）", ylabel="通用能力平均（7 项）")
off = {"微调前": (8, 4), "FFT": (-10, 18), "LoRA": (-10, -10), "ESFT-Token": (-10, -8), "ESFT-Gate": (8, -8)}
for n, x, y, c in pts:
    ax.dot(x, y, c, r=6)
    dx, dy = off[n]
    ax.text(x, y, f"{n}（{x}, {y}）", "lab3", "end" if dx < 0 else "start", dx=dx, dy=dy)
f.save(os.path.join(here, "ch37-esft.svg"))
