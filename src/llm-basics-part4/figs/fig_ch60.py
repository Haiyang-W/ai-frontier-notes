"""Figures for chapter 60 (DeepSeek-OCR)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 230, "DeepEncoder：窗口注意力的 SAM、16 倍卷积压缩、全局注意力的 CLIP 串联")
f.box(10, 80, 110, 60, "图像", "soft", cls="lab2", sub="1024×1024")
f.box(150, 80, 130, 60, "SAM-base 80M", "s3", cls="lab2", sub="窗口注意力")
f.box(310, 80, 120, 60, "卷积压缩", "s2", cls="lab2", sub="16 倍")
f.box(460, 80, 130, 60, "CLIP-large 300M", "s1", cls="lab2", sub="全局注意力")
f.box(615, 80, 100, 60, "MoE 解码器", "soft", cls="lab2", sub="激活 570M")
for a, b in ((120, 150), (280, 310), (430, 460), (590, 615)):
    f.arrow(a, 110, b, 110)
f.text(295, 70, "4096 个", "lab2", "middle"); f.text(445, 70, "256 个", "lab2", "middle")
f.text(360, 190, "贵的全局注意力只作用在 256 个 token 上", "lab2", "middle")
f.save(os.path.join(here, "ch60-encoder.svg"))

tiny = [(10.5, 96.5), (11.8, 93.8), (13.2, 83.8), (15.1, 85.9), (16.5, 79.3), (17.7, 76.4), (19.7, 59.1)]
small = [(6.7, 98.5), (7.5, 97.3), (8.5, 96.8), (9.7, 96.8), (10.6, 91.5), (11.3, 89.8), (12.6, 87.1)]
g = Fig(720, 300, "Fox 基准上的压缩比与还原精度")
ax = g.axes(x0=80, x1=690, y0=30, y1=250, xlim=(5, 21), ylim=(50, 100))
ax.grid(xticks=[5, 10, 15, 20], yticks=[50, 60, 70, 80, 90, 100], xfmt=lambda v: f"{v}×", yfmt=lambda v: f"{v}%", xlabel="压缩比（文字 token ÷ 视觉 token）", ylabel="精度")
ax.vref(10)
ax.line(small, "s1"); ax.line(tiny, "s2")
for x, y in small: ax.dot(x, y, "s1")
for x, y in tiny: ax.dot(x, y, "s2")
ax.text(7.0, 93, "100 个视觉 token", "lab3")
ax.text(15.6, 70, "64 个视觉 token", "lab3")
ax.text(19.4, 62, "59.1%", "lab3", "end")
g.save(os.path.join(here, "ch60-ratio.svg"))
