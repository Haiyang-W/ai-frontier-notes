"""Figures for chapter 34 (DeepSeek-V4)."""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig

here = os.path.dirname(__file__)

# What one query attends to in CSA and HCA layers (schematic, V4-Pro numbers)
f = Fig(720, 268, "DeepSeek-V4 的两种注意力层：CSA 把每 4 个 token 压成一条再选 top-k，HCA 把每 128 个 token 压成一条后全部参与；两者都另看最近 128 个原始 token")
X0, X1, XW = 150, 640, 690  # compressed region [X0, X1], sliding window [X1+6, XW]


def win(y, h):
    for i in range(4):
        f.box(X1 + 8 + i * 10.5, y, 9, h, "", "s3", rx=2)


# original sequence
y = 30
f.text(20, y + 15, "原始序列", "lab")
f.box(X0, y, XW - X0, 20, "", "plain", rx=3)
f.text((X0 + X1) / 2, y + 14, "历史 token", "lab2", "middle")
f.raw(f'<line x1="{XW}" y1="{y - 6}" x2="{XW}" y2="{y + 26}" style="stroke:var(--s2);stroke-width:2.5"/>')
f.text(XW, y - 10, "当前 token", "lab2", "end")

# CSA
y = 92
f.text(20, y + 12, "CSA", "lab")
f.text(20, y + 30, "压缩 4 倍，选 top-k", "lab2")
n = 49
w = (X1 - X0) / n
random.seed(7)
sel = set(random.sample(range(n), 9))
for i in range(n):
    f.box(X0 + i * w + 1, y, w - 2, 26, "", "s1" if i in sel else "soft", rx=2)
win(y, 26)
f.text((X0 + X1) / 2, y + 46, "每条由 4 个 token 加权合成；闪电索引器打分，只取 top-k 条（Pro 为 1024）", "lab2", "middle")

# HCA
y = 172
f.text(20, y + 12, "HCA", "lab")
f.text(20, y + 30, "压缩 128 倍，全部参与", "lab2")
n = 5
w = (X1 - X0) / n
for i in range(n):
    f.box(X0 + i * w + 1, y, w - 2, 26, "", "s1", rx=3)
win(y, 26)
f.text((X0 + X1) / 2, y + 46, "每条由 128 个 token 合成；不做选择，做稠密注意力", "lab2", "middle")
f.text(XW, 258, "绿色：滑动窗口，最近 128 个未压缩 token", "lab2", "end")
f.save(os.path.join(here, "ch34-hybrid-attn.svg"))
print("ok")
