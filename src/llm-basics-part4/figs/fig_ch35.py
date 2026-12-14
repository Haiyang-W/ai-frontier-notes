"""Figures for chapter 35 (DeepSeek-V4.1-Flash)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig

here = os.path.dirname(__file__)

# 40-layer layout: which layers produce global KV, which only reuse it
modes = ["W", "W"] + (["F"] + ["U"] * 5) * 3 + ["F", "U", "U", "U"] + (["R", "U", "U", "U"]) * 4
assert len(modes) == 40
f = Fig(720, 250, "DeepSeek-V4.1-Flash 的 40 层：只有 4 层产生全局 KV cache，其余层复用；解码器的 KV 由编码器最后一层的输出投影得到")
X0, W, G = 37, 16, 6   # left, cell width, gap between encoder and decoder
Y = 70


def xs(i):
    return X0 + i * W + (G if i >= 20 else 0)


sty = {"W": "plain", "F": "s2", "U": "soft", "R": "s1"}
for i, m in enumerate(modes):
    f.box(xs(i), Y, W - 3, 34, "", sty[m], rx=2)
f.text((xs(0) + xs(19) + W) / 2, Y - 30, "因果编码器（第 1–20 层）", "lab", "middle")
f.text((xs(20) + xs(39) + W) / 2, Y - 30, "解码器（第 21–40 层）", "lab", "middle")
f.text((xs(2) + xs(19) + W) / 2, Y - 12, "CSA2，m = 2", "lab2", "middle")
f.text((xs(20) + xs(39) + W) / 2, Y - 12, "CSA2，m = 1，分层稀疏索引器", "lab2", "middle")

# KV caches
yk = 150
for k, i in enumerate([2, 8, 14]):
    cx = xs(i) + (W - 3) / 2
    f.arrow(cx, Y + 36, cx, yk - 2)
    f.box(cx - 32, yk, 64, 24, "KV 缓存", "s2", rx=4)
cx = xs(20) + (W - 3) / 2
f.arrow(cx, Y + 36, cx, yk - 2)
f.box(cx - 32, yk, 64, 24, "KV 缓存", "s2", rx=4)
# decoder full layer reads H_20
hx = xs(19) + (W - 3) / 2
f.raw(f'<path d="M{hx},{Y + 36} C{hx},{Y + 62} {cx - 4},{Y + 50} {cx - 2},{Y + 37}" '
      f'style="fill:none;stroke:var(--s2);stroke-width:1.3;stroke-dasharray:4 3"/>')
f.text(cx + 40, yk + 16, "解码器的 Full 层：KV 由第 20 层的输出投影得到（虚线）", "lab2")

# legend
ly = 212
items = [("plain", "纯滑动窗口"), ("s2", "Full：自己算 KV 和 top-k"),
         ("s1", "Reindex：复用 KV，重新选 top-k"), ("soft", "Reuse：KV 和 top-k 都复用")]
x = 40
for st, lab in items:
    f.box(x, ly, 12, 12, "", st, rx=2)
    f.text(x + 18, ly + 11, lab, "lab2")
    x += 26 + sum(12.5 if ord(c) > 255 else 6.5 for c in lab)
f.save(os.path.join(here, "ch35-layers.svg"))
print("ok")
