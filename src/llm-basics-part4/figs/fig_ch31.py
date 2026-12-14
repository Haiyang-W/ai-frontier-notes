"""Figures for chapter 31 (DeepSeek-R1)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig

here = os.path.dirname(__file__)

# R1 pipeline with AIME 2024 pass@1 of each checkpoint (R1 paper, Fig. 2 and Table 3)
f = Fig(720, 340, "DeepSeek-R1 的训练流程：三条从 V3-Base 出发的线，以及各检查点的 AIME 2024 pass@1")
A, B, C = 20, 300, 585
W_A, W = 100, 130
H = 48
rows = [30, 130, 230]


def mid(y):
    return y + H / 2


def dash(x1, y1, x2, y2):
    import math
    a = math.atan2(y2 - y1, x2 - x1)
    hx, hy = x2 - 8 * math.cos(a), y2 - 8 * math.sin(a)
    f.raw(f'<line x1="{x1}" y1="{y1}" x2="{hx:.1f}" y2="{hy:.1f}" style="stroke:var(--s3);stroke-width:1.5" stroke-dasharray="5 4"/>')
    p1 = (hx + 4 * math.sin(a), hy - 4 * math.cos(a))
    p2 = (hx - 4 * math.sin(a), hy + 4 * math.cos(a))
    f.raw(f'<path d="M{x2},{y2} L{p1[0]:.1f},{p1[1]:.1f} L{p2[0]:.1f},{p2[1]:.1f} Z" style="fill:var(--s3)"/>')


for y in rows:
    f.box(A, y, W_A, H, "V3-Base", "soft")
    f.arrow(A + W_A, mid(y), B, mid(y))

# row 1: R1-Zero
y = rows[0]
f.text((A + W_A + B) / 2, y + 16, "RL：准确率 + 格式奖励", "lab3", "middle")
f.box(B, y, W, H, "R1-Zero", "s3", sub="AIME 77.9")

# row 2: cold start -> Dev1 -> reasoning RL -> Dev2
y = rows[1]
f.text((A + W_A + B) / 2, y + 44, "冷启动 SFT（数千条）", "lab3", "middle")
f.box(B, y, W, H, "R1-Dev1", "plain", sub="AIME 59.0")
f.arrow(B + W, mid(y), C, mid(y))
f.text((B + W + C) / 2, y + 16, "推理 RL", "lab3", "middle")
f.text((B + W + C) / 2, y + 42, "规则 + 语言一致性", "lab2", "middle")
f.box(C, y, W, H, "R1-Dev2", "plain", sub="AIME 74.0")

# row 3: SFT 800K -> Dev3 -> all-scenario RL -> R1
y = rows[2]
f.text((A + W_A + B) / 2, y + 44, "SFT（约 80 万条）", "lab3", "middle")
f.text((A + W_A + B) / 2, y + 60, "60 万推理 + 20 万非推理", "lab2", "middle")
f.box(B, y, W, H, "R1-Dev3", "plain", sub="AIME 78.1")
f.arrow(B + W, mid(y), C, mid(y))
f.text((B + W + C) / 2, y + 16, "全场景 RL", "lab3", "middle")
f.text((B + W + C) / 2, y + 42, "规则 + 奖励模型", "lab2", "middle")
f.box(C, y, W, H, "R1", "s1", sub="AIME 79.8")
f.arrow(C + W / 2, y + H, C + W / 2, y + H + 26)
f.text(C + W, y + H + 42, "80 万条数据蒸馏到 Qwen / Llama", "lab2", "end")

# data flows between rows
dash(B + W / 2, rows[0] + H, 190, mid(rows[1]))
f.text(B + W / 2 + 12, rows[0] + H + 22, "采样、筛选、人工改写为冷启动数据", "lab2")
dash(C + W / 2, rows[1] + H, 230, mid(rows[2]))
f.text(C + W / 2 + 10, rows[1] + H + 18, "拒绝采样", "lab2")
f.text(C + W / 2 + 10, rows[1] + H + 34, "推理数据", "lab2")
f.save(os.path.join(here, "ch31-pipeline.svg"))
print("ok")
