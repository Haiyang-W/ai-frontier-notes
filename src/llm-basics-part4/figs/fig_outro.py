"""Figure for the conclusion of 第五部分: capability and cost push each other forward, 2024 to 2026."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)
out = lambda n: os.path.join(here, n + ".svg")

W, H = 720, 318
BW, BH, YT, YB = 178, 62, 30, 224
f = Fig(W, H, "能力与成本交替推进：MoE、MLA 和 FP8 让更大的基座训练得起，大规模 RL 随之出现；RL 让输出变长，注意力成为主要开销，于是有了稀疏和线性注意力；上下文扩展到 1M，Agent 可以长时间运行；Agent 每轮重读全部历史，架构又转向压缩和共用 KV")
top = [(150, "只看结果的大规模 RL", "R1、k1.5：长思维链", "2025.01"),
       (411, "长时间运行的 Agent", "上百轮调用，运行几小时", "2025 年底至 2026")]
bot = [(16, "MoE、MLA、FP8", "单个 token 的成本下降", "2024"),
       (277, "稀疏与线性注意力", "DSA、KDA、GDN、MSA", "2025 年下半年起"),
       (538, "压缩和共用 KV", "CSA2、MSA2、HySparse", "2026")]
f.text(16, YT + BH / 2 + 5, "能力与训练", "lab")
f.text(16, YB - 12, "架构与系统", "lab")
for x, a, b, d in top:
    f.box(x, YT, BW, BH, a, "s2", sub=b)
    f.text(x + BW / 2, YT - 10, d, "tick", "middle")
for x, a, b, d in bot:
    f.box(x, YB, BW, BH, a, "s1", sub=b)
    f.text(x + BW / 2, YB + BH + 18, d, "tick", "middle")
yt, yb = YT + BH, YB
# (x1, y1, x2, y2, label lines); every label sits to the left of its arrow
for x1, y1, x2, y2, lines in [
    (142, yb, 205, yt, ("更大的基座", "训练得起")),
    (273, yt, 336, yb, ("输出变长，注意力", "成为主要开销")),
    (403, yb, 466, yt, ("上下文扩展", "到 1M")),
    (534, yt, 597, yb, ("每轮重读历史，", "KV 读写成为瓶颈")),
]:
    f.arrow(x1, y1, x2, y2)
    mx, my = (x1 + x2) / 2 - 14, (y1 + y2) / 2
    for i, s in enumerate(lines):
        f.text(mx, my - 2 + i * 17, s, "lab3", "end")
f.save(out("outro-loop"))
