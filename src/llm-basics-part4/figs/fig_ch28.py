"""Figures for chapter 28 (DeepSeek LLM)."""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig

here = os.path.dirname(__file__)

# Multi-step vs cosine schedule (DeepSeek LLM §2.3): warmup 2000 steps, then
# 100% until 80% of tokens, 31.6% until 90%, 10% after. Cosine decays to 10%.
f = Fig(720, 300, "多阶段学习率与余弦学习率：横轴为训练进度，纵轴为相对最大学习率的比例")
ax = f.axes(x0=96, x1=690, y0=24, y1=240, xlim=(0, 1), ylim=(0, 1.08))
ax.grid(xticks=[0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], yticks=[0.1, 0.316, 0.5, 1.0],
        xfmt=lambda x: f"{int(round(x*100))}%", yfmt=lambda y: {0.1: "10%", 0.316: "31.6%", 0.5: "50%", 1.0: "100%"}[y],
        xlabel="已训练的 token 比例", ylabel="学习率 / 最大值")
w = 0.01  # warmup drawn schematically
cos = [(0, 0), (w, 1)] + [(x, 0.1 + 0.45 * (1 + math.cos(math.pi * (x - w) / (1 - w)))) for x in [w + i * (1 - w) / 120 for i in range(1, 121)]]
ax.line(cos, "s2", dash="6 4")
ax.line([(0, 0), (w, 1), (0.8, 1), (0.8, 0.316), (0.9, 0.316), (0.9, 0.1), (1.0, 0.1)], "s1")
ax.text(0.30, 1.0, "多阶段：前 80% 保持最大值", dy=-8)
ax.text(0.53, 0.74, "余弦：逐步衰减到 10%", dy=0)
ax.text(0.81, 0.316, "31.6%", dy=-8, dx=4, cls="lab2")
ax.text(0.905, 0.1, "10%", dy=-8, cls="lab2")
ax.vref(0.8)
f.save(os.path.join(here, "ch28-lr.svg"))
