"""Figures for chapter 35 (DeepSeek MoE papers)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig

here = os.path.dirname(__file__)

# Pile loss of the 2B validation models (DeepSeekMoE paper, Tables 1 and 2)
rows = [
    ("Dense", "0.2B / 0.2B", 2.060, "plain"),
    ("Hash Layer（top-1）", "2.0B / 0.2B", 1.932, "soft"),
    ("Switch（top-1）", "2.0B / 0.2B", 1.881, "soft"),
    ("GShard（top-2）", "2.0B / 0.3B", 1.867, "soft"),
    ("GShard×1.5", "专家参数与计算 ×1.5", 1.808, "s2"),
    ("Dense×16", "16 个专家全部激活", 1.806, "s2"),
    ("DeepSeekMoE", "2.0B / 0.3B", 1.808, "s1"),
]
f = Fig(720, 330, "DeepSeekMoE 论文 2B 规模验证实验的 Pile 损失：DeepSeekMoE 与专家参数和计算都多 50% 的 GShard×1.5 相同，接近全部专家始终激活的 Dense×16")
X0, X1, lo, hi = 250, 640, 1.75, 2.10
X = lambda v: X0 + (v - lo) / (hi - lo) * (X1 - X0)
top, rh = 46, 34
dot = {"plain": "s3f", "soft": "s3f", "s2": "s2f", "s1": "s1f"}
f.text(X0 - 12, top - 14, "总参数 / 激活参数", "lab2", "end")
for v in (1.8, 1.9, 2.0, 2.1):
    f.raw(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top - 6}" y2="{top + rh * len(rows)}"/>')
    f.text(X(v), top + rh * len(rows) + 16, f"{v:.1f}", "tick", "middle")
f.text((X0 + X1) / 2, top + rh * len(rows) + 38, "Pile 测试集损失（越低越好），100B token", "axl", "middle")
for i, (name, sub, v, st) in enumerate(rows):
    y = top + i * rh
    f.text(X0 - 12, y + 13, name, "lab", "end")
    f.text(X0 - 12, y + 27, sub, "lab2", "end")
    f.raw(f'<line class="grid" x1="{X0}" x2="{X1}" y1="{y + 15}" y2="{y + 15}"/>')
    f.raw(f'<circle cx="{X(v):.1f}" cy="{y + 15}" r="6" class="{dot[st]}"/>')
    f.text(X(v) + 11, y + 19, f"{v:.3f}", "lab2")
f.raw(f'<line x1="{X0}" x2="{X0}" y1="{top - 6}" y2="{top + rh * len(rows)}" class="axis"/>')
f.save(os.path.join(here, "ch35-pile.svg"))
print("ok")
