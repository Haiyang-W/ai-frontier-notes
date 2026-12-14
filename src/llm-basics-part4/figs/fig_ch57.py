"""Figure for chapter 57 (JanusFlow)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 260, "JanusFlow：语言模型预测速度场，沿直线从噪声走到图像")
f.box(20, 100, 100, 56, "噪声 z₀", "soft", cls="lab2", sub="t = 0")
f.box(160, 100, 120, 56, "小编码器", "s3", cls="lab2", sub="z_t + 时间 t")
f.box(320, 90, 140, 76, "语言模型", "s2", cls="lab2", sub="（因果注意力）")
f.box(500, 100, 100, 56, "小解码器", "s3", cls="lab2", sub="→ 速度 v")
f.arrow(120, 128, 160, 128); f.arrow(280, 128, 320, 128); f.arrow(460, 128, 500, 128)
f.arrow(550, 156, 550, 210); f.arrow(550, 210, 220, 210); f.arrow(220, 210, 220, 156)
f.text(385, 228, "z ← z + v·Δt，重复到 t = 1", "lab2", "middle")
f.box(620, 30, 90, 50, "SDXL-VAE", "soft", cls="lab2", sub="解码成图")
f.arrow(600, 110, 640, 80, dash=True)
f.text(390, 60, "REPA：第 6 层特征对齐 SigLIP", "lab2", "middle")
f.save(os.path.join(here, "ch57-flow.svg"))
