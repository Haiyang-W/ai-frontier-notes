"""Figure for chapter 55 (DeepSeek-VL)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 260, "DeepSeek-VL 的混合视觉编码器：SigLIP 看语义，SAM-B 看细节")
f.box(20, 100, 110, 60, "输入图像", "soft", cls="lab2", sub="1024×1024")
f.box(180, 30, 190, 60, "SigLIP-L", "s1", cls="lab2", sub="缩到 384×384：语义")
f.box(180, 170, 190, 60, "SAM-B + 两层卷积", "s3", cls="lab2", sub="1024×1024：细节")
f.arrow(130, 120, 180, 60); f.arrow(130, 140, 180, 200)
f.box(420, 100, 120, 60, "按位置拼接", "s2", cls="lab2", sub="576 × 2048")
f.arrow(370, 60, 420, 120); f.arrow(370, 200, 420, 140)
f.text(395, 78, "576", "lab2", "middle"); f.text(395, 190, "576", "lab2", "middle")
f.box(580, 100, 120, 60, "适配器 → LLM", "soft", cls="lab2", sub="DeepSeek LLM")
f.arrow(540, 130, 580, 130)
f.save(os.path.join(here, "ch55-hybrid.svg"))
