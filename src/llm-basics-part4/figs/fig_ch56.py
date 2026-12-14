"""Figure for chapter 56 (Janus)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 280, "Janus：理解用 SigLIP，生成用 VQ tokenizer，共享自回归 Transformer")
f.box(20, 40, 130, 50, "图像（理解）", "soft", cls="lab2")
f.box(180, 40, 150, 50, "SigLIP 编码器", "s1", cls="lab2", sub="语义特征")
f.arrow(150, 65, 180, 65); f.arrow(330, 65, 380, 110)
f.box(20, 190, 130, 50, "图像（生成）", "soft", cls="lab2")
f.box(180, 190, 150, 50, "VQ tokenizer", "s3", cls="lab2", sub="离散图像 token")
f.arrow(150, 215, 180, 215); f.arrow(330, 215, 380, 170)
f.box(180, 115, 150, 40, "文本 token", "plain", cls="lab2")
f.arrow(330, 135, 380, 140)
f.box(380, 90, 160, 100, "", "s2")
f.text(460, 135, "自回归 Transformer", "lab", "middle")
f.text(460, 157, "（共享）", "lab2", "middle")
f.box(580, 60, 125, 44, "文本输出头", "plain", cls="lab2")
f.box(580, 176, 125, 44, "图像输出头", "s3", cls="lab2")
f.arrow(540, 120, 580, 82); f.arrow(540, 160, 580, 198)
f.save(os.path.join(here, "ch56-janus.svg"))
