"""Figures for chapter 30 (DeepSeek-V3: model and training)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig

here = os.path.dirname(__file__)

# MTP with depth D = 1 (DeepSeek-V3 §2.2, Fig. 3)
f = Fig(720, 340, "DeepSeek-V3 的 MTP 模块：主模型预测下一个 token，MTP 模块串联在后面预测再下一个 token")
# main model column
f.text(150, 22, "主模型", "lab", "middle")
f.box(80, 280, 140, 36, "嵌入层", "soft")
f.box(80, 160, 140, 90, "61 层 Transformer", "s1", sub="输出 h^0_i")
f.box(80, 70, 140, 36, "输出头", "soft")
f.text(150, 52, "预测 t_{i+1}：主损失", "lab2", "middle")
f.arrow(150, 280, 150, 250)
f.arrow(150, 160, 150, 106)
f.text(150, 335, "输入 t_1 … t_i", "lab2", "middle")
# MTP module column
x0 = 400
f.text(x0 + 140, 22, "MTP 模块（深度 1）", "lab", "middle")
f.box(x0 + 10, 280, 120, 36, "嵌入层", "soft", cls="lab2")
f.box(x0 + 150, 280, 120, 36, "RMSNorm", "soft", cls="lab2")
f.box(x0 - 10, 220, 120, 36, "RMSNorm", "soft", cls="lab2")
f.box(x0 + 60, 172, 160, 34, "拼接后乘 M_1（2d → d）", "soft", cls="lab2")
f.box(x0 + 60, 118, 160, 36, "1 层 Transformer", "s2")
f.box(x0 + 60, 70, 160, 36, "输出头", "soft")
f.text(x0 + 140, 52, "预测 t_{i+2}：MTP 损失 × λ", "lab2", "middle")
f.arrow(x0 + 130, 298, x0 + 150, 298)
f.arrow(x0 + 210, 280, x0 + 180, 206)
f.arrow(x0 + 50, 220, x0 + 100, 206)
f.arrow(x0 + 140, 172, x0 + 140, 154)
f.arrow(x0 + 140, 118, x0 + 140, 106)
f.text(x0 + 70, 335, "输入 t_{i+1} 的嵌入", "lab2", "middle")
# links: h^0 into MTP RMSNorm, shared embedding/head
f.arrow(220, 205, x0 - 10, 238)
f.raw(f'<line x1="220" y1="298" x2="{x0+10}" y2="298" style="stroke:var(--muted);stroke-width:1.2" stroke-dasharray="4 4"/>')
f.text(310, 292, "共享嵌入", "lab2", "middle")
f.raw(f'<line x1="220" y1="88" x2="{x0+60}" y2="88" style="stroke:var(--muted);stroke-width:1.2" stroke-dasharray="4 4"/>')
f.text(310, 82, "共享输出头", "lab2", "middle")
f.save(os.path.join(here, "ch30-mtp.svg"))
