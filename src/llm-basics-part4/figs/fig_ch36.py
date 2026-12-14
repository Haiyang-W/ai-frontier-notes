"""Figure for chapter 36 (auxiliary-loss-free load balancing)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 300, "无辅助损失均衡：偏置只参与选专家，不参与加权；步末按负载更新偏置")
f.box(20, 120, 120, 50, "路由分数 s_i", "soft")
f.box(190, 40, 170, 50, "选择：top-K(s_i + b_i)", "s1")
f.box(190, 200, 170, 50, "加权：g_i ∝ s_i", "s3")
f.box(420, 120, 130, 50, "专家输出加权和", "soft")
f.box(590, 120, 115, 50, "统计负载 c_i", "soft", cls="lab2")
f.arrow(140, 135, 190, 70); f.arrow(140, 155, 190, 222)
f.arrow(360, 65, 420, 135); f.arrow(360, 225, 420, 155)
f.arrow(550, 145, 590, 145)
f.text(275, 30, "偏置 b_i 只在这里出现", "lab2", "middle")
f.text(275, 272, "不含偏置，无额外梯度", "lab2", "middle")
f.raw('<path d="M 648 120 C 648 20, 420 10, 368 56" style="fill:none;stroke:var(--s2);stroke-width:1.4" stroke-dasharray="5 4"/>')
f.arrow(368, 56, 360, 64, color="var(--s2)")
f.text(560, 22, "步末更新：过载 b_i − u，欠载 b_i + u", "lab2", "middle")
f.save(os.path.join(here, "ch36-bias.svg"))
