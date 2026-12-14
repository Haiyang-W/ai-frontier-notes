"""Figure for chapter 53 (DSpark)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 300, "DSpark 的一轮：并行骨干、串行头、置信度头与调度")
toks = ["D", "□", "□", "□", "□"]
for i, t in enumerate(toks):
    f.box(40 + i * 80, 240, 60, 32, t, "soft", cls="lab2")
f.text(10, 290, "输入：上轮末尾 token + 占位符", "lab2")
f.box(40, 170, 380, 44, "并行骨干：一次前向给出各位置 base logits", "s1", cls="lab2")
f.arrow(230, 240, 230, 214)
outs = ["E", "F", "G", "H"]
conf = ["0.95", "0.80", "0.45", "0.30"]
for i, t in enumerate(outs):
    x = 120 + i * 80
    f.box(x, 100, 60, 34, t, "s3" if i < 2 else "plain", cls="lab2")
    f.arrow(x + 30, 170, x + 30, 134)
    if i: f.arrow(x - 20, 117, x, 117, color="var(--s2)")
    f.text(x + 30, 90, conf[i], "lab2", "middle")
f.text(110, 90, "置信度（示意）", "lab2", "end")
f.text(270, 60, "串行头：按前一个 token 修正 logits（橙色箭头）", "lab2", "middle")
f.box(470, 90, 240, 60, "调度器：按全局吞吐选验证长度", "s2", cls="lab2")
f.arrow(440, 117, 470, 117)
f.box(470, 190, 240, 50, "大模型验证 E、F（轻载时会多验几个）", "soft", cls="lab2")
f.arrow(590, 150, 590, 190)
f.save(os.path.join(here, "ch53-dspark.svg"))
