"""Figure for chapter 50 (CodeI/O)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 280, "CodeI/O：把代码改写成输入输出预测，执行代码验证")
f.box(10, 110, 110, 56, "原始代码", "soft", cls="lab2", sub="约 81 万文件")
f.box(150, 60, 150, 156, "", "s1")
f.text(225, 84, "DeepSeek-V2.5 整理", "lab", "middle")
for i, s in enumerate(["主函数", "输入输出说明", "输入生成器", "问题描述"]):
    f.text(225, 112 + i * 26, s, "lab2", "middle")
f.box(330, 110, 110, 56, "执行代码", "soft", cls="lab2", sub="真实输入输出对")
f.box(470, 50, 120, 50, "预测输出", "s3", cls="lab2", sub="给定代码和输入")
f.box(470, 176, 120, 50, "预测输入", "s3", cls="lab2", sub="给定代码和输出")
f.box(620, 110, 90, 56, "执行验证", "s2", cls="lab2")
f.arrow(120, 138, 150, 138); f.arrow(300, 138, 330, 138)
f.arrow(440, 128, 470, 80); f.arrow(440, 148, 470, 196)
f.arrow(590, 80, 620, 128); f.arrow(590, 196, 620, 148)
f.raw('<path d="M 665 166 C 665 262, 540 262, 535 230" style="fill:none;stroke:var(--s2);stroke-width:1.4" stroke-dasharray="5 4"/>')
f.arrow(536, 238, 535, 228, color="var(--s2)")
f.text(600, 274, "CodeI/O++：反馈对错，修改一次", "lab2", "middle")
f.text(530, 135, "自然语言推理", "lab2", "middle")
f.save(os.path.join(here, "ch50-codeio.svg"))
