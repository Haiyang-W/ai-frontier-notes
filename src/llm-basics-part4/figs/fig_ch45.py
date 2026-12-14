"""Figure for chapter 45 (DeepSeek-Prover)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 260, "DeepSeek-Prover 的数据管线：自动形式化、过滤、证明原命题或否定、迭代")
f.box(10, 100, 110, 56, "自然语言题目", "soft", cls="lab2", sub="86.97 万道")
f.box(150, 100, 110, 56, "自动形式化", "s1", cls="lab2", sub="→ Lean 4 定理")
f.box(290, 100, 120, 56, "质量打分", "s2", cls="lab2", sub="+ 假设矛盾检查")
f.box(440, 70, 130, 40, "证明原命题 P", "s3", cls="lab2")
f.box(440, 146, 130, 40, "证明否定 ¬P", "s3", cls="lab2")
f.box(600, 100, 110, 56, "Lean 验证通过", "soft", cls="lab2", sub="→ 训练数据")
f.arrow(120, 128, 150, 128); f.arrow(260, 128, 290, 128)
f.arrow(410, 120, 440, 90); f.arrow(410, 136, 440, 166)
f.arrow(570, 90, 600, 120); f.arrow(570, 166, 600, 136)
f.raw('<path d="M 655 156 C 655 245, 205 245, 205 162" style="fill:none;stroke:var(--s2);stroke-width:1.4" stroke-dasharray="5 4"/>')
f.arrow(205, 172, 205, 158, color="var(--s2)")
f.text(430, 238, "用新数据微调证明器，进入下一轮（最终约 807 万条证明）", "lab2", "middle")
f.text(350, 92, "71.2 万条", "lab2", "middle")
f.save(os.path.join(here, "ch45-pipeline.svg"))
