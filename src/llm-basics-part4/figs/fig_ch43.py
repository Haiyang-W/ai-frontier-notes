"""Figure for chapter 43 (DeepSeek-GRM)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 300, "GRM 的推理时扩展：并行采样多次原则与评语，元奖励模型筛选后投票")
f.box(20, 120, 130, 56, "问题 + 回答 A、B", "soft", cls="lab2")
for k in range(4):
    y = 20 + k * 68
    f.arrow(150, 148, 200, y + 24)
    f.box(200, y, 200, 48, f"采样 {k+1}：原则 → 评语 → 分数", "s1", cls="lab2")
    keep = k in (0, 2)
    f.arrow(400, y + 24, 450, y + 24)
    f.box(450, y + 6, 100, 36, f"元 RM：{'保留' if keep else '丢弃'}", "s3" if keep else "soft", cls="lab2")
    if keep: f.arrow(550, y + 24, 600, 148)
f.box(600, 120, 110, 56, "分数相加 → 奖励", "s2", cls="lab2")
f.text(360, 296, "k = 4，k_{meta} = k/2 = 2（论文默认取 k 的一半）", "lab2", "middle")
f.save(os.path.join(here, "ch43-grm.svg"))
