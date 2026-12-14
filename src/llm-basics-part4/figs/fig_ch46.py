"""Figure for chapter 46 (DeepSeek-Prover-V1.5)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 300, "截断续写与 RMaxTS：出错处截断，合法前缀成为树节点，从节点继续整段生成")
f.box(20, 20, 120, 34, "定理（根）", "soft", cls="lab2")
steps = ["策略 1", "策略 2", "策略 3"]
for i, s in enumerate(steps):
    f.box(20, 80 + i * 56, 120, 34, s, "s1", cls="lab2")
    f.arrow(80, 54 + i * 56, 80, 80 + i * 56)
f.box(20, 248, 120, 34, "策略 4：Lean 报错", "s2", cls="lab2")
f.arrow(80, 206, 80, 248)
f.text(160, 270, "← 截断，之后丢弃", "lab2")
f.box(250, 124, 120, 34, "策略 2′", "s3", cls="lab2")
f.box(250, 180, 120, 34, "策略 3′ …", "s3", cls="lab2")
f.arrow(140, 97, 250, 141); f.arrow(310, 158, 310, 180)
f.text(195, 108, "从节点续写", "lab2", "middle")
f.box(420, 40, 290, 200, "", "plain")
f.text(565, 70, "选择节点：带折扣的 UCB（γ = 0.99）", "lab2", "middle")
f.text(565, 110, "扩展：从节点前缀整段生成，Lean 检查", "lab2", "middle")
f.text(565, 150, "内在奖励：加了新节点记 1，否则 0", "lab2", "middle")
f.text(565, 190, "外部奖励几乎总是 0，", "lab2", "middle")
f.text(565, 212, "靠内在奖励维持探索", "lab2", "middle")
f.save(os.path.join(here, "ch46-rmaxts.svg"))
