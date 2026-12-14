"""Figure for chapter 47 (DeepSeek-Prover-V2)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 300, "Prover-V2：V3 写 Lean 草图，7B 证明器补全子目标，拼成完整证明后与思维链配对")
f.box(10, 120, 120, 56, "定理", "soft", cls="lab2")
f.box(160, 30, 170, 70, "DeepSeek-V3：自然语言分析", "s1", cls="lab2")
f.box(160, 130, 170, 120, "", "s1")
f.text(245, 152, "Lean 草图", "lab", "middle")
for i, s in enumerate(["have h1 : … := sorry", "have h2 : … := sorry", "have h3 : … := sorry"]):
    f.text(245, 178 + i * 22, s, "lab2", "middle")
f.arrow(130, 140, 160, 65); f.arrow(245, 100, 245, 130)
for i in range(3):
    y = 120 + i * 50
    f.box(380, y, 130, 36, f"7B 证明器：证 h{i+1}", "s3", cls="lab2")
    f.arrow(330, 190, 380, y + 18)
f.box(560, 60, 150, 50, "思维链（V3）", "s1", cls="lab2")
f.box(560, 170, 150, 50, "拼成完整 Lean 证明", "s3", cls="lab2")
for i in range(3): f.arrow(510, 138 + i * 50, 560, 195)
f.arrow(635, 110, 635, 170)
f.text(635, 252, "配对 → 冷启动数据", "lab", "middle")
f.text(635, 272, "（子目标本身也用作课程）", "lab2", "middle")
f.save(os.path.join(here, "ch47-subgoal.svg"))
