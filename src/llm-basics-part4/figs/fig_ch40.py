"""Figure for chapter 40 (Engram)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 330, "Engram 模块：按后缀 N-gram 哈希查表，上下文门控后加回残差流")
f.text(20, 24, "输入 token", "lab")
toks = ["… the", "Princess", "of", "Wales"]
for i, t in enumerate(toks):
    f.box(20 + i * 78, 36, 72, 30, t, "soft" if i < 2 else "s2", cls="lab2")
f.box(20, 100, 300, 34, "规范化 + 取后缀 2-gram、3-gram", "soft", cls="lab2")
f.arrow(170, 66, 170, 100)
for k in range(3):
    f.box(20 + k * 104, 165, 92, 34, f"哈希 {k+1} → 表", "s2", cls="lab2")
    f.arrow(170, 134, 66 + k * 104, 165)
f.box(20, 235, 300, 34, "查到的向量拼接 e_t", "soft", cls="lab2")
for k in range(3):
    f.arrow(66 + k * 104, 199, 170, 235)
f.box(400, 36, 170, 34, "隐状态 h_t（来自主干）", "s1", cls="lab2")
f.box(400, 150, 170, 50, "门控 α_t = σ(⟨h_t, k(e_t)⟩)", "s3", cls="lab2")
f.arrow(485, 70, 485, 150)
f.arrow(320, 252, 400, 185)
f.box(400, 250, 170, 34, "α_t · v(e_t) → 短卷积", "soft", cls="lab2")
f.arrow(485, 200, 485, 250)
f.box(610, 250, 95, 34, "加回残差流", "s1", cls="lab2")
f.arrow(570, 267, 610, 267)
f.text(485, 318, "与上下文矛盾（哈希冲突、多义）时 α_t → 0", "lab2", "middle")
f.text(170, 318, "地址只由 token 决定，可提前预取", "lab2", "middle")
f.save(os.path.join(here, "ch40-engram.svg"))
