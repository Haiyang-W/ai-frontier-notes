"""Timeline of DeepSeek's specialised papers (chapter 2), marked by what happened to each of them.

Status is taken from the main reports up to V4.1: "in" = a main report says the work is used,
"mod" = the idea entered the main model in a different form, "out" = no main report mentions it."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

main = [("LLM", 2401), ("V2", 2405), ("V3", 2412), ("R1", 2501), ("V3.2", 2512), ("V4", 2604), ("V4.1", 2609)]
lanes = [
    ("架构", [("MoE", 2401, "in"), ("ESFT", 2407, "out"), ("无辅助损失", 2408, "in"), ("NSA", 2502, "mod"), ("mHC", 2512, "in"), ("Engram", 2601, "in")]),
    ("奖励与数学", [("Shepherd", 2312, "out"), ("Math（GRPO）", 2402, "in"), ("GRM", 2504, "mod"), ("Math-V2", 2511, "in")]),
    ("形式化证明", [("Prover", 2405, "out"), ("V1.5", 2408, "out"), ("V2", 2504, "out")]),
    ("代码", [("Coder", 2401, "out"), ("Coder-V2", 2406, "in"), ("CodeI/O", 2502, "out")]),
    ("系统", [("Fire-Flyer", 2408, "in"), ("DualPath", 2602, "out"), ("DSpark", 2607, "in"), ("DSec", 2609, "in")]),
    ("图像", [("VL", 2403, "out"), ("Janus", 2410, "out"), ("Flow", 2411, "out"), ("VL2", 2412, "out"), ("Pro", 2501, "out"), ("OCR", 2510, "out"), ("OCR 2", 2601, "out")]),
]
def m(ym):
    y, mo = divmod(ym, 100); y += 2000 if y < 100 else 0
    return (y - 2023) * 12 + mo - 12  # months since 2023-12
X0, X1 = 104, 700
X = lambda ym: X0 + m(ym) / 34 * (X1 - X0)
top, lh = 26, 48
n = len(lanes) + 1
f = Fig(720, top + lh * n + 58, "DeepSeek 专题论文时间线：哪些进入了主干，哪些换了做法，哪些没有被提到")
for y in (2024, 2025, 2026):
    x = X((y - 2000) * 100 + 1)
    f.raw(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top-12}" y2="{top+lh*n}"/>')
    f.text(x, top + lh * n + 17, str(y), "tick", "middle")

def dot(x, y, st):
    if st == "in":
        f.raw(f'<circle cx="{x:.1f}" cy="{y}" r="6" class="s1f"/>')
    else:
        f.raw(f'<circle cx="{x:.1f}" cy="{y}" r="5.2" style="fill:var(--card);stroke:var(--{"s1" if st=="mod" else "muted"});stroke-width:1.8"/>')
        if st == "mod":
            f.raw(f'<circle cx="{x:.1f}" cy="{y}" r="2.6" class="s1f"/>')

for i, (name, pts) in enumerate([("主干", main)] + lanes):
    y = top + i * lh + 22
    f.text(8, y + 4, name, "lab2", weight=600)
    f.raw(f'<line class="grid" x1="{X0}" x2="{X1}" y1="{y}" y2="{y}"/>')
    for k, p in enumerate(pts):
        x = X(p[1])
        if i == 0:
            f.raw(f'<rect x="{x-5:.1f}" y="{y-5}" width="10" height="10" rx="2" class="s2f"/>')
        else:
            dot(x, y, p[2])
        f.text(x, y + (-11 if k % 2 == 0 else 21), p[0], "lab2", "middle")
y = top + lh * n + 42
for x, st, s in ((104, "in", "主干采用"), (270, "mod", "换了做法进入主干"), (436, "out", "没有提到采用")):
    dot(x, y, st); f.text(x + 13, y + 4, s, "lab2")
f.save(os.path.join(here, "ch27-map.svg"))
