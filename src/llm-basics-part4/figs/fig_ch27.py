"""Figure for chapter 27 (overview timeline)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

lanes = [
    ("主干", "s2", [("LLM", 2401), ("V2", 2405), ("V3", 2412), ("R1", 2501), ("V3.2", 2512), ("V4", 2604), ("V4.1", 2609)]),
    ("架构", "s1", [("MoE", 2401), ("ESFT", 2407), ("无辅助损失", 2408), ("NSA", 2502), ("mHC", 2512), ("Engram", 2601)]),
    ("奖励与数学", "s3", [("Shepherd", 2312), ("Math", 2402), ("GRM", 2504), ("Math-V2", 2511)]),
    ("形式化证明", "s1", [("Prover", 2405), ("V1.5", 2408), ("V2", 2504)]),
    ("代码", "s3", [("Coder", 2401), ("Coder-V2", 2406), ("CodeI/O", 2502)]),
    ("系统", "s2", [("Fire-Flyer", 2408), ("Insights", 2505), ("DualPath", 2602), ("DSpark", 2607), ("DSec", 2609)]),
    ("多模态", "s1", [("VL", 2403), ("Janus", 2410), ("Flow", 2411), ("VL2", 2412), ("Pro", 2501), ("OCR", 2510), ("OCR 2", 2601)]),
]
def m(ym):
    y, mo = divmod(ym, 100); y += 2000 if y < 100 else 0
    return (y - 2023) * 12 + mo - 12  # months since 2023-12
X0, X1 = 100, 700
X = lambda ym: X0 + m(ym) / 34 * (X1 - X0)
top, lh = 30, 50
f = Fig(720, top + lh * len(lanes) + 30, "DeepSeek 论文时间线：七条线")
for y in (2024, 2025, 2026):
    x = X((y - 2000) * 100 + 1)
    f.raw(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top-10}" y2="{top+lh*len(lanes)}"/>')
    f.text(x, top + lh * len(lanes) + 18, str(y), "tick", "middle")
for i, (name, c, pts) in enumerate(lanes):
    y = top + i * lh + 24
    f.text(X0 - 12, y + 4, name, "lab2", "end")
    f.raw(f'<line class="grid" x1="{X0}" x2="{X1}" y1="{y}" y2="{y}"/>')
    for k, (lab, ym) in enumerate(pts):
        x = X(ym)
        f.raw(f'<circle cx="{x:.1f}" cy="{y}" r="5" class="{c}f"/>')
        dy = -10 if k % 2 == 0 else 20
        f.text(x, y + dy, lab, "lab2", "middle")
f.save(os.path.join(here, "ch27-map.svg"))
