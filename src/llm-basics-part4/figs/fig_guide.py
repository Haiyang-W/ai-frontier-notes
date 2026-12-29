"""Figure for the conclusion of 第五部分: the share of compute that goes to post-training."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)
out = lambda n: os.path.join(here, n + ".svg")

# ---------- how much compute goes to post-training, relative to pre-training ----------
f = Fig(720, 214, "后训练的算力相当于预训练的百分之几：V3 0.2%，R1 5.5%，V3.2 超过 10%，MiniMax M4 21%")
rows = [("DeepSeek-V3", "2024.12", 0.19, "0.2%", "后训练合计"),
        ("DeepSeek-R1", "2025.01", 5.5, "5.5%", "含 R1-Zero，相对 V3 的预训练"),
        ("DeepSeek-V3.2", "2025.12", 10, "超过 10%", "后训练合计"),
        ("MiniMax M4", "2026.12", 21, "21%", "只算 RL")]
x0, x1, top, rh = 170, 560, 14, 40
X = lambda v: x0 + v / 25 * (x1 - x0)
for v in (0, 5, 10, 15, 20, 25):
    f.raw(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top-6}" y2="{top+rh*4}"/>')
    f.text(X(v), top + rh * 4 + 18, f"{v}%", "tick", "middle")
for i, (n, d, v, lab, note) in enumerate(rows):
    y = top + i * rh
    f.text(x0 - 12, y + 15, n, "lab2", "end", weight=600)
    f.text(x0 - 12, y + 30, d, "tick", "end")
    f.raw(f'<rect class="s2f" x="{x0}" y="{y+8}" width="{max(X(v)-x0,2):.1f}" height="{rh-18}" rx="3"/>')
    if n.endswith("V3.2"):
        f.raw(f'<path d="M{X(v)+4:.1f},{y+rh/2-1} h14" style="stroke:var(--s2);stroke-width:2" stroke-dasharray="3 3"/>')
    dx = 24 if n.endswith("V3.2") else 8
    f.raw(f'<text class="lab2" x="{X(v)+dx:.1f}" y="{y+rh/2+4}"><tspan style="font-weight:600;fill:var(--text)">{lab}</tspan><tspan dx="8">{note}</tspan></text>')
f.raw(f'<line class="axis" x1="{x0}" x2="{x0}" y1="{top-6}" y2="{top+rh*4}"/>')
f.save(out("guide-rlshare"))
