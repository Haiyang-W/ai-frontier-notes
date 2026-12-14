"""Figure for chapter 49 (DeepSeek-Coder-V2)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

rows = [("HumanEval", {"Coder-V2": 90.2, "GPT-4o": 91.0, "GPT-4-Turbo": 88.2}),
        ("MBPP+", {"Coder-V2": 76.2, "GPT-4o": 73.5, "GPT-4-Turbo": 72.2}),
        ("LiveCodeBench", {"Coder-V2": 43.4, "GPT-4o": 43.4, "GPT-4-Turbo": 45.7}),
        ("SWE-bench", {"Coder-V2": 12.7, "GPT-4o": 26.7, "GPT-4-Turbo": 18.3})]
cls = {"Coder-V2": "s1", "GPT-4o": "s2", "GPT-4-Turbo": "s3"}
f = Fig(720, 280, "Coder-V2 与 GPT-4o、GPT-4 Turbo 的对比")
X0, X1 = 150, 690
X = lambda v: X0 + v / 100 * (X1 - X0)
top, rh = 50, 48
for v in (0, 25, 50, 75, 100):
    f.raw(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top-10}" y2="{top+rh*len(rows)-10}"/>')
    f.text(X(v), top + rh * len(rows) + 6, str(v), "tick", "middle")
lx = 150
for k, c in cls.items():
    f.raw(f'<circle cx="{lx}" cy="18" r="6" class="{c}f"/>'); f.text(lx + 10, 23, k, "lab2"); lx += 150
for i, (n, d) in enumerate(rows):
    y = top + i * rh + 10
    f.text(X0 - 12, y + 4, n, "lab2", "end")
    for k, v in reversed(list(d.items())):
        f.raw(f'<circle cx="{X(v):.1f}" cy="{y}" r="7" class="{cls[k]}f" style="stroke:var(--card);stroke-width:2"/>')
    f.text(X(d["Coder-V2"]), y - 12, f'{d["Coder-V2"]}', "lab3", "middle")
f.save(os.path.join(here, "ch49-bench.svg"))
