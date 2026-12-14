"""Figure for chapter 48 (DeepSeek-Coder)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 250, "仓库级数据：解析文件依赖，按拓扑顺序拼成一个样本")
f.box(20, 30, 120, 36, "utils.py", "soft", cls="lab2")
f.box(20, 110, 120, 36, "model.py", "soft", cls="lab2")
f.box(20, 190, 120, 36, "train.py", "soft", cls="lab2")
f.arrow(80, 110, 80, 66); f.arrow(80, 190, 80, 146)
f.raw('<path d="M 140 205 C 190 160, 190 80, 140 50" style="fill:none;stroke:var(--muted);stroke-width:1.4"/>')
f.arrow(146, 54, 140, 48)
f.text(205, 130, "import", "lab2", "middle")
f.text(80, 20, "依赖图（箭头指向被引用的文件）", "lab2", "middle")
f.arrow(240, 128, 300, 128)
f.text(270, 118, "拓扑排序", "lab2", "middle")
f.box(310, 30, 390, 200, "", "plain")
f.text(330, 58, "一个训练样本", "lab", "start")
for i, (a, b) in enumerate([("# utils.py", "被依赖的在前"), ("# model.py", "import utils"), ("# train.py", "import model, utils")]):
    f.box(330, 72 + i * 50, 350, 40, "", "s1" if i == 0 else "soft")
    f.text(345, 97 + i * 50, a, "lab", "start")
    f.text(665, 97 + i * 50, b, "lab2", "end")
f.save(os.path.join(here, "ch48-repo.svg"))
