"""Figure for chapter 42 (DeepSeekMath)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 270, "DeepSeekMath Corpus 的迭代挖掘：分类器召回、按域名扩充正例、再训练")
f.box(20, 90, 130, 60, "种子：OpenWebMath", "soft", cls="lab2")
f.box(190, 90, 130, 60, "训练 fastText 分类器", "s1", cls="lab2")
f.box(360, 90, 150, 60, "召回数学网页", "s1", cls="lab2")
f.box(550, 20, 160, 60, "数学域名（>10% 已召回）", "s2", cls="lab2")
f.box(550, 160, 160, 60, "标注 URL，补进正例", "s2", cls="lab2")
f.arrow(150, 120, 190, 120); f.arrow(320, 120, 360, 120)
f.arrow(510, 105, 550, 55); f.arrow(630, 80, 630, 160)
f.raw('<path d="M 550 200 C 300 235, 260 225, 255 150" style="fill:none;stroke:var(--s2);stroke-width:1.4" stroke-dasharray="5 4"/>')
f.arrow(256, 165, 255, 151)
f.text(380, 258, "迭代四轮 → 3550 万网页、120B token", "lab2", "middle")
f.save(os.path.join(here, "ch42-pipeline.svg"))
