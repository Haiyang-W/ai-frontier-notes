"""Figures for chapter 39 (NSA, mHC, Engram)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig

here = os.path.dirname(__file__)

f = Fig(720, 300, "残差连接、超连接（HC）与 mHC 的结构对比：HC 把残差流扩成 4 路并用三个可学习映射读写，mHC 把残差映射约束为双随机矩阵")
YB, YT = 228, 40          # bottom (x_l) and top (x_{l+1}) rows
LINE = "fill:none;stroke:var(--muted);stroke-width:1.5"


def streams(cx, y, n, label):
    w, g = 16, 6
    tot = n * w + (n - 1) * g
    x0 = cx - tot / 2
    for i in range(n):
        f.box(x0 + i * (w + g), y, w, 20, "", "soft", rx=2)
    f.text(x0 - 8, y + 15, label, "lab2", "end")
    return x0 + tot  # right edge


def panel(ox, title, n, res_lab, res_st, pre_lab=None, post_lab=None, st=None):
    f.text(ox + 110, 284, title, "lab", "middle")
    cx = ox + 70
    rb = streams(cx, YB, n, "x_l")
    rt = streams(cx, YT, n, "x_{l+1}")
    # residual path
    f.box(cx - 50, 126, 100, 34, res_lab, res_st, cls="lab2", rx=6)
    f.arrow(cx, YB - 2, cx, 162)
    f.arrow(cx, 124, cx, YT + 22)
    # layer path
    fx = ox + 180
    f.box(fx - 32, 126, 64, 34, "层 F", "plain", rx=6)
    f.raw(f'<path d="M{rb + 2},{YB + 10} L{fx},{YB + 10} L{fx},{198 if pre_lab else 164}" style="{LINE}"/>')
    if pre_lab:
        f.box(fx - 32, 172, 64, 24, pre_lab, st, cls="lab2", rx=5)
        f.arrow(fx, 170, fx, 162)
        f.arrow(fx, 198, fx, 197)
    else:
        f.arrow(fx, 164, fx, 162)
    top = 96 if post_lab else 124
    if post_lab:
        f.box(fx - 32, 74, 64, 24, post_lab, st, cls="lab2", rx=5)
        f.arrow(fx, 124, fx, 100)
    f.raw(f'<path d="M{fx},{top if post_lab else 124} L{fx},{top} " style="{LINE}"/>')
    f.raw(f'<path d="M{fx},{72 if post_lab else 124} L{fx},{YT + 10} L{rt + 10},{YT + 10}" style="{LINE}"/>')
    f.arrow(rt + 12, YT + 10, rt + 2, YT + 10)


panel(0, "(a) 残差连接", 1, "恒等映射", "soft")
panel(240, "(b) 超连接 HC", 4, "H^{res}（4×4）", "s2", "H^{pre}", "H^{post}", "s2")
panel(480, "(c) mHC", 4, "H^{res}：双随机", "s1", "H^{pre}：σ", "H^{post}：2σ", "s1")
f.save(os.path.join(here, "ch39-mhc.svg"))
print("ok")
