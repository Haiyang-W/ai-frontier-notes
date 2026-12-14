"""Figures for chapter 31 (DeepSeek-V3: infrastructure)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig

here = os.path.dirname(__file__)

# Node-limited dispatch: IB once per target node, then NVLink forwarding (V3 §3.2.2)
f = Fig(720, 240, "节点受限路由下一个 token 的分发路径：先经 IB 发到目标节点上同编号的 GPU，再经 NVLink 转发给持有目标专家的 GPU")
NX = [20, 260, 500]
NY, NW, NH = 50, 200, 120
names = ["源节点 A", "目标节点 B", "目标节点 C"]
GW, GH = 38, 30


def gpu(n, k):
    r, j = divmod(k, 4)
    return NX[n] + 12 + j * 46, NY + 34 + r * 46


special = {(0, 3): "s1", (1, 5): "s2", (1, 6): "s2", (2, 3): "s2", (2, 4): "s2"}
for n in range(3):
    f.box(NX[n], NY, NW, NH, "", "plain")
    f.text(NX[n] + 12, NY + 20, names[n], "lab3")
    for k in range(8):
        x, y = gpu(n, k)
        f.box(x, y, GW, GH, f"G{k}", special.get((n, k), "soft"), cls="lab2", rx=5)

# IB: one curved arrow per target node, to the GPU with the same local index
sx, sy = gpu(0, 3)
sx += GW / 2
for n, top in [(1, 14), (2, -12)]:
    tx, ty = gpu(n, 3)
    tx += GW / 2
    f.raw(f'<path d="M{sx:.0f},{sy} C{sx:.0f},{top} {tx:.0f},{top} {tx:.0f},{ty - 9}" '
          f'style="fill:none;stroke:var(--s1);stroke-width:1.8"/>')
    f.raw(f'<path d="M{tx:.0f},{ty} L{tx - 4:.0f},{ty - 9} L{tx + 4:.0f},{ty - 9} Z" style="fill:var(--s1)"/>')
f.text(20, 34, "IB（蓝）：每个目标节点只走一次", "lab3")


# NVLink forwarding inside target nodes
def fwd(n, a, b):
    ax, ay = gpu(n, a)
    bx, by = gpu(n, b)
    f.arrow(ax + GW / 2, ay + GH, bx + GW / 2, by, color="var(--s2)")


fwd(1, 3, 5)
fwd(1, 3, 6)
fwd(2, 3, 4)
f.text(360, 198, "NVLink：节点内转发给持有目标专家的 GPU（橙色）", "lab3", "middle")
f.text(360, 222, "8 个路由专家最多落在 4 个节点上：IB 流量按节点数计，节点内的重复由带宽约 3.2 倍的 NVLink 承担", "lab2", "middle")
f.save(os.path.join(here, "ch31-dispatch.svg"))
print("ok")
