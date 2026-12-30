"""Hand-drawn figures of 第二部分第 8 章 (PyTorch 与反向传播).

    python3 src/llm-basics-part1/figs/pt_figs.py OUTDIR
    writes pt-chain.svg (图 8.1), pt-back.svg (图 8.2), pt-graph.svg (图 8.3), pt-linear.svg (图 8.4)
    and pt-lm.svg (图 8.6)

The SVGs are pasted into index.html, where 第二至四部分 are edited directly. The first three share
one layout: x top left, w bottom left, u below h, loss on the right. Colours: green = parameter,
blue = intermediate result, purple = loss, orange = gradient or local derivative, blue line = a
change travelling forward. The numbers are those of the running example x = 2, w = 4, target 7, in
which every number has one meaning (2 = x, 4 = w, 3 = gradient of h); pt-linear puts the same x, w
and gradient 3 into a matrix.
"""
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "."

CSS = """
#ID text{font-size:13px;fill:var(--text);text-anchor:middle;dominant-baseline:central}
#ID .sub{font-size:12px;fill:var(--muted)}
#ID .st{text-anchor:start}#ID .en{text-anchor:end}
#ID .hd{font-size:13.5px;font-weight:600}
#ID .mono{font-family:var(--mono);font-size:12.5px}
#ID .it{font-family:'Times New Roman',Times,serif;font-style:italic;font-size:16px}
#ID .rm{font-family:'Times New Roman',Times,serif;font-style:normal;font-size:15px}
#ID rect,#ID circle{stroke-width:1.3}
#ID .leaf{fill:#2fa36b;fill-opacity:.15;stroke:#279160}
#ID .op{fill:#3b82d6;fill-opacity:.14;stroke:#2f74c6}
#ID .loss{fill:#8b63d1;fill-opacity:.15;stroke:#7a52c2}
#ID .gr{fill:#ef7d2d;fill-opacity:.16;stroke:#e06a17}
#ID .hot{fill-opacity:.42}
#ID .old{fill:var(--text);fill-opacity:.04;stroke:var(--muted);stroke-opacity:.55}
#ID .frame{fill:var(--text);fill-opacity:.03;stroke:none}
#ID .line{fill:none;stroke:var(--text);stroke-opacity:.6;stroke-width:1.4;stroke-linejoin:round}
#ID .ah{fill:var(--text);fill-opacity:.65}
#ID .off{fill:none;stroke:var(--muted);stroke-opacity:.45;stroke-width:1.2}
#ID .oh{fill:var(--muted);fill-opacity:.5}
#ID .fl{fill:none;stroke:#2f74c6;stroke-width:2;stroke-linejoin:round}
#ID .fh{fill:#2f74c6}
#ID .gl{fill:none;stroke:#e06a17;stroke-width:1.7;stroke-linejoin:round}
#ID .gh{fill:#e06a17}
#ID .sv{fill:none;stroke:var(--muted);stroke-width:1.2;stroke-dasharray:4 4}
#ID .g{fill:#c2540a;font-weight:600}
#ID .b{fill:#2563b0;font-weight:600}
[data-theme="dark"] #ID .g{fill:#ff9d57}
[data-theme="dark"] #ID .b{fill:#7cb3ff}
"""


class Svg:
    def __init__(self, sid, w, h, label):
        self.sid, self.w, self.h, self.label, self.o = sid, w, h, label, []

    def rect(self, cls, x, y, w, h, rx=6):
        self.o.append(f'<rect class="{cls}" x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx}"/>')

    def text(self, x, y, t, cls=""):
        c = f' class="{cls}"' if cls else ""
        self.o.append(f'<text{c} x="{x:g}" y="{y:g}">{t}</text>')

    def path(self, pts, line="line", head="ah"):
        """Polyline with a filled arrow head at the last point (axis-aligned or diagonal)."""
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        n = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** .5
        ux, uy = (x1 - x0) / n, (y1 - y0) / n
        bx, by = x1 - 7 * ux, y1 - 7 * uy
        d = " ".join(("M" if i == 0 else "L") + f"{x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts[:-1] + [(bx + ux, by + uy)]))
        self.o.append(f'<path class="{line}" d="{d}"/>')
        self.o.append(f'<path class="{head}" d="M{bx - 4*uy:.1f} {by + 4*ux:.1f} L{x1:.1f} {y1:.1f} L{bx + 4*uy:.1f} {by - 4*ux:.1f} Z"/>')

    def seg(self, pts, line="line"):
        d = " ".join(("M" if i == 0 else "L") + f"{x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts))
        self.o.append(f'<path class="{line}" d="{d}"/>')

    def save(self):
        css = CSS.replace("#ID", "#" + self.sid)
        s = (f'<svg id="{self.sid}" viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{self.label}"><style>{css}</style>'
             + "".join(self.o) + "</svg>")
        open(os.path.join(OUT, self.sid + ".svg"), "w", encoding="utf-8").write(s)


# ---------- 图 8.1: a small change travels from a parameter to the loss ----------
def chain():
    f = Svg("pt-chain", 720, 226, "左：w 增加 0.001，经过 u、h 传到 loss，倍数 2、1、3 相乘得 6。右：x 增加 0.001，沿直连和经过 u 的两条路传到 h，相加后乘 3，得 15。")

    def panel(ox, title, dx, dw, du, dh, dl, on, result):
        f.rect("frame", ox, 4, 354, 218, 8)
        f.text(ox + 177, 22, title, "hd")
        X, W, U, H, L = (ox + 50, 78), (ox + 50, 160), (ox + 186, 160), (ox + 186, 78), (ox + 303, 78)
        bw = {"x": 72, "w": 72, "u": 84, "h": 84, "l": 76}
        for (cx, cy), k, kind, name, d in ((X, "x", "leaf", "x = 2", dx), (W, "w", "leaf", "w = 4", dw),
                                           (U, "u", "op", "u = 8", du), (H, "h", "op", "h = 10", dh), (L, "l", "loss", "loss = 4.5", dl)):
            f.rect(kind if d else "old", cx - bw[k] / 2, cy - 22, bw[k], 44)
            if d:
                f.text(cx, cy - 9, name)
                f.text(cx, cy + 10, d, "b")
            else:
                f.text(cx, cy, name)
        edges = {  # name: (points, multiplier, label position)
            "xh": ([(X[0] + 39, 78), (H[0] - 45, 78)], "× 1", (ox + 115, 66)),
            "xu": ([(X[0] + 39, 94), (U[0] - 45, 144)], "× 4", (ox + 104, 128)),
            "wu": ([(W[0] + 39, 166), (U[0] - 45, 166)], "× 2", (ox + 115, 180)),
            "uh": ([(U[0], 135), (H[0], 103)], "× 1", (ox + 206, 119)),
            "hl": ([(H[0] + 45, 78), (L[0] - 41, 78)], "× 3", (ox + 246, 66)),
        }
        for k, (pts, m, (lx, ly)) in edges.items():
            if k in on:
                f.path(pts, "fl", "fh")
                f.text(lx, ly, m, "g")
            else:
                f.path(pts, "off", "oh")
        f.text(ox + 177, 206, result, "g")

    panel(4, "改动 w：一条路，倍数相乘", None, "+0.001", "+0.002", "+0.002", "+0.006", ("wu", "uh", "hl"),
          "loss 对 w 的梯度 = 2 × 1 × 3 = 6")
    panel(362, "改动 x：两条路，结果相加", "+0.001", None, "+0.004", "+0.005", "+0.015", ("xh", "xu", "uh", "hl"),
          "loss 对 x 的梯度 = (1 + 4 × 1) × 3 = 15")
    f.save()


# ---------- 图 8.2: the same graph walked backwards ----------
def back():
    f = Svg("pt-back", 720, 212, "在同一个例子上反向传播：loss 传回 3，加法把 3 原样分给 x 和 u，乘法给 w 传回 6、给 x 传回 12，x 的梯度是 3 加 12 等于 15。")

    def node(cls, x, y, name, grad, w=130):
        f.rect(cls, x, y, w, 50)
        f.text(x + w / 2, y + 15, name)
        f.text(x + w / 2, y + 36, grad, "g")

    node("leaf", 14, 12, "x = 2", "梯度 3 + 12 = 15")
    node("leaf", 14, 142, "w = 4", "梯度 6")
    node("op", 290, 142, "u = w · x = 8", "梯度 3")
    node("op", 290, 12, "h = x + u = 10", "梯度 3")
    node("loss", 576, 12, "loss = 4.5", "梯度 1")
    # x – h, w – u, h – loss: forward above, backward below
    for (x0, x1, y, t) in ((147, 287, 28, "3 × 1 = 3"), (147, 287, 158, "3 × x = 6"), (423, 573, 28, "1 × (h − 7) = 3")):
        f.path([(x0, y), (x1, y)], "line", "ah")
        f.path([(x1, y + 18), (x0, y + 18)], "gl", "gh")
        f.text((x0 + x1) / 2, y + 33, t, "g")
    # u – h
    f.path([(346, 139), (346, 65)], "line", "ah")
    f.path([(366, 65), (366, 139)], "gl", "gh")
    f.text(374, 102, "3 × 1 = 3", "g st")
    # x – u
    f.path([(66, 65), (66, 98), (322, 98), (322, 139)], "line", "ah")
    f.path([(306, 139), (306, 114), (50, 114), (50, 65)], "gl", "gh")
    f.text(217, 129, "3 × w = 12", "g")
    # legend, in the empty corner below loss
    f.path([(584, 158), (612, 158)], "line", "ah")
    f.text(622, 158, "前向：算出值", "sub st")
    f.path([(612, 180), (584, 180)], "gl", "gh")
    f.text(622, 180, "反向：传回梯度", "sub st")
    f.save()


# ---------- 图 8.3: what PyTorch records while the three lines run ----------
def graph():
    f = Svg("pt-graph", 720, 216, "执行三行代码后记下的计算图：乘法节点保存 w 和 x，加法节点不保存数值，loss 节点保存 h 减 7；箭头从每个节点指向它的输入，最后到达 x 和 w 的 AccumulateGrad。")

    def node(cls, x, y, w, code, fn, saved, h=66):
        f.rect(cls, x, y, w, h)
        f.text(x + w / 2, y + 15, code, "mono")
        f.text(x + w / 2, y + 34, fn, "sub")
        f.text(x + w / 2, y + 52, saved)

    node("leaf", 14, 12, 126, "x", "AccumulateGrad", "写入 x.grad")
    node("leaf", 14, 138, 126, "w", "AccumulateGrad", "写入 w.grad")
    node("op", 268, 138, 158, "① u = w * x", "MulBackward0", "保存 w = 4，x = 2")
    node("op", 268, 12, 158, "② h = x + u", "AddBackward0", "无须保存数值")
    node("loss", 500, 12, 208, "③ loss = (h - 7) ** 2 / 2", "DivBackward0 等", "保存 h − 7 = 3")
    f.path([(497, 45), (430, 45)], "gl", "gh")
    f.path([(265, 45), (144, 45)], "gl", "gh")
    f.path([(347, 81), (347, 135)], "gl", "gh")
    f.path([(265, 171), (144, 171)], "gl", "gh")
    f.path([(265, 152), (204, 152), (204, 62), (144, 62)], "gl", "gh")
    f.text(604, 94, "loss.grad_fn 指向这里", "sub")
    f.path([(554, 172), (524, 172)], "gl", "gh")
    f.text(564, 172, "backward() 行走的方向", "sub st")
    f.save()


# ---------- 图 8.4: a linear layer with numbers, one matmul forward and two backward ----------
def linear():
    X, W, dY = [[2, 1]], [[4, 5], [1, -2]], [[3, 1]]
    T = lambda m: [list(r) for r in zip(*m)]
    mul = lambda a, b: [[sum(p * q for p, q in zip(r, c)) for c in zip(*b)] for r in a]
    Y, dW, dX = mul(X, W), mul(T(X), dY), mul(dY, T(W))
    assert (Y, dW, dX) == ([[9, 8]], [[6, 2], [3, 1]], [[17, 1]])
    f = Svg("pt-linear", 720, 208, "一个 token、两进两出的线性层。前向 X 乘 W 得到 9 和 8；反向 X 的转置乘 Y 的梯度得到 W 的梯度，左上角是 2 乘 3 等于 6；Y 的梯度乘 W 的转置得到 X 的梯度 17 和 1。")
    cw, ch, ym = 29, 26, 107
    d = lambda s: f'd<tspan dy="3" style="font-size:9px">{s}</tspan><tspan dy="-3">\u200b</tspan>'
    name = lambda s, bar=False, t=False: (s + ("\u0304" if bar else "")
                                          + ('<tspan dy="-6" style="font-size:11px">⊤</tspan>' if t else ""))

    def mat(x, m, cls, title, shape, hot):
        r, c = len(m), len(m[0])
        y = ym - r * ch / 2
        for i in range(r):
            for j in range(c):
                f.rect(cls + (" hot" if (i, j) in hot else ""), x + j * cw, y + i * ch, cw, ch, 2)
                f.text(x + (j + .5) * cw, y + (i + .5) * ch, str(m[i][j]).replace("-", "\u2212"), "hd" if (i, j) in hot else "")
        f.text(x + c * cw / 2, 67, title, "it")
        f.text(x + c * cw / 2, 147, shape, "sub")
        return x + c * cw

    def panel(ox, head, sub, mats, result):
        f.rect("frame", ox, 4, 232, 200, 8)
        f.text(ox + 116, 21, head, "hd")
        f.text(ox + 116, 39, sub, "sub")
        width = sum(len(m[0][0]) * cw for m in mats) + 2 * 20
        x = ox + 116 - width / 2
        for k, m in enumerate(mats):
            x = mat(x, *m)
            if k < 2:
                f.text(x + 10, ym, "·" if k == 0 else "=")
                x += 20
        f.text(ox + 116, 179, result, "g")

    td, dd = f"T × {d('in')}", f"{d('in')} × {d('out')}"
    to = f"T × {d('out')}"
    panel(4, "前向", "算出输出", [(X, "op", name("X"), td, {(0, 0)}), (W, "leaf", name("W"), dd, {(0, 0)}), (Y, "op", name("Y"), to, ())],
          "第一格：2 × 4 + 1 × 1 = 9")
    panel(244, "反向 ①", "权重的梯度，用来更新 W", [(T(X), "op", name("X", t=True), f"{d('in')} × T", {(0, 0)}), (dY, "gr", name("Y", True), to, {(0, 0)}),
          (dW, "gr", name("W", True), dd, {(0, 0)})], "左上角：2 × 3 = 6")
    panel(484, "反向 ②", "输入的梯度，传给前一层", [(dY, "gr", name("Y", True), to, {(0, 0)}), (T(W), "leaf", name("W", t=True), f"{d('out')} × {d('in')}", {(0, 0)}),
          (dX, "gr", name("X", True), td, ())], "第一格：3 × 4 + 1 × 5 = 17")
    f.save()


# ---------- 图 8.6: forward and backward of a small language model ----------
def lm():
    f = Svg("pt-lm", 720, 418, "左列从上往下是前向：查表、矩阵乘、ReLU、残差相加、LM Head、交叉熵；右列从下往上是对应的反向规则；中间的虚线是要从前向保存到反向的数值。")
    bar = lambda s: f'<tspan class="it">{s}\u0304</tspan>'
    it = lambda s: f'<tspan class="it">{s}</tspan>'
    sb = lambda s: f'<tspan style="font-size:11px" dy="4">{s}</tspan><tspan dy="-4">\u200b</tspan>'
    sp = lambda s: f'<tspan style="font-size:11px" dy="-5">{s}</tspan><tspan dy="5">\u200b</tspan>'
    h0, h1 = it("h") + sb("0"), it("h") + sb("1")
    bh0, bh1 = bar("h") + sb("0"), bar("h") + sb("1")
    rows = [
        ("查表", f"{h0} = {it('E')}[ids]", "ids", f"两份相加得 {bh0}，逐行加回 {bar('E')} 的对应行", True),
        ("矩阵乘", f"{it('a')} = {h0}{it('W')}", f"{h0}，{it('W')}", f"{bar('W')} = {h0}{sp('⊤')}{bar('a')}，  {bar('a')}{it('W')}{sp('⊤')} 传给 {h0}", True),
        ("ReLU", f"{it('r')} = relu({it('a')})", f"{it('r')}，判断 {it('a')} &gt; 0", f"{bar('a')} = {bar('r')} ⊙ [{it('a')} &gt; 0]", False),
        ("残差相加", f"{h1} = {h0} + {it('r')}", "", f"{bh1} 原样传给 {it('r')} 和 {h0}", False),
        ("LM Head", f"{it('z')} = {h1}{it('U')}", f"{h1}，{it('U')}", f"{bar('U')} = {h1}{sp('⊤')}{bar('z')}，  {bh1} = {bar('z')}{it('U')}{sp('⊤')}", True),
        ("交叉熵", "loss", "log-softmax 结果，标签", f"{bar('z')} = (softmax({it('z')}) − onehot) / {it('T')}", False),
    ]
    lx, lw, rx, rw, y0, P, H = 34, 204, 420, 266, 42, 56, 38
    f.text(lx + lw / 2, 18, "前向：从上往下", "hd")
    f.text((lx + lw + rx) / 2, 18, "保存到反向", "sub")
    f.text(rx + rw / 2, 18, "反向：从下往上", "hd")
    mid = lambda i: y0 + i * P + H / 2
    for i, (name, fwd, saved, bwd, has_param) in enumerate(rows):
        y = y0 + i * P
        last = i == len(rows) - 1
        f.rect("loss" if last else "op", lx, y, lw, H)
        f.text(lx + 12, y + H / 2, name, "sub st")
        f.text(lx + lw - 14, y + H / 2, fwd, "rm en")
        f.rect("leaf" if has_param else "gr", rx, y, rw, H)
        f.text(rx + rw / 2, y + H / 2, bwd, "rm")
        if saved:
            f.path([(lx + lw + 4, mid(i)), (rx - 4, mid(i))], "sv", "oh")
            f.text((lx + lw + rx) / 2, mid(i) - 11, saved, "rm" if "it" in saved else "sub")
        if not last:
            f.path([(lx + lw / 2, y + H + 2), (lx + lw / 2, y + P - 2)], "line", "ah")
            f.path([(rx + rw / 2, y + P - 2), (rx + rw / 2, y + H + 2)], "gl", "gh")
    # residual shortcut on both sides
    f.path([(lx - 2, mid(0)), (14, mid(0)), (14, mid(3)), (lx - 2, mid(3))], "line", "ah")
    f.path([(rx + rw + 2, mid(3)), (706, mid(3)), (706, mid(0)), (rx + rw + 2, mid(0))], "gl", "gh")
    yb = y0 + 6 * P - (P - H)
    f.path([(lx + lw / 2, yb + 2), (lx + lw / 2, yb + 26), (rx + rw / 2, yb + 26), (rx + rw / 2, yb + 3)], "gl", "gh")
    f.text((lx + lw + rx) / 2, yb + 38, "从 loss 的梯度 1 出发", "sub")
    f.save()


if __name__ == "__main__":
    chain()
    back()
    graph()
    linear()
    lm()
