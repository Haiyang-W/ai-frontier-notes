"""Hand-drawn figures of 第二部分第 8 章 (PyTorch 与反向传播).

    python3 src/llm-basics-part1/figs/pt_figs.py OUTDIR
    writes pt-io.svg (图 8.1), pt-graph.svg (图 8.2), pt-lm.svg (图 8.3) and pt-cut.svg (图 8.5)

The SVGs are pasted into index.html, where 第二至四部分 are edited directly. All but pt-lm draw the
running example, a one-layer MLP with scalars: z = wx + b, a = relu(z), L = (a - y)^2 / 2 with x = 2,
w = 4, b = -1, y = 4. Colours: green = parameter, blue = intermediate result, purple = loss,
orange = gradient, grey = input. pt-lm is the matrix version (X, Z, A in place of x, z, a).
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
#ID .cut{fill:none;stroke:#d6455d;stroke-width:2.4;stroke-linecap:round}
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


# ---------- 图 8.1: forward and backward of each module as functions with inputs and outputs ----------
def io():
    f = Svg("pt-io", 720, 359, "每个模块的 forward 和 backward 函数的输入与输出。Linear.forward 输入 x=2、w=4、b=-1，输出 z=7，保存 x 和 w；ReLU.forward 输入 z，输出 a=7，保存 a；Loss.forward 输入 a 和 y=4，输出 4.5，保存 a 减 y 等于 3。Loss.backward 输入 1 和保存的 a 减 y，输出 a 的梯度 3；ReLU.backward 输入 a 的梯度 3 和保存的 a，输出 z 的梯度 3；Linear.backward 输入 z 的梯度 3 和保存的 x、w，输出 x 的梯度 12 传给上一层，w 的梯度 6 和 b 的梯度 3 存入 .grad。")
    d = lambda v: f"∂L/∂{v}"
    mods = [  # name, left, width, forward in, forward out, saved, backward in, backward outputs, note
        ("Linear", 9, 222, "x = 2，w = 4，b = −1", "z = wx + b = 7", "保存 x = 2，w = 4", d("z") + " = 3",
         [(d("x") + " = 3 × w = 12", "→ 上一层"), (d("w") + " = 3 × x = 6", "→ w.grad"), (d("b") + " = 3 × 1 = 3", "→ b.grad")], ""),
        ("ReLU", 285, 172, "z = 7", "a = ReLU(z) = 7", "保存 a = 7", d("a") + " = 3", [(d("z") + " = 3 × 1 = 3", "")], "a &gt; 0，所以导数为 1"),
        ("Loss", 511, 200, "a = 7，y = 4", "L = (a − y)² / 2 = 4.5", "保存 a − y = 3", d("L") + " = 1", [(d("a") + " = 1 × (a − y) = 3", "")], "导数为 a − y"),
    ]
    F, S, B = 6, 126, 196  # top of the forward cards, saved values, backward cards
    for name, x, w, fi, fo, sv, bi, bo, note in mods:
        c = x + w / 2
        f.rect("loss" if name == "Loss" else "op", x, F, w, 84)
        f.text(c, F + 16, name + ".forward", "mono")
        f.text(x + 10, F + 41, "输入", "sub st")
        f.text(x + 42, F + 41, fi, "st")
        f.text(x + 10, F + 64, "输出", "sub st")
        f.text(x + 42, F + 64, fo, "st")
        f.rect("old", c - 68, S, 136, 30)
        f.text(c, S + 15, sv)
        f.path([(c, F + 87), (c, S - 3)], "sv", "oh")
        f.path([(c, S + 33), (c, B - 3)], "sv", "oh")
        f.rect("gr", x, B, w, 155)
        f.text(c, B + 16, name + ".backward", "mono")
        f.text(x + 10, B + 41, "输入", "sub st")
        f.text(x + 42, B + 41, bi, "g st")
        f.text(x + 42, B + 64, sv.replace("保存 ", ""), "st")
        f.text(x + w - 8, B + 64, "← 保存的值", "sub en")
        f.text(x + 10, B + 87, "输出", "sub st")
        for i, (t, to) in enumerate(bo):
            f.text(x + 42, B + 87 + 23 * i, t, "g st")
            if to:
                f.text(x + w - 8, B + 87 + 23 * i, to, "sub en")
        if note:
            f.text(x + 42, B + 110, note, "sub st")
    for l, r, v, g in [(231, 285, "z", d("z")), (457, 511, "a", d("a"))]:
        f.path([(l + 4, F + 53), (r - 4, F + 53)])
        f.text((l + r) / 2, F + 41, v)
        f.path([(r - 4, B + 53), (l + 4, B + 53)], "gl", "gh")
        f.text((l + r) / 2, B + 41, g, "g")
    f.save()


# ---------- 图 8.2: what PyTorch records while the three lines run ----------
def graph():
    f = Svg("pt-graph", 720, 190, "执行三行代码后记下的计算图：乘法节点保存 x，加法节点不保存数值，ReLU 节点保存 a，loss 节点保存 a 减 y；箭头从每个节点指向它的输入，最后到达 w 和 b 的 AccumulateGrad。沿箭头传递的梯度依次为 3、3、3，到 w 为 6，到 b 为 3。")

    def node(cls, x, y, w, code, fn, saved, h=66):
        f.rect(cls, x, y, w, h)
        f.text(x + w / 2, y + 15, code, "mono")
        f.text(x + w / 2, y + 34, fn, "sub")
        f.text(x + w / 2, y + 52, saved)

    node("leaf", 6, 12, 108, "w", "AccumulateGrad", "累加到 w.grad")
    node("op", 146, 12, 112, "① w * x", "MulBackward0", "保存 x = 2")
    node("op", 290, 12, 112, "② … + b", "AddBackward0", "无须保存")
    node("op", 434, 12, 112, "③ relu(z)", "ReluBackward0", "保存 a = 7")
    node("loss", 578, 12, 136, "④ (a - y)**2 / 2", "DivBackward0 等", "保存 a − y = 3")
    node("leaf", 292, 114, 108, "b", "AccumulateGrad", "累加到 b.grad")
    for x0, x1, g in [(575, 550, 3), (431, 406, 3), (287, 262, 3), (143, 118, 6)]:
        f.path([(x0, 45), (x1, 45)], "gl", "gh")
        f.text((x0 + x1) / 2, 32, g, "g")
    f.path([(346, 81), (346, 111)], "gl", "gh")
    f.text(358, 95, 3, "g")
    f.text(646, 94, "loss.grad_fn 指向这里", "sub")
    f.path([(494, 148), (464, 148)], "gl", "gh")
    f.text(504, 139, "next_functions", "mono st")
    f.text(504, 157, "旁边是传递的梯度", "sub st")
    f.save()


# ---------- 图 8.3: forward and backward of a small language model ----------
def lm():
    f = Svg("pt-lm", 720, 362, "左列从上往下是前向：查表、矩阵乘、ReLU、LM Head、交叉熵；右列从下往上是对应的反向规则；中间的虚线是要从前向保存到反向的数值。")
    bar = lambda s: f'<tspan class="it">{s}\u0304</tspan>'
    it = lambda s: f'<tspan class="it">{s}</tspan>'
    sp = lambda s: f'<tspan style="font-size:11px" dy="-5">{s}</tspan><tspan dy="5">\u200b</tspan>'
    rows = [
        ("查表", f"{it('X')} = {it('E')}[ids]", "ids", f"{bar('X')} 的每一行加回 {bar('E')} 中对应的行", True),
        ("矩阵乘", f"{it('Z')} = {it('X')}{it('W')}", f"{it('X')}，{it('W')}", f"{bar('W')} = {it('X')}{sp('⊤')}{bar('Z')}，  {bar('X')} = {bar('Z')}{it('W')}{sp('⊤')}", True),
        ("ReLU", f"{it('A')} = relu({it('Z')})", it("A"), f"{bar('Z')} = {bar('A')} ⊙ [{it('A')} &gt; 0]", False),
        ("LM Head", f"{it('S')} = {it('A')}{it('U')}", f"{it('A')}，{it('U')}", f"{bar('U')} = {it('A')}{sp('⊤')}{bar('S')}，  {bar('A')} = {bar('S')}{it('U')}{sp('⊤')}", True),
        ("交叉熵", "loss", f"log {it('p')}，{it('y')}", f"{bar('S')} = ({it('p')} − onehot({it('y')})) / {it('n')}", False),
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
    yb = y0 + len(rows) * P - (P - H)
    f.path([(lx + lw / 2, yb + 2), (lx + lw / 2, yb + 26), (rx + rw / 2, yb + 26), (rx + rw / 2, yb + 3)], "gl", "gh")
    f.text((lx + lw + rx) / 2, yb + 38, "从 loss 的梯度 1 出发", "sub")
    f.save()


# ---------- 图 8.5: three ways to stop a gradient, on the running example ----------
def cut():
    f = Svg("pt-cut", 720, 226, "同一个例子的三种写法。冻结 w：w 没有梯度，x 的梯度仍是 12，b 是 3。对 u 用 detach：z 到 u 断开，x 和 w 都没有梯度，b 仍是 3。no_grad：没有计算图，不能反向。")

    def panel(ox, title, code, grads, cuts, dashed, result):
        f.rect("frame", ox, 4, 232, 218, 8)
        f.text(ox + 116, 22, title, "hd")
        f.text(ox + 116, 42, code, "mono")
        pos = {"x": (ox + 37, 88), "w": (ox + 37, 164), "u": (ox + 116, 88), "b": (ox + 116, 164), "z": (ox + 195, 88), "loss": (ox + 195, 164)}
        kind = {"x": "op", "w": "leaf", "u": "op", "b": "leaf", "z": "op", "loss": "loss"}
        for k, (cx, cy) in pos.items():
            f.rect(kind[k] if k in grads else "old", cx - 28, cy - 20, 56, 40)
            f.text(cx, cy - 9, "u = wx" if k == "u" else k)
            f.text(cx, cy + 9, f"梯度 {grads[k]}" if k in grads else "无梯度", "g" if k in grads else "sub")
        line = {"lz": [(ox + 195, 142), (ox + 195, 111)], "zu": [(ox + 165, 88), (ox + 147, 88)], "zb": [(ox + 170, 111), (ox + 142, 142)],
                "ux": [(ox + 86, 88), (ox + 68, 88)], "uw": [(ox + 91, 111), (ox + 63, 142)]}
        for k, pts in line.items():
            if not grads or k in dashed:
                f.seg(pts, "sv")
            else:
                f.path(pts, "gl", "gh")
        for k in cuts:
            (x0, y0), (x1, y1) = line[k]
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            f.seg([(mx - 5, my - 5), (mx + 5, my + 5)], "cut")
            f.seg([(mx - 5, my + 5), (mx + 5, my - 5)], "cut")
        f.text(ox + 116, 206, result, "g")

    panel(4, "冻结参数", "w.requires_grad_(False)", {"loss": 1, "z": 3, "u": 3, "b": 3, "x": 12}, ("uw",), ("uw",), "只有 w 得不到梯度")
    panel(244, "切断一条边", "z = u.detach() + b", {"loss": 1, "z": 3, "b": 3}, ("zu",), ("zu", "ux", "uw"), "u 和它之前的变量都没有梯度")
    panel(484, "整段不建图", "with torch.no_grad():", {}, (), (), "没有图，不能反向")
    f.save()


if __name__ == "__main__":
    io()
    graph()
    lm()
    cut()
