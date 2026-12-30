"""Hand-drawn figures of 第二部分第 8 章 (PyTorch 与反向传播).

    python3 src/llm-basics-part1/figs/pt_figs.py OUTDIR
    writes pt-fb.svg (图 8.1), pt-io.svg (图 8.2), pt-graph.svg (图 8.3), pt-lm.svg (图 8.4) and pt-cut.svg (图 8.6)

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


# ---------- 图 8.1: forward pass and backward pass of a one-layer MLP ----------
def fb():
    f = Svg("pt-fb", 720, 372, "单层 MLP 的前向和反向。上：前向从 x=2、w=4、b=-1 算出 z=7、a=7、loss=4.5。下：反向从 loss 的梯度 1 出发，乘 3 得 a 的梯度 3，乘 1 得 z 的梯度 3，再分别乘 4、2、1，得到 x、w、b 的梯度 12、6、3。")

    def panel(oy, title, sub, vals, forward, labels):
        f.rect("frame", 4, oy, 712, 178, 8)
        f.text(20, oy + 20, title, "hd st")
        f.text(700, oy + 20, sub, "sub en")
        pos = {"x": (92, oy + 54), "w": (92, oy + 101), "b": (92, oy + 148), "z": (304, oy + 101), "a": (466, oy + 101), "l": (628, oy + 101)}
        cls = {"x": "old", "w": "leaf", "b": "leaf", "z": "op", "a": "op", "l": "loss"}
        for k, (cx, cy) in pos.items():
            f.rect(cls[k], cx - 54, cy - 18, 108, 36)
            f.text(cx, cy, vals[k], "" if forward else "g")
        ends = {"x": [(149, oy + 54), (247, oy + 90)], "w": [(149, oy + 101), (247, oy + 101)], "b": [(149, oy + 148), (247, oy + 112)],
                "z": [(361, oy + 101), (409, oy + 101)], "a": [(523, oy + 101), (571, oy + 101)]}
        at = {"x": (208, oy + 61), "w": (174, oy + 91), "b": (208, oy + 142), "z": (385, oy + 88), "a": (547, oy + 88)}
        for k, pts in ends.items():
            f.path(pts if forward else pts[::-1], *(("line", "ah") if forward else ("gl", "gh")))
            if k in labels:
                f.text(*at[k], labels[k], "sub")
        notes = {"z": "wx + b", "a": "ReLU(z)", "l": "(a − y)² / 2，y = 4"} if forward else {"z": "z &gt; 0，ReLU 导数为 1", "a": "a − y = 7 − 4 = 3", "l": "起点"}
        for k, t in notes.items():
            f.text(pos[k][0], oy + 132, t, "sub")

    panel(4, "前向：从输入算到 loss", "方框内是变量的数值",
          {"x": "x = 2", "w": "w = 4", "b": "b = −1", "z": "z = 7", "a": "a = 7", "l": "loss = 4.5"}, True, {})
    panel(190, "反向：从 loss 算回参数", "方框内的梯度 = 后一个变量的梯度 × 箭头旁的导数",
          {"x": "x：3 × 4 = 12", "w": "w：3 × 2 = 6", "b": "b：3 × 1 = 3", "z": "z：3 × 1 = 3", "a": "a：1 × 3 = 3", "l": "loss：1"}, False,
          {"x": "× w", "w": "× x", "b": "× 1", "z": "× 1", "a": "× 3"})
    f.save()


# ---------- 图 8.2: inputs, outputs and saved values of each module ----------
def io():
    f = Svg("pt-io", 720, 330, "每个模块在前向和反向中的输入、输出和保存的数值。线性层前向输入 x=2、w=4、b=-1，输出 z=7，保存 x 和 w；反向输入 z 的梯度 3，输出 x、w、b 的梯度 12、6、3。ReLU 前向输入 z，输出 a=7，保存 a；反向输入 a 的梯度 3，输出 z 的梯度 3。Loss 前向输入 a 和 y=4，输出 4.5，保存 a 减 y 等于 3；反向输入 1，输出 a 的梯度 3。")
    d = lambda v, n: f'∂L/∂{v} = {n}'
    f.rect("frame", 4, 42, 712, 78, 8)
    f.rect("frame", 4, 208, 712, 78, 8)
    f.text(16, 57, "前向", "hd st")
    f.text(16, 223, "反向", "hd st")
    f.text(16, 164, "保存到反向", "hd st")
    cx = (212, 398, 584)
    W = 100
    names = [("线性层", "z = wx + b"), ("ReLU", "a = ReLU(z)"), ("Loss", "(a − y)² / 2")]
    backs = [("线性层", "× w，× x，× 1"), ("ReLU", "× 1（a &gt; 0）"), ("Loss", "× (a − y)")]
    saved = ['x = 2，w = 4', "a = 7", "a − y = 3"]
    for i, c in enumerate(cx):
        k = "loss" if i == 2 else "op"
        f.rect(k, c - W / 2, 60, W, 44)
        f.text(c, 73, names[i][0])
        f.text(c, 91, names[i][1], "sub")
        f.rect("old", c - W / 2, 148, W, 32)
        f.text(c, 164, saved[i])
        f.rect("gr", c - W / 2, 226, W, 44)
        f.text(c, 239, backs[i][0])
        f.text(c, 257, backs[i][1], "sub")
        f.path([(c, 107), (c, 145)], "sv", "oh")
        f.path([(c, 183), (c, 223)], "sv", "oh")
    # tensors between the modules: forward left to right, gradients right to left
    xs = [(76, 159), (265, 345), (451, 531), (637, 706)]
    for (a, b), v, g in zip(xs, ["x = 2", "z = 7", "a = 7", "4.5"], [d("x", 12), d("z", 3), d("a", 3), "1"]):
        f.path([(a, 82), (b, 82)])
        f.text((a + b) / 2, 71, v)
        f.path([(b, 248), (a, 248)], "gl", "gh")
        f.text((a + b) / 2, 236, g, "g")
    # parameters and target enter from above, parameter gradients leave below
    for x, t, k in [(182, "w = 4", "leaf"), (242, "b = −1", "leaf"), (584, "y = 4", "old")]:
        f.rect(k, x - 27, 4, 54, 26)
        f.text(x, 17, t)
        f.path([(x, 33), (x, 57)])
    for x, tx, t in [(182, 160, d("w", 6)), (242, 264, d("b", 3))]:
        f.path([(x, 273), (x, 295)], "gl", "gh")
        f.rect("leaf", tx - 48, 298, 96, 26)
        f.text(tx, 311, t, "g")
    f.save()


# ---------- 图 8.3: what PyTorch records while the three lines run ----------
def graph():
    f = Svg("pt-graph", 720, 190, "执行三行代码后记下的计算图：乘法节点保存 x，加法节点不保存数值，ReLU 节点保存 a，loss 节点保存 a 减 y；箭头从每个节点指向它的输入，最后到达 w 和 b 的 AccumulateGrad。")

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
    for x0, x1 in [(575, 550), (431, 406), (287, 262), (143, 118)]:
        f.path([(x0, 45), (x1, 45)], "gl", "gh")
    f.path([(346, 81), (346, 111)], "gl", "gh")
    f.text(646, 94, "loss.grad_fn 指向这里", "sub")
    f.path([(494, 148), (464, 148)], "gl", "gh")
    f.text(504, 139, "next_functions", "mono st")
    f.text(504, 157, "反向沿它执行", "sub st")
    f.save()


# ---------- 图 8.4: forward and backward of a small language model ----------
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


# ---------- 图 8.6: three ways to stop a gradient, on the running example ----------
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
    fb()
    io()
    graph()
    lm()
    cut()
