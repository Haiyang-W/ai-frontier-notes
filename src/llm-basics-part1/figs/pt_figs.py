"""Hand-drawn figures of 第二部分第 8 章 (PyTorch 与反向传播).

    python3 src/llm-basics-part1/figs/pt_figs.py OUTDIR
    writes pt-modes.svg (图 8.1), pt-graph.svg (图 8.2), pt-lm.svg (图 8.3) and pt-cut.svg (图 8.5)

The SVGs are pasted into index.html, where 第二至四部分 are edited directly. All but pt-lm draw the
running example u = wx, h = x + u, L = (h - 7)^2 / 2 with x = 2, w = 4 in one layout: x top left,
w bottom left, u below h, loss on the right. Colours: green = parameter, blue = intermediate result,
purple = loss, orange = gradient (in the forward-mode panel of pt-modes: orange = derivative with
respect to w, blue = with respect to x). pt-lm is the matrix version and keeps the names x, W and h.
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


# ---------- 图 8.1: forward mode and reverse mode on the same graph ----------
def modes():
    f = Svg("pt-modes", 720, 232, "同一个例子的两种求导顺序。左：前向模式从参数推向 loss，每个节点记录对 w 和 x 的导数，loss 处得到 6 和 15。右：反向模式从 loss 推向参数，每个节点只记录 loss 对它的导数，w 处得到 6，x 处得到 3 加 12 等于 15。")

    def panel(ox, title, sub, vals, forward, result):
        f.rect("frame", ox, 4, 354, 224, 8)
        f.text(ox + 177, 22, title, "hd")
        f.text(ox + 177, 42, sub, "sub")
        pos = {"x": (ox + 54, 90, 88), "w": (ox + 54, 168, 88), "u": (ox + 188, 168, 88), "h": (ox + 188, 90, 88), "l": (ox + 306, 90, 78)}
        name = {"x": "x = 2", "w": "w = 4", "u": "u = 8", "h": "h = 10", "l": "loss = 4.5"}
        for k, (cx, cy, bw) in pos.items():
            f.rect("leaf" if k in "xw" else "loss" if k == "l" else "op", cx - bw / 2, cy - 22, bw, 44)
            f.text(cx, cy - 9, name[k])
            f.text(cx, cy + 10, vals[k], "g")
        edges = {  # points in forward direction, local derivative, label position
            "xh": ([(ox + 101, 90), (ox + 141, 90)], "× 1", (ox + 121, 79)),
            "xu": ([(ox + 101, 106), (ox + 141, 152)], "× 4", (ox + 107, 133)),
            "wu": ([(ox + 101, 174), (ox + 141, 174)], "× 2", (ox + 121, 187)),
            "uh": ([(ox + 188, 143), (ox + 188, 115)], "× 1", (ox + 207, 129)),
            "hl": ([(ox + 235, 90), (ox + 264, 90)], "× 3", (ox + 249, 79)),
        }
        for pts, m, (lx, ly) in edges.values():
            f.path(pts if forward else pts[::-1], *(("line", "ah") if forward else ("gl", "gh")))
            f.text(lx, ly, m, "sub")
        f.text(ox + 177, 212, result, "hd")

    two = lambda a, b: f'{a}<tspan class="sub">，</tspan><tspan class="b">{b}</tspan>'
    panel(4, "前向模式：从参数推向 loss", '方框内是该变量对 <tspan class="g">w</tspan>、<tspan class="b">x</tspan> 的导数',
          {"x": two(0, 1), "w": two(1, 0), "u": two(2, 4), "h": two(2, 5), "l": two(6, 15)}, True, "有多少个参数，每个节点就记多少个数")
    panel(362, "反向模式：从 loss 推向参数", '方框内是 loss 对该变量的<tspan class="g">导数</tspan>',
          {"x": "3 + 12 = 15", "w": "6", "u": "3", "h": "3", "l": "1"}, False, "无论多少个参数，每个节点只记一个数")
    f.save()


# ---------- 图 8.2: what PyTorch records while the three lines run ----------
def graph():
    f = Svg("pt-graph", 720, 216, "执行三行代码后记下的计算图：乘法节点保存 w 和 x，加法节点不保存数值，loss 节点保存 h 减 7；箭头从每个节点指向它的输入，最后到达 x 和 w 的 AccumulateGrad。")

    def node(cls, x, y, w, code, fn, saved, h=66):
        f.rect(cls, x, y, w, h)
        f.text(x + w / 2, y + 15, code, "mono")
        f.text(x + w / 2, y + 34, fn, "sub")
        f.text(x + w / 2, y + 52, saved)

    node("leaf", 14, 12, 126, "x", "AccumulateGrad", "累加到 x.grad")
    node("leaf", 14, 138, 126, "w", "AccumulateGrad", "累加到 w.grad")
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
    f.text(564, 163, "next_functions", "mono st")
    f.text(564, 181, "反向沿它执行", "sub st")
    f.save()


# ---------- 图 8.3: forward and backward of a small language model ----------
def lm():
    f = Svg("pt-lm", 720, 418, "左列从上往下是前向：查表、矩阵乘、ReLU、残差相加、LM Head、交叉熵；右列从下往上是对应的反向规则；中间的虚线是要从前向保存到反向的数值。")
    bar = lambda s: f'<tspan class="it">{s}\u0304</tspan>'
    it = lambda s: f'<tspan class="it">{s}</tspan>'
    sp = lambda s: f'<tspan style="font-size:11px" dy="-5">{s}</tspan><tspan dy="5">\u200b</tspan>'
    rows = [
        ("查表", f"{it('x')} = {it('E')}[ids]", "ids", f"两份相加得 {bar('x')}，加回 {bar('E')} 中对应的行", True),
        ("矩阵乘", f"{it('a')} = {it('x')}{it('W')}", f"{it('x')}，{it('W')}", f"{bar('W')} = {it('x')}{sp('⊤')}{bar('a')}，  {bar('a')}{it('W')}{sp('⊤')} 传给 {it('x')}", True),
        ("ReLU", f"{it('r')} = relu({it('a')})", it("r"), f"{bar('a')} = {bar('r')} ⊙ [{it('r')} &gt; 0]", False),
        ("残差相加", f"{it('h')} = {it('x')} + {it('r')}", "", f"{bar('h')} 原样传给 {it('r')} 和 {it('x')}", False),
        ("LM Head", f"{it('z')} = {it('h')}{it('U')}", f"{it('h')}，{it('U')}", f"{bar('U')} = {it('h')}{sp('⊤')}{bar('z')}，  {bar('h')} = {bar('z')}{it('U')}{sp('⊤')}", True),
        ("交叉熵", "loss", f"log {it('p')}，{it('y')}", f"{bar('z')} = ({it('p')} − onehot({it('y')})) / {it('n')}", False),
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


# ---------- 图 8.5: three ways to stop a gradient, on the running example ----------
def cut():
    f = Svg("pt-cut", 720, 226, "同一个例子的三种写法。冻结 w：w 没有梯度，x 的梯度仍是 15。对 u 用 detach：h 到 u 断开，x 的梯度只剩 3，w 没有梯度。no_grad：没有计算图，不能反向。")

    def panel(ox, title, code, grads, edges, cuts, dashed, result):
        f.rect("frame", ox, 4, 232, 218, 8)
        f.text(ox + 116, 22, title, "hd")
        f.text(ox + 116, 42, code, "mono")
        pos = {"x": (ox + 38, 88), "w": (ox + 38, 164), "u": (ox + 125, 164), "h": (ox + 125, 88), "loss": (ox + 199, 88)}
        kind = {"x": "leaf", "w": "leaf", "u": "op", "h": "op", "loss": "loss"}
        for k, (cx, cy) in pos.items():
            bw = 50 if k == "loss" else 58
            f.rect(kind[k] if k in grads else "old", cx - bw / 2, cy - 20, bw, 40)
            f.text(cx, cy - 9, k)
            f.text(cx, cy + 9, f"梯度 {grads[k]}" if k in grads else "无梯度", "g" if k in grads else "sub")
        line = {"lh": [(ox + 173, 88), (ox + 156, 88)], "hx": [(ox + 95, 88), (ox + 69, 88)], "hu": [(ox + 125, 110), (ox + 125, 142)],
                "ux": [(ox + 95, 148), (ox + 58, 110)], "uw": [(ox + 95, 170), (ox + 69, 170)]}
        label = {"hx": (ox + 82, 77), "hu": (ox + 135, 126), "ux": (ox + 89, 125)}
        for k, t in edges.items():
            f.path(line[k], "gl", "gh")
            if t:
                f.text(*label[k], t, "g")
        for k in dashed:
            f.seg(line[k], "sv")
        for k in cuts:
            (x0, y0), (x1, y1) = line[k]
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            f.seg([(mx - 5, my - 5), (mx + 5, my + 5)], "cut")
            f.seg([(mx - 5, my + 5), (mx + 5, my - 5)], "cut")
        f.text(ox + 116, 206, result, "g")

    panel(4, "冻结参数", "w.requires_grad_(False)", {"loss": 1, "h": 3, "u": 3, "x": 15},
          {"lh": "", "hx": "3", "hu": "3", "ux": "12"}, ("uw",), ("uw",), "x 的梯度不变，仍是 15")
    panel(244, "切断一条边", "h = x + u.detach()", {"loss": 1, "h": 3, "x": 3},
          {"lh": "", "hx": "3"}, ("hu",), ("hu", "ux", "uw"), "x 只剩直接来自 h 的 3")
    panel(484, "整段不建图", "with torch.no_grad():", {}, {}, (), (), "没有图，不能反向")
    f.save()


if __name__ == "__main__":
    modes()
    graph()
    lm()
    cut()
