"""Small SVG helper for figures in site/llm-basics.

Uses only the page's CSS classes (.grid .axis .tick .axl .lab .lab2 .lab3 .ln .s1 .s2 .s3
.s1f .s2f .s3f .ref) and theme variables, so figures follow light / dark mode.

    fig = Fig(720, 300, "aria label")
    ax = fig.axes(x0=70, x1=690, y0=30, y1=250, xlim=(0, 1), ylim=(0, 1))
    ax.grid(xticks=[...], yticks=[...], fmt=...)
    ax.line([(x, y), ...], "s1", dash=None)
    fig.save("path.svg")

Boxes for diagrams: fig.box(x, y, w, h, text, kind) where kind is "soft" (bg-soft fill),
"s1"/"s2"/"s3" (tinted fill with coloured border) or "plain".
Run with PNG preview: python3 fig_script.py --png  (needs ImageMagick `convert`).
"""
import html
import subprocess
import sys

PREVIEW_CSS = """
svg{--s1:#257de0;--s2:#f47230;--s3:#00b894;--text:#22252a;--muted:#6b7078;--line:#e5e2db;
--bg-soft:#f3f1ec;--card:#ffffff;--sans:sans-serif;background:#fff}
text{font-family:'Noto Sans CJK SC',sans-serif}
.tick{font-size:12px;fill:var(--muted)}.axl{font-size:13px;fill:var(--text)}
.lab{font-size:13px;font-weight:600;fill:var(--text)}.lab2,.lab3{font-size:12px;fill:var(--muted)}
.lab3{fill:var(--text);paint-order:stroke;stroke:var(--card);stroke-width:5px;stroke-linejoin:round}
.grid{stroke:var(--line);stroke-width:1}.axis{stroke:var(--muted);stroke-width:1;opacity:.6}
.ln{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.ln.s1{stroke:var(--s1)}.ln.s2{stroke:var(--s2)}.ln.s3{stroke:var(--s3)}
.ref{stroke:var(--muted);stroke-width:1.5;stroke-dasharray:5 4}
.s1f{fill:var(--s1)}.s2f{fill:var(--s2)}.s3f{fill:var(--s3)}
"""

BOX_STYLE = {
    "soft": "fill:var(--bg-soft);stroke:var(--line);stroke-width:1.2",
    "plain": "fill:var(--card);stroke:var(--line);stroke-width:1.2",
    "s1": "fill:var(--s1);fill-opacity:.12;stroke:var(--s1);stroke-width:1.4",
    "s2": "fill:var(--s2);fill-opacity:.12;stroke:var(--s2);stroke-width:1.4",
    "s3": "fill:var(--s3);fill-opacity:.14;stroke:var(--s3);stroke-width:1.4",
}


def esc(t):
    return html.escape(str(t), quote=False)


def rich(t):
    """Escape text and turn x^{ab} / x^ab / x_{ab} / x_ab into SVG superscript / subscript tspans."""
    import re
    out, pos = [], 0
    for m in re.finditer(r"([\^_])(\{([^}]*)\}|([A-Za-z0-9]+))", str(t)):
        out.append(esc(t[pos:m.start()]))
        body = m.group(3) if m.group(3) is not None else m.group(4)
        shift = "super" if m.group(1) == "^" else "sub"
        out.append(f'<tspan baseline-shift="{shift}" style="font-size:72%">{esc(body)}</tspan>')
        pos = m.end()
    out.append(esc(t[pos:]))
    return "".join(out)


class Axes:
    def __init__(self, fig, x0, x1, y0, y1, xlim, ylim):
        self.f, self.x0, self.x1, self.y0, self.y1 = fig, x0, x1, y0, y1
        self.xlim, self.ylim = xlim, ylim

    def X(self, x):
        a, b = self.xlim
        return self.x0 + (x - a) / (b - a) * (self.x1 - self.x0)

    def Y(self, y):
        a, b = self.ylim
        return self.y1 - (y - a) / (b - a) * (self.y1 - self.y0)

    def grid(self, xticks=(), yticks=(), xfmt=str, yfmt=str, xlabel=None, ylabel=None):
        o = self.f.out
        for y in yticks:
            o.append(f'<line class="grid" x1="{self.x0}" x2="{self.x1}" y1="{self.Y(y):.1f}" y2="{self.Y(y):.1f}"/>')
            o.append(f'<text class="tick" x="{self.x0-8}" y="{self.Y(y)+4:.1f}" text-anchor="end">{esc(yfmt(y))}</text>')
        for x in xticks:
            o.append(f'<line class="grid" x1="{self.X(x):.1f}" x2="{self.X(x):.1f}" y1="{self.y0}" y2="{self.y1}"/>')
            o.append(f'<text class="tick" x="{self.X(x):.1f}" y="{self.y1+16}" text-anchor="middle">{esc(xfmt(x))}</text>')
        o.append(f'<line class="axis" x1="{self.x0}" x2="{self.x1}" y1="{self.y1}" y2="{self.y1}"/>')
        o.append(f'<line class="axis" x1="{self.x0}" x2="{self.x0}" y1="{self.y0}" y2="{self.y1}"/>')
        if xlabel:
            o.append(f'<text class="axl" x="{(self.x0+self.x1)/2:.1f}" y="{self.y1+38}" text-anchor="middle">{esc(xlabel)}</text>')
        if ylabel:
            cy = (self.y0 + self.y1) / 2
            o.append(f'<text class="axl" transform="translate({self.x0-48},{cy:.1f}) rotate(-90)" text-anchor="middle">{esc(ylabel)}</text>')

    def line(self, pts, cls="s1", dash=None):
        d = " ".join(("M" if i == 0 else "L") + f"{self.X(x):.1f},{self.Y(y):.1f}" for i, (x, y) in enumerate(pts))
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.f.out.append(f'<path class="ln {cls}" d="{d}"{ds}/>')

    def dot(self, x, y, cls="s1", r=4.5):
        self.f.out.append(f'<circle cx="{self.X(x):.1f}" cy="{self.Y(y):.1f}" r="{r}" class="{cls}f"/>')

    def bar(self, x, w, y, cls="s1", base=0):
        xa, xb = self.X(x - w / 2), self.X(x + w / 2)
        ya, yb = self.Y(y), self.Y(base)
        self.f.out.append(f'<rect class="{cls}f" x="{xa:.1f}" y="{min(ya,yb):.1f}" width="{xb-xa:.1f}" height="{abs(yb-ya):.1f}"/>')

    def vref(self, x):
        self.f.out.append(f'<line class="ref" x1="{self.X(x):.1f}" x2="{self.X(x):.1f}" y1="{self.y0}" y2="{self.y1}"/>')

    def text(self, x, y, t, cls="lab3", anchor="start", dx=0, dy=0):
        self.f.text(self.X(x) + dx, self.Y(y) + dy, t, cls, anchor)


class Fig:
    def __init__(self, w, h, label):
        self.w, self.h, self.label, self.out = w, h, label, []

    def axes(self, x0, x1, y0, y1, xlim, ylim):
        return Axes(self, x0, x1, y0, y1, xlim, ylim)

    def text(self, x, y, t, cls="lab", anchor="start", weight=None):
        st = f' style="font-weight:{weight}"' if weight else ""
        self.out.append(f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{st}>{rich(t)}</text>')

    def box(self, x, y, w, h, text="", kind="soft", cls="lab", sub=None, rx=8):
        self.out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" style="{BOX_STYLE[kind]}"/>')
        if text:
            cy = y + h / 2 + (4 if sub is None else -3)
            self.text(x + w / 2, cy, text, cls, "middle")
        if sub:
            self.text(x + w / 2, y + h / 2 + 14, sub, "lab2", "middle")

    def arrow(self, x1, y1, x2, y2, dash=False, color="var(--muted)"):
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        hx, hy = x2 - 8 * math.cos(a), y2 - 8 * math.sin(a)
        p1 = (hx + 4 * math.sin(a), hy - 4 * math.cos(a))
        p2 = (hx - 4 * math.sin(a), hy + 4 * math.cos(a))
        ds = ' stroke-dasharray="5 4"' if dash else ""
        self.out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{hx:.1f}" y2="{hy:.1f}" style="stroke:{color};stroke-width:1.5"{ds}/>')
        self.out.append(f'<path d="M{x2:.1f},{y2:.1f} L{p1[0]:.1f},{p1[1]:.1f} L{p2[0]:.1f},{p2[1]:.1f} Z" style="fill:{color}"/>')

    def raw(self, s):
        self.out.append(s)

    def svg(self):
        return (f'<svg viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{esc(self.label)}">'
                + "".join(self.out) + "</svg>")

    def save(self, path):
        open(path, "w", encoding="utf-8").write(self.svg())
        if "--png" in sys.argv:
            png = path.rsplit(".", 1)[0] + ".png"
            tmp = png + ".svg"
            open(tmp, "w", encoding="utf-8").write(preview_svg(self.svg()))
            subprocess.run(["convert", "-density", "144", tmp, png], check=False)
            print("preview:", png)


COLORS = {"s1": "#257de0", "s2": "#f47230", "s3": "#00b894", "text": "#22252a", "muted": "#6b7078",
          "line": "#e5e2db", "bg-soft": "#f3f1ec", "card": "#ffffff"}
FONT = "font-family:AR PL UMing CN;"
CLASS_STYLE = {
    "tick": FONT + "font-size:12px;fill:var(--muted)",
    "axl": FONT + "font-size:13px;fill:var(--text)",
    "lab": FONT + "font-size:13px;font-weight:600;fill:var(--text)",
    "lab2": FONT + "font-size:12px;fill:var(--muted)",
    "lab3": FONT + "font-size:12px;fill:var(--text)",
    "grid": "stroke:var(--line);stroke-width:1",
    "axis": "stroke:var(--muted);stroke-width:1",
    "ref": "stroke:var(--muted);stroke-width:1.5;stroke-dasharray:5 4",
    "s1f": "fill:var(--s1)", "s2f": "fill:var(--s2)", "s3f": "fill:var(--s3)",
}


def preview_svg(svg):
    """Inline class styles and theme colours so ImageMagick's renderer can draw the figure."""
    import re

    def repl(m):
        classes = m.group(1).split()
        if "ln" in classes:
            c = next((k for k in classes if k in ("s1", "s2", "s3")), "s1")
            st = f"fill:none;stroke-width:2;stroke:var(--{c})"
        else:
            st = ";".join(CLASS_STYLE.get(k, "") for k in classes)
        return f'style="{st}"'

    out = re.sub(r'class="([^"]+)"', repl, svg)
    # merge duplicated style attributes (class-derived + explicit)
    out = re.sub(r'style="([^"]*)"([^>]*?) style="([^"]*)"', r'style="\1;\3"\2', out)
    out = re.sub(r'(<text[^>]*?)style="', r'\1style="' + FONT, out)
    for k, v in COLORS.items():
        out = out.replace(f"var(--{k})", v)
    out = out.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    return out.replace(">", '><rect width="100%" height="100%" fill="#fff"/>', 1)
