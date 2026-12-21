"""Checks from WRITING_SOP.md §10 for a built page.

1. No KaTeX errors.
2. Tags are balanced (void elements and SVG internals skipped).
3. Every href="#…" has a matching id; ids are unique.
4. Every figure is numbered by chapter ("图 2.3"; part intros and conclusions "图 四.1"), numbers
   run 1, 2, 3 … within each chapter or part, and every "图 X.k" reference points to an existing
   figure. A figure of a cited paper ("论文图 3") is not a reference.
5. Every chapter title is followed by its date and reading-time line (scripts/chapter_meta.py).

Usage: python3 scripts/check_page.py site/llm-basics/index.html
"""
import re
import sys
from collections import Counter
from html.parser import HTMLParser

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class Balance(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.errors, self.svg = [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag == "svg":
            self.svg += 1
        if self.svg or tag in VOID:
            return
        self.stack.append((tag, self.getpos()))

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag == "svg":
            self.svg -= 1
            return
        if self.svg or tag in VOID:
            return
        if self.stack and self.stack[-1][0] == tag:
            self.stack.pop()
            return
        self.errors.append(f"unexpected </{tag}> at {self.getpos()}, open: {self.stack[-1] if self.stack else None}")
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break


def main(path):
    s = open(path, encoding="utf-8").read()
    ok = True

    n = s.count("katex-error")
    print(f"katex-error: {n}")
    ok &= n == 0

    b = Balance()
    b.feed(s)
    errs = b.errors + [f"unclosed <{t}> at {p}" for t, p in b.stack if t not in ("html", "body", "head")]
    print(f"tag errors: {len(errs)}")
    for e in errs[:10]:
        print("  ", e)
    ok &= not errs

    ids = re.findall(r'\sid="([^"]+)"', s)
    dup = [k for k, v in Counter(ids).items() if v > 1]
    missing = sorted({h for h in re.findall(r'href="#([^"]+)"', s) if h not in set(ids)})
    print(f"duplicate ids: {dup}")
    print(f"missing anchors: {missing}")
    ok &= not dup and not missing

    text = re.sub(r"<svg\b.*?</svg>", "", s, flags=re.S)
    text = re.sub(r"<(script|style)\b.*?</\1>", "", text, flags=re.S)
    cn = {"1": "一", "2": "二", "3": "三", "4": "四", "5": "五", "6": "六"}
    unit, labels, fig_errs = None, [], []
    count = {}
    for m in re.finditer(r'<h1 id="part-(\d)"|<h2 id="[^"]+">(.*?)</h2>|<figcaption>(.*?)</figcaption>', text, re.S):
        if m.group(1):
            unit = cn[m.group(1)]
        elif m.group(2) is not None:
            ch = re.match(r"第 (\d+) 章", re.sub(r"<[^>]+>", "", m.group(2)))
            if ch:
                unit = ch.group(1)
            elif unit and not unit.isdigit():
                pass
            else:  # a part conclusion: back to the part's own numbering
                part = re.findall(r'<h1 id="part-(\d)"', text[: m.start()])
                unit = cn[part[-1]] if part else None
        else:
            cap = re.match(r"图 (\S+?)\.(\d+)\u3000", m.group(3))
            count[unit] = count.get(unit, 0) + 1
            if not cap:
                fig_errs.append(f"unnumbered figure in {unit}: {m.group(3)[:30]!r}")
                continue
            if cap.group(1) != unit or int(cap.group(2)) != count[unit]:
                fig_errs.append(f"图 {cap.group(1)}.{cap.group(2)} should be 图 {unit}.{count[unit]}")
            labels.append(f"{cap.group(1)}.{cap.group(2)}")
    print(f"figures: {len(labels)}, numbering errors: {len(fig_errs)}")
    for e in fig_errs[:10]:
        print("  ", e)
    body = re.sub(r"<figcaption>图 \S+?\u3000", "<figcaption>", text)
    plain = re.sub(r"<[^>]+>", "", body)
    refs = set(re.findall(r"图 ?([一二三四五六\d]+\.\d+)", plain))
    bad = sorted(r for r in refs if r not in set(labels))
    old_style = [m.group(0) for m in re.finditer(r"(?<!论文)图 ?\d+(?![\d.])", plain)]
    print(f"figure refs without figure: {bad}")
    print(f"old-style figure refs: {old_style[:10]}")
    ok &= not fig_errs and not bad and not old_style

    unstamped = [m.group(1) for m in re.finditer(r'<h2 id="([^"]+)">(第 \d+ 章|第.部分结语).*?</h2>(?!\n<p class="ch-meta">)', s)]
    print(f"chapters without date line: {unstamped}")
    ok &= not unstamped

    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "site/llm-basics/index.html"))
