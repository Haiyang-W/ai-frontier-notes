"""Checks from WRITING_SOP.md §10 for a built page.

1. No KaTeX errors.
2. Tags are balanced (void elements and SVG internals skipped).
3. Every href="#…" has a matching id; ids are unique.
4. Figure numbers are sequential and every "图 N" reference points to an existing figure.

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
    caps = [int(x) for x in re.findall(r"<figcaption>图 (\d+)", text)]
    seq = caps == list(range(1, len(caps) + 1))
    print(f"figures: {len(caps)}, sequential: {seq}")
    body = re.sub(r"<figcaption>.*?</figcaption>", "", text, flags=re.S)
    refs = sorted({int(x) for x in re.findall(r"图 ?(\d+)", re.sub(r"<[^>]+>", "", body))})
    bad = [r for r in refs if r not in caps]
    print(f"figure refs without figure: {bad}")
    ok &= seq and not bad

    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "site/llm-basics/index.html"))
