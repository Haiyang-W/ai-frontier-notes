"""Checks from WRITING_SOP.md §10 for a built page.

1. No KaTeX errors.
2. Tags are balanced (void elements and SVG internals skipped).
3. Every href="#…" has a matching id; ids are unique.
4. Chapters are numbered from 1 within each part, sections from 1 within each chapter.
5. Every figure is numbered by chapter ("图 2.3"; part intros and conclusions "图 五.1"), numbers
   run 1, 2, 3 … within each chapter or part, and every "图 X.k" reference points to an existing
   figure of the same part ("第三部分图 2.3" for another part). A figure of a cited paper
   ("论文图 3") is not a reference.
6. Every "第 X 章" / "第 X.Y 节" reference, figure labels included, exists in the part it names
   ("第三部分第 2.4 节"), or in the current part when it names none.
   The articles of 第一部分 have no number. Each is checked on its own: sections and figures run
   1, 2, 3 …, "第 3 节" and "图 5" stay inside the article, and "第 N 章" is an error there.
7. Every chapter title is followed by its date and reading-time line (scripts/chapter_meta.py).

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

    text = re.sub(r"<(script|style)\b.*?</\1>", "", s, flags=re.S)
    # The number comes from the visible title; the ids are stable names that do not follow the order.
    parts = [(m.group(1), m.start()) for m in re.finditer(r'<h1 id="part-\d"[^>]*><span>第([一二三四五六])部分', text)]
    order = "".join(p for p, _ in parts)
    print(f"part order: {order}")
    ok &= order == "一二三四五六"
    parts = [(p, text[a:b]) for (p, a), b in zip(parts, [a for _, a in parts[1:]] + [len(text)])]

    # A unit is the scope of an unnamed reference: a part, or one article of 第一部分.
    units, articles = [], set()
    for p, body in parts:
        if p != "一":
            units.append((p, f"第{p}部分", body))
            continue
        for i, piece in enumerate(re.split(r'(?=<h2 id=")', body)):
            key = re.match(r'<h2 id="([^"]+)"', piece).group(1) if i else p
            articles.add(key)
            units.append((key, f"第一部分 {key}" if i else "第一部分导语", piece))

    heads, num_errs = {}, []
    for p, name, body in units:
        titles = [re.sub(r"<[^>]+>", "", t) for t in re.findall(r"<h[234]\b[^>]*>(.*?)</h[234]>", body, re.S)]
        pat = r"(第 \d+ 章)|(\d+(?:\.\d+)*) " if p in articles else r"第 (\d+) 章|(\d+(?:\.\d+)+) "
        nums = [m.group(1) or m.group(2) for m in (re.match(pat, t) for t in titles) if m]
        last = {}
        for n in nums:
            if not re.fullmatch(r"[\d.]+", n):
                num_errs.append(f"{name}: numbered article title {n}")
                continue
            up, _, k = n.rpartition(".")
            if int(k) != last.get(up, 0) + 1 or (up and up not in nums):
                num_errs.append(f"{name} {n} after {up + '.' if up else ''}{last.get(up, 0)}")
            last[up] = int(k)
        heads[p] = set(nums)
    print(f"parts: {len(parts)}, articles: {len(articles) - 1}, chapter and section numbering errors: {len(num_errs)}")
    for e in num_errs[:10]:
        print("  ", e)
    ok &= not num_errs

    labels, fig_errs = set(), []
    for p, name, body in units:
        unit, count = p, {}
        body = re.sub(r"<svg\b.*?</svg>", "", body, flags=re.S)
        for m in re.finditer(r'<h2 id="[^"]+">(.*?)</h2>|<figcaption>(.*?)</figcaption>', body, re.S):
            if m.group(1) is not None:
                ch = re.match(r"第 (\d+) 章", re.sub(r"<[^>]+>", "", m.group(1)))
                unit = ch.group(1) if ch else p  # a part conclusion: back to the part's own numbering
                continue
            cap = re.match(r"图 (\S+?)\u3000", m.group(2))
            count[unit] = count.get(unit, 0) + 1
            want = str(count[unit]) if p in articles else f"{unit}.{count[unit]}"
            if not cap:
                fig_errs.append(f"unnumbered figure in {name} {unit}: {m.group(2)[:30]!r}")
                continue
            if cap.group(1) != want:
                fig_errs.append(f"{name} 图 {cap.group(1)} should be 图 {want}")
            labels.add((p, cap.group(1)))
    print(f"figures: {len(labels)}, numbering errors: {len(fig_errs)}")
    for e in fig_errs[:10]:
        print("  ", e)

    bad, old_style, bad_refs, n_refs = [], [], [], 0
    for p, name, body in units:
        plain = re.sub(r"<[^>]+>", "", re.sub(r"<figcaption>图 \S+?\u3000", "<figcaption>", re.sub(r"<svg\b.*?</svg>", "", body, flags=re.S)))
        for m in re.finditer(r"(?:第([一二三四五六])部分)?图 ?([一二三四五六\d]+\.\d+)", plain):
            if (m.group(1) or p, m.group(2)) not in labels:
                bad.append(f"{name}: {m.group(0)}")
        for m in re.finditer(r"(?<!论文)图 ?(\d+)(?![\d.])", plain):
            if p not in articles:
                old_style.append(m.group(0))
            elif (p, m.group(1)) not in labels:
                bad.append(f"{name}: {m.group(0)}")
        body = re.sub(r"<h[234]\b.*?</h[234]>", "", body, flags=re.S)
        for m in re.finditer(r"(?:第([一二三四五六])部分)?第 ?(\d[\d.]*(?:(?:、|–| 到 )\d[\d.]*)*) ?([章节])", re.sub(r"<[^>]+>", "", body)):
            n_refs += 1
            key = m.group(1) or p
            if (key in articles and m.group(3) == "章") or any(n not in heads[key] for n in re.findall(r"\d[\d.]*", m.group(2))):
                bad_refs.append(f"{name}: {m.group(0)}")
    print(f"figure refs without figure: {bad}")
    print(f"old-style figure refs: {old_style[:10]}")
    print(f"chapter and section refs: {n_refs}, without target: {bad_refs}")
    ok &= not fig_errs and not bad and not old_style and not bad_refs

    unstamped = [m.group(1) for m in re.finditer(r'<h2 id="([^"]+)">(第 \d+ 章|第.部分(?:导读|结语)).*?</h2>(?!\n<p class="ch-meta">)', s)]
    unstamped += [m.group(1) for m in re.finditer(r'<h2 id="([^"]+)">.*?</h2>(?!\n<p class="ch-meta">)', dict(parts).get("一", ""))]
    print(f"chapters without date line: {unstamped}")
    ok &= not unstamped

    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "site/llm-basics/index.html"))
