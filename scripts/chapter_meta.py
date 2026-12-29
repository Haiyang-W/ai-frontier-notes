"""Stamp each chapter of site/llm-basics/index.html with its update date and reading time.

Under every chapter title (and the part guide and conclusions) the page shows one line:

    <p class="ch-meta">更新于 <time datetime="2026-12-19">2026-12-19</time> · 约 12 分钟</p>

Dates live in src/llm-basics-chapter-meta.json, keyed by the chapter's h2 id, together with a
fingerprint of the chapter's content. Only content changes move the date (rewritten prose,
added or removed sections, figures or tables); renumbered figures, unit fixes, typos and
link fixes do not (WRITING_SOP.md §10).

Usage:
    python3 scripts/chapter_meta.py               stamp the page; list chapters whose content changed
    python3 scripts/chapter_meta.py --touch ID…   content change: set the date to today
    python3 scripts/chapter_meta.py --accept ID…  tidy-up only: keep the date (ID can be "all")
    python3 scripts/chapter_meta.py --check       exit 1 if the page is not stamped or a change is unrecorded

Reading time: 300 Chinese characters or 200 English words a minute, plus 15 s for each figure,
display formula and table; reference lists are not counted. build_parts.mjs runs this script
after rebuilding Parts 4-5.
"""
import datetime
import hashlib
import json
import math
import re
import sys
from html.parser import HTMLParser

PAGE = "site/llm-basics/index.html"
STORE = "src/llm-basics-chapter-meta.json"
META_RE = re.compile(r'\n<p class="ch-meta">.*?</p>')


def chapters(s):
    """(id, start, end) of each chapter body, start right after its </h2>."""
    marks = [(m.start(), m.end(), m.group(1), re.sub(r"<[^>]+>", "", m.group(2)))
             for m in re.finditer(r'<h2 id="([^"]+)">(.*?)</h2>', s, re.S)]
    bounds = sorted([m[0] for m in marks] + [m.start() for m in re.finditer(r'<h1 id="part-|<!-- PART\d:END -->', s)])
    # The articles of 第一部分 have no chapter number: every h2 in that block counts.
    art = (s.find("<!-- PART5:BEGIN -->"), s.find("<!-- PART5:END -->"))
    out = []
    for start, end, cid, title in marks:
        if not (re.match(r"第 \d+ 章", title) or re.search("部分(导读|结语)", title) or art[0] < start < art[1]):
            continue
        nxt = min([b for b in bounds if b > start] + [len(s)])
        out.append((cid, end, nxt))
    return out


class _Text(HTMLParser):
    """Visible prose: skips SVG and style; each formula becomes one word."""
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.stack, self.skip = [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.VOID:
            return
        cls = dict(attrs).get("class") or ""
        hide = tag in ("svg", "style", "script") or (tag == "span" and cls.split()[:1] == ["katex"])
        if hide and not self.skip:
            self.parts.append(" x ")
        self.stack.append(hide)
        self.skip += hide

    def handle_endtag(self, tag):
        if tag in self.VOID or not self.stack:
            return
        self.skip -= self.stack.pop()

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def body_text(html):
    html = META_RE.sub("", html)
    html = re.sub(r"<h4>参考文献</h4>\s*<ol.*?</ol>", "", html, flags=re.S)
    p = _Text()
    p.feed(html)
    return "".join(p.parts)


def reading_minutes(html):
    text_wo_math = body_text(html)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text_wo_math))
    words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'.\-]*", text_wo_math))
    items = html.count("<figure") + html.count('class="katex-display"') + html.count("<table")
    seconds = cjk / 300 * 60 + words / 200 * 60 + items * 15
    return max(1, math.ceil(seconds / 60))


def fingerprint(html):
    html = META_RE.sub("", html)
    html = re.sub(r"<svg\b.*?</svg>", "<svg/>", html, flags=re.S)
    text = re.sub(r"<[^>]+>", "", html)
    text = re.sub(r"图 ?[一二三四五六\d]+(\.\d+)?", "图", text)
    text = re.sub(r"\s+", "", text)
    counts = f"{html.count('<figure')}/{html.count('<table')}/{html.count('<h3')}"
    return hashlib.sha1((counts + text).encode()).hexdigest()[:16]


def meta_line(date, minutes):
    return f'\n<p class="ch-meta">更新于 <time datetime="{date}">{date}</time> · 约 {minutes} 分钟</p>'


def main(argv):
    s = open(PAGE, encoding="utf-8").read()
    store = json.load(open(STORE, encoding="utf-8"))
    today = datetime.date.today().isoformat()
    mode = argv[0] if argv else ""
    ids = argv[1:]
    chs = chapters(s)
    known = {c[0] for c in chs}
    for cid in ids:
        if cid != "all" and cid not in known:
            sys.exit(f"unknown chapter id: {cid}")

    changed, missing, out, pos = [], [], [], 0
    for cid, start, end in chs:
        body = s[start:end]
        fp = fingerprint(body)
        rec = store.get(cid)
        if rec is None:
            missing.append(cid)
            rec = store[cid] = {"date": today, "fingerprint": fp}
        if mode == "--touch" and cid in ids:
            rec.update(date=today, fingerprint=fp)
        elif mode == "--accept" and ("all" in ids or cid in ids):
            rec["fingerprint"] = fp
        if rec["fingerprint"] != fp:
            changed.append(cid)
        stripped = META_RE.sub("", body, count=1) if body.startswith('\n<p class="ch-meta">') else body
        new_body = meta_line(rec["date"], reading_minutes(stripped)) + stripped
        out.append(s[pos:start])
        out.append(new_body)
        pos = end
    out.append(s[pos:])
    new = "".join(out)

    if mode == "--check":
        ok = new == s and not changed and not missing
        print("chapter meta: " + ("OK" if ok else "FAILED"))
        if new != s:
            print("  page is not stamped or a reading time is stale: run python3 scripts/chapter_meta.py")
        for cid in changed:
            print(f"  content changed in {cid}: --touch {cid} (content) or --accept {cid} (tidy-up)")
        for cid in missing:
            print(f"  no stored date for {cid}")
        return 0 if ok else 1

    open(PAGE, "w", encoding="utf-8").write(new)
    json.dump(store, open(STORE, "w", encoding="utf-8"), ensure_ascii=False, indent=1, sort_keys=True)
    open(STORE, "a", encoding="utf-8").write("\n")
    print(f"stamped {len(chs)} chapters")
    for cid in changed:
        print(f"content changed in {cid}: run --touch {cid} if it is a content change, --accept {cid} if not")
    for cid in missing:
        print(f"new chapter {cid}: dated {today}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
