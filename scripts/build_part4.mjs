// Build Part 4 (DeepSeek tech reports) of site/llm-basics/index.html.
//
// Sources: src/llm-basics-part4/chNN.html, plain HTML with $…$ / $$…$$ math.
// The script pre-renders math with KaTeX (HTML output, same as the rest of the
// page), adds heading anchors, and replaces everything between the PART4
// markers in index.html. It also updates the sidebar TOC, the knowledge map
// and the part / chapter counts in the page header. Safe to run repeatedly.
//
// Usage: node scripts/build_part4.mjs [path/to/katex]   (default: require('katex'))

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const require = createRequire(import.meta.url);
const katex = require(process.argv[2] || 'katex');

const srcDir = path.join(root, 'src/llm-basics-part4');
const pagePath = path.join(root, 'site/llm-basics/index.html');

const PART_ID = 'part-4';
const PART_TITLE = '第四部分 · 技术报告解读：DeepSeek';
const PART_SHORT = '技术报告解读：DeepSeek';
const PART_TOC = '第四部分 · DeepSeek 技术报告';

function renderMath(html, file) {
  // Protect <svg>…</svg> and <pre>…</pre>: no math there.
  const keep = [];
  html = html.replace(/<(svg|pre)\b[\s\S]*?<\/\1>/g, (m) => {
    keep.push(m);
    return `\u0000${keep.length - 1}\u0000`;
  });
  const opts = (display) => ({ displayMode: display, output: 'html', throwOnError: false, strict: 'ignore' });
  html = html.replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => {
    const out = katex.renderToString(tex.trim(), opts(true));
    if (out.includes('katex-error')) console.error(`KaTeX error in ${file}: ${tex}`);
    return out;
  });
  html = html.replace(/(^|[^\\])\$([^$\n]+?)\$/g, (_, pre, tex) => {
    const out = katex.renderToString(tex, opts(false));
    if (out.includes('katex-error')) console.error(`KaTeX error in ${file}: ${tex}`);
    return pre + out;
  });
  html = html.replace(/\\\$/g, '$');
  return html.replace(/\u0000(\d+)\u0000/g, (_, i) => keep[+i]);
}

function addAnchors(html) {
  return html.replace(/<(h2|h3)( id="([^"]+)"[^>]*)>([\s\S]*?)<\/\1>/g, (m, tag, attrs, id, body) => {
    if (body.includes('class="anchor"')) return m;
    return `<${tag}${attrs}>${body}<a class="anchor" href="#${id}" aria-label="链接到本节">#</a></${tag}>`;
  });
}

const files = fs.readdirSync(srcDir).filter((f) => /^ch\d+\.html$/.test(f)).sort();
const chapters = [];
let body = '';
for (const f of files) {
  let html = fs.readFileSync(path.join(srcDir, f), 'utf8');
  const h2 = html.match(/<h2 id="([^"]+)">第 (\d+) 章 ([^<]+)<\/h2>/);
  if (!h2) throw new Error(`${f}: missing <h2 id=…>第 N 章 …</h2>`);
  chapters.push({ id: h2[1], no: h2[2], title: h2[3].trim() });
  html = html.replace(/<!-- FIG:([\w-]+) -->/g, (_, name) => {
    const svg = path.join(srcDir, 'figs', name + '.svg');
    if (!fs.existsSync(svg)) throw new Error(`${f}: missing figure ${svg}`);
    return fs.readFileSync(svg, 'utf8').trim();
  });
  html = addAnchors(renderMath(html, f));
  body += html.trim() + '\n<hr />\n';
}

let page = fs.readFileSync(pagePath, 'utf8');

function replaceBetween(text, begin, end, content, anchorBefore, where) {
  const b = text.indexOf(begin);
  if (b >= 0) {
    const e = text.indexOf(end, b);
    return text.slice(0, b) + begin + '\n' + content + end + text.slice(e + end.length);
  }
  const i = text.indexOf(anchorBefore);
  if (i < 0) throw new Error(`anchor not found: ${anchorBefore.slice(0, 60)}`);
  const at = where === 'after' ? i + anchorBefore.length : i;
  return text.slice(0, at) + begin + '\n' + content + end + '\n' + text.slice(at);
}

// 1. Main content, before the global reference section.
page = replaceBetween(
  page,
  '<!-- PART4:BEGIN -->',
  '<!-- PART4:END -->',
  `<h1 id="${PART_ID}" class="part-title"><span>${PART_TITLE}</span></h1>\n` + body,
  '<h2 id="sec-31">',
  'before'
);

// 2. Sidebar TOC, after the Part 3 list.
// Short sidebar labels keep every TOC entry on one line; the full title is the tooltip.
const TOC_SHORT = {
  28: 'DeepSeek LLM', 29: 'DeepSeek-V2：MLA 与 MoE', 30: 'DeepSeek-V3', 31: 'DeepSeek-R1',
  32: 'DeepSeek-V3.1 与 V3.2', 33: 'DeepSeek-V4：百万上下文', 34: 'DeepSeek-V4.1-Flash',
  35: 'DeepSeekMoE', 36: '无辅助损失均衡', 37: 'ESFT', 38: 'NSA', 39: 'mHC', 40: 'Engram',
  41: 'Math-Shepherd', 42: 'DeepSeekMath 与 GRPO', 43: 'DeepSeek-GRM', 44: 'DeepSeekMath-V2',
  45: 'DeepSeek-Prover', 46: 'Prover-V1.5', 47: 'Prover-V2', 48: 'DeepSeek-Coder', 49: 'Coder-V2', 50: 'CodeI/O',
  51: 'Fire-Flyer AI-HPC', 52: 'DualPath', 53: 'DSpark', 54: 'DSec', 55: 'DeepSeek-VL', 56: 'Janus', 57: 'JanusFlow',
  58: 'DeepSeek-VL2', 59: 'Janus-Pro', 60: 'DeepSeek-OCR', 61: 'DeepSeek-OCR 2', 27: 'DeepSeek 全景', 62: '总结',
};
const toc =
  `<li class="toc-part"><a href="#${PART_ID}" title="${PART_TITLE}">${PART_TOC}</a><ul>\n` +
  chapters.map((c) => `<li class="toc-ch"><a href="#${c.id}" title="第 ${c.no} 章 ${c.title}"><span class="tn">${c.no}</span><span class="tt">${TOC_SHORT[c.no] || c.title}</span></a></li>`).join('\n') +
  '\n</ul></li>\n';
page = replaceBetween(
  page,
  '<!-- PART4-TOC:BEGIN -->',
  '<!-- PART4-TOC:END -->',
  toc,
  '<li class="toc-ch"><a href="#sec-26" title="第 26 章 RL 训练系统"><span class="tn">26</span><span class="tt">RL 训练系统</span></a></li>\n</ul></li>\n',
  'after'
);

// 3. Knowledge map, after the Part 3 section.
const kmap =
  `<section class="kpart"><a class="khead" href="#${PART_ID}"><span class="kno">第四部分</span>${PART_SHORT}</a><ul>\n` +
  chapters.map((c) => `<li><a href="#${c.id}"><b>${c.no}</b>${c.title}</a></li>`).join('\n') +
  '\n</ul></section>\n';
page = replaceBetween(
  page,
  '<!-- PART4-KMAP:BEGIN -->',
  '<!-- PART4-KMAP:END -->',
  kmap,
  '<li><a href="#sec-26"><b>26</b>RL 训练系统</a></li>\n</ul></section>\n',
  'after'
);

// 4. Header counts.
const total = 26 + chapters.length;
page = page.replace(/<span><b>\d+<\/b> 个部分<\/span><span><b>\d+<\/b> 章<\/span>/, `<span><b>4</b> 个部分</span><span><b>${total}</b> 章</span>`);

fs.writeFileSync(pagePath, page);
console.log(`Part 4: ${chapters.length} chapter(s): ${chapters.map((c) => c.no).join(', ')}; total ${total}`);
