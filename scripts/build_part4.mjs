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

function inlineFigs(html, f) {
  return html.replace(/<!-- FIG:([\w-]+) -->/g, (_, name) => {
    const svg = path.join(srcDir, 'figs', name + '.svg');
    if (!fs.existsSync(svg)) throw new Error(`${f}: missing figure ${svg}`);
    return fs.readFileSync(svg, 'utf8').trim();
  });
}
// Chapters whose sections get an expandable sub-list in the sidebar, with short labels.
const SUB_TOC = {
  33: {
    '33.1': 'MoE 与负载均衡', '33.2': 'NSA 稀疏注意力', '33.3': 'mHC 与 Engram', '33.4': 'Math-Shepherd 与 GRPO',
    '33.5': 'GRM 与 Math-V2', '33.6': 'Prover 三代', '33.7': 'Coder 与 CodeI/O', '33.8': 'Fire-Flyer 集群',
    '33.9': 'DualPath 与 DSpark', '33.10': 'DSec 沙箱', '33.11': 'DeepSeek-VL 与 VL2', '33.12': 'Janus 系列',
    '33.13': 'DeepSeek-OCR 与 OCR 2', '33.14': '总结：背后的认知',
  },
};
const introPath = path.join(srcDir, 'intro.html');
const intro = fs.existsSync(introPath) ? renderMath(inlineFigs(fs.readFileSync(introPath, 'utf8'), 'intro.html'), 'intro.html').trim() + '\n' : '';
const files = fs.readdirSync(srcDir).filter((f) => /^ch\d+\.html$/.test(f)).sort();
const chapters = [];
let body = '';
const subs = {};
for (const f of files) {
  let html = fs.readFileSync(path.join(srcDir, f), 'utf8');
  const h2 = html.match(/<h2 id="([^"]+)">第 (\d+) 章 ([^<]+)<\/h2>/);
  if (!h2) throw new Error(`${f}: missing <h2 id=…>第 N 章 …</h2>`);
  chapters.push({ id: h2[1], no: h2[2], title: h2[3].trim() });
  if (SUB_TOC[h2[2]]) {
    subs[h2[2]] = [...html.matchAll(/<h3 id="([^"]+)">([\d.]+) ([^<]+)<\/h3>/g)].map((m) => ({ id: m[1], no: m[2], title: m[3].trim() }));
  }
  html = inlineFigs(html, f);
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
  `<h1 id="${PART_ID}" class="part-title"><span>${PART_TITLE}</span></h1>\n` + intro + body,
  '<h2 id="sec-31">',
  'before'
);

// 2. Sidebar TOC, after the Part 3 list.
// Short sidebar labels keep every TOC entry on one line; the full title is the tooltip.
const TOC_SHORT = {
  27: 'DeepSeek LLM', 28: 'DeepSeek-V2：MLA 与 MoE', 29: 'DeepSeek-V3', 30: 'DeepSeek-R1',
  31: 'DeepSeek-V3.1 与 V3.2', 32: 'DeepSeek-V4 与 V4.1', 33: '其他论文',
};
const toc =
  `<li class="toc-part"><a href="#${PART_ID}" title="${PART_TITLE}">${PART_TOC}</a><ul>\n` +
  chapters.map((c) => {
    const a = `<a href="#${c.id}" title="第 ${c.no} 章 ${c.title}"><span class="tn">${c.no}</span><span class="tt">${TOC_SHORT[c.no] || c.title}</span></a>`;
    if (!subs[c.no]) return `<li class="toc-ch">${a}</li>`;
    const items = subs[c.no].map((s) => `<li class="toc-sec"><a href="#${s.id}" title="${s.no} ${s.title}"><span class="tn">${s.no}</span><span class="tt">${SUB_TOC[c.no][s.no] || s.title}</span></a></li>`).join('\n');
    return `<li class="toc-ch has-sub"><button class="toc-tg" type="button" aria-label="展开小节" aria-expanded="false"></button>${a}<ul class="toc-sub">\n${items}\n</ul></li>`;
  }).join('\n') +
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
