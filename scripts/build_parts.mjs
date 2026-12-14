// Build the tech-report parts of site/llm-basics/index.html:
// Part 4 (DeepSeek) and Part 5 (Qwen, Kimi, GLM, MiniMax).
//
// Sources: src/llm-basics-partN/{intro.html, chNN.html, figs/*.svg}, plain HTML
// with $…$ / $$…$$ math. The script pre-renders math with KaTeX (HTML output,
// same as the rest of the page), inlines figures, adds heading anchors, and
// replaces the PARTN blocks in index.html: content, sidebar TOC and knowledge
// map. It also updates the part / chapter counts in the page header.
// Safe to run repeatedly.
//
// Usage: node scripts/build_parts.mjs [path/to/katex]   (default: require('katex'))

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const require = createRequire(import.meta.url);
const katex = require(process.argv[2] || 'katex');
const pagePath = path.join(root, 'site/llm-basics/index.html');

const PARTS = [
  {
    key: 'PART4', no: '四', dir: 'src/llm-basics-part4', id: 'part-4',
    title: '第四部分 · 技术报告解读：DeepSeek', short: '技术报告解读：DeepSeek', toc: '第四部分 · DeepSeek 技术报告',
    tocShort: {
      27: 'DeepSeek LLM', 28: 'DeepSeek-V2：MLA 与 MoE', 29: 'DeepSeek-V3', 30: 'DeepSeek-R1',
      31: 'DeepSeek-V3.1 与 V3.2', 32: 'DeepSeek-V4 与 V4.1', 33: '其他论文',
    },
    // Chapters whose sections get an expandable sub-list in the sidebar, with short labels.
    subToc: {
      33: {
        '33.1': 'MoE 与负载均衡', '33.2': 'NSA 稀疏注意力', '33.3': 'mHC 与 Engram', '33.4': 'Math-Shepherd 与 GRPO',
        '33.5': 'GRM 与 Math-V2', '33.6': 'Prover 三代', '33.7': 'Coder 与 CodeI/O', '33.8': 'Fire-Flyer 集群',
        '33.9': 'DualPath 与 DSpark', '33.10': 'DSec 沙箱', '33.11': 'DeepSeek-VL 与 VL2', '33.12': 'Janus 系列',
        '33.13': 'DeepSeek-OCR 与 OCR 2', '33.14': '总结：背后的认知',
      },
    },
    contentAnchor: ['<h2 id="sec-31">', 'before'],
    tocAnchor: ['<li class="toc-ch"><a href="#sec-26" title="第 26 章 RL 训练系统"><span class="tn">26</span><span class="tt">RL 训练系统</span></a></li>\n</ul></li>\n', 'after'],
    kmapAnchor: ['<li><a href="#sec-26"><b>26</b>RL 训练系统</a></li>\n</ul></section>\n', 'after'],
  },
  {
    key: 'PART5', no: '五', dir: 'src/llm-basics-part5', id: 'part-5',
    title: '第五部分 · 技术报告解读：Qwen、Kimi、GLM 与 MiniMax', short: '技术报告解读：Qwen、Kimi、GLM、MiniMax', toc: '第五部分 · 其他家的技术报告',
    tocShort: { 34: 'Qwen', 35: 'Kimi', 36: 'GLM', 37: 'MiniMax', 38: '横向对比' },
    subToc: {},
    contentAnchor: ['<!-- PART4:END -->', 'after'],
    tocAnchor: ['<!-- PART4-TOC:END -->', 'after'],
    kmapAnchor: ['<!-- PART4-KMAP:END -->', 'after'],
  },
];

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

function inlineFigs(html, f, srcDir) {
  return html.replace(/<!-- FIG:([\w-]+) -->/g, (_, name) => {
    const svg = path.join(srcDir, 'figs', name + '.svg');
    if (!fs.existsSync(svg)) throw new Error(`${f}: missing figure ${svg}`);
    return fs.readFileSync(svg, 'utf8').trim();
  });
}

function replaceBetween(text, begin, end, content, anchorBefore, where) {
  const b = text.indexOf(begin);
  if (b >= 0) {
    const e = text.indexOf(end, b);
    return text.slice(0, b) + begin + '\n' + content + end + text.slice(e + end.length);
  }
  const i = text.indexOf(anchorBefore);
  if (i < 0) throw new Error(`anchor not found: ${anchorBefore.slice(0, 60)}`);
  const at = where === 'after' ? i + anchorBefore.length : i;
  const lead = where === 'after' && !anchorBefore.endsWith('\n') ? '\n' : '';
  return text.slice(0, at) + lead + begin + '\n' + content + end + '\n' + text.slice(at);
}

let page = fs.readFileSync(pagePath, 'utf8');
let total = 26;
const report = [];

for (const P of PARTS) {
  const srcDir = path.join(root, P.dir);
  if (!fs.existsSync(srcDir)) continue;
  const introPath = path.join(srcDir, 'intro.html');
  const intro = fs.existsSync(introPath) ? renderMath(inlineFigs(fs.readFileSync(introPath, 'utf8'), 'intro.html', srcDir), 'intro.html').trim() + '\n' : '';
  const files = fs.readdirSync(srcDir).filter((f) => /^ch\d+\.html$/.test(f)).sort();
  const chapters = [];
  const subs = {};
  let body = '';
  for (const f of files) {
    let html = fs.readFileSync(path.join(srcDir, f), 'utf8');
    const h2 = html.match(/<h2 id="([^"]+)">第 (\d+) 章 ([^<]+)<\/h2>/);
    if (!h2) throw new Error(`${f}: missing <h2 id=…>第 N 章 …</h2>`);
    chapters.push({ id: h2[1], no: h2[2], title: h2[3].trim() });
    if (P.subToc[h2[2]]) {
      subs[h2[2]] = [...html.matchAll(/<h3 id="([^"]+)">([\d.]+) ([^<]+)<\/h3>/g)].map((m) => ({ id: m[1], no: m[2], title: m[3].trim() }));
    }
    html = inlineFigs(html, f, srcDir);
    html = addAnchors(renderMath(html, f));
    body += html.trim() + '\n<hr />\n';
  }

  // 1. Main content.
  page = replaceBetween(page, `<!-- ${P.key}:BEGIN -->`, `<!-- ${P.key}:END -->`,
    `<h1 id="${P.id}" class="part-title"><span>${P.title}</span></h1>\n` + intro + body, ...P.contentAnchor);

  // 2. Sidebar TOC. Short labels keep every entry on one line; the full title is the tooltip.
  const toc =
    `<li class="toc-part"><a href="#${P.id}" title="${P.title}">${P.toc}</a><ul>\n` +
    chapters.map((c) => {
      const a = `<a href="#${c.id}" title="第 ${c.no} 章 ${c.title}"><span class="tn">${c.no}</span><span class="tt">${P.tocShort[c.no] || c.title}</span></a>`;
      if (!subs[c.no]) return `<li class="toc-ch">${a}</li>`;
      const items = subs[c.no].map((s) => `<li class="toc-sec"><a href="#${s.id}" title="${s.no} ${s.title}"><span class="tn">${s.no}</span><span class="tt">${P.subToc[c.no][s.no] || s.title}</span></a></li>`).join('\n');
      return `<li class="toc-ch has-sub"><button class="toc-tg" type="button" aria-label="展开小节" aria-expanded="false"></button>${a}<ul class="toc-sub">\n${items}\n</ul></li>`;
    }).join('\n') +
    '\n</ul></li>\n';
  page = replaceBetween(page, `<!-- ${P.key}-TOC:BEGIN -->`, `<!-- ${P.key}-TOC:END -->`, toc, ...P.tocAnchor);

  // 3. Knowledge map.
  const kmap =
    `<section class="kpart"><a class="khead" href="#${P.id}"><span class="kno">第${P.no}部分</span>${P.short}</a><ul>\n` +
    chapters.map((c) => `<li><a href="#${c.id}"><b>${c.no}</b>${c.title}</a></li>`).join('\n') +
    '\n</ul></section>\n';
  page = replaceBetween(page, `<!-- ${P.key}-KMAP:BEGIN -->`, `<!-- ${P.key}-KMAP:END -->`, kmap, ...P.kmapAnchor);

  total += chapters.length;
  report.push(`${P.key}: ${chapters.map((c) => c.no).join(', ')}`);
}

// 4. Header counts.
page = page.replace(/<span><b>\d+<\/b> 个部分<\/span><span><b>\d+<\/b> 章<\/span>/, `<span><b>${3 + report.length}</b> 个部分</span><span><b>${total}</b> 章</span>`);

fs.writeFileSync(pagePath, page);
console.log(`${report.join('; ')}; total ${total} chapters`);
