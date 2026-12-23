// Build the generated parts of site/llm-basics/index.html: Part 4 (tech reports of DeepSeek,
// Kimi, GLM, Qwen and MiniMax), Part 5 (frontier topics) and Part 6 (walkthroughs of
// Megatron-LM, verl and uni-agent).
//
// Sources: src/llm-basics-partN/{intro.html, chNN.html, outro.html, figs/*.svg}, plain HTML
// with $…$ / $$…$$ math. The script pre-renders math with KaTeX (HTML output,
// same as the rest of the page), inlines figures, adds heading anchors, and
// replaces the PARTN blocks in index.html: content, sidebar TOC and knowledge
// map. It also updates the part / chapter counts in the page header, then runs
// scripts/chapter_meta.py to restamp chapter dates and reading times.
// Safe to run repeatedly.
//
// Usage: node scripts/build_parts.mjs [path/to/katex]   (default: require('katex'))

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { execFileSync } from 'node:child_process';

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const require = createRequire(import.meta.url);
const katex = require(process.argv[2] || 'katex');
const pagePath = path.join(root, 'site/llm-basics/index.html');

const PARTS = [
  {
    key: 'PART4', no: '四', dir: 'src/llm-basics-part4', id: 'part-4',
    title: '第四部分 · 技术报告解读', short: '技术报告解读', toc: '第四部分 · 技术报告解读',
    tocShort: {
      28: 'DeepSeek 技术报告', 29: 'DeepSeek 论文', 30: 'Kimi 技术报告', 31: 'GLM 技术报告',
      32: 'Qwen 技术报告', 33: 'MiniMax 技术报告',
    },
    // Every chapter gets an expandable sub-list of its sections in the sidebar, with these short labels.
    subToc: {
      28: {
        '28.1': 'DeepSeek LLM', '28.2': 'DeepSeek-V2', '28.3': 'DeepSeek-V3', '28.4': 'DeepSeek-R1',
        '28.5': 'DeepSeek-V3.1 与 V3.2', '28.6': 'DeepSeek-V4 与 V4.1',
      },
      29: {
        '29.1': 'MoE 与负载均衡', '29.2': 'NSA 稀疏注意力', '29.3': 'mHC 与 Engram', '29.4': 'Math-Shepherd 与 GRPO',
        '29.5': 'GRM 与 Math-V2', '29.6': 'Prover 三代', '29.7': 'Coder 与 CodeI/O', '29.8': 'Fire-Flyer 集群',
        '29.9': 'DualPath 与 DSpark', '29.10': 'DSec 沙箱', '29.11': 'DeepSeek-VL 与 VL2', '29.12': 'Janus 系列',
        '29.13': 'DeepSeek-OCR 与 OCR 2', '29.14': '总结：背后的认知',
      },
      30: {
        '30.1': 'k1.5 与 Moonlight', '30.2': 'K2：MuonClip', '30.3': 'K2 Thinking', '30.4': 'Kimi Linear',
        '30.5': 'K2.5', '30.6': 'K3 与 K3.1',
      },
      31: { '31.1': 'GLM-4.5', '31.2': 'GLM-5', '31.3': 'GLM-5.1 到 5.3' },
      32: { '32.1': 'Qwen2 与 Qwen2.5', '32.2': 'Qwen3', '32.3': 'Qwen3-Next', '32.4': 'Qwen3.5', '32.5': 'Qwen3.8 与 Qwen4' },
      33: { '33.1': 'MiniMax-01 与 M1', '33.2': 'M2', '33.3': 'M2.1 到 M2.7', '33.4': 'M3：MSA', '33.5': 'M4' },
    },
    outroToc: '结语：横向对比',
    contentAnchor: ['<h2 id="sec-31">', 'before'],
    tocAnchor: ['<li class="toc-ch"><a href="#sec-26" title="第 27 章 RL 训练系统"><span class="tn">27</span><span class="tt">RL 训练系统</span></a></li>\n</ul></li>\n', 'after'],
    kmapAnchor: ['<li><a href="#sec-26"><b>27</b>RL 训练系统</a></li>\n</ul></section>\n', 'after'],
  },
  {
    key: 'PART5', no: '五', dir: 'src/llm-basics-part5', id: 'part-5',
    title: '第五部分 · 前沿技术', short: '前沿技术', toc: '第五部分 · 前沿技术',
    tocShort: { 34: 'Visual Coding', 35: 'Skydive', 36: 'GPT-Ada 与 Voyager' },
    subToc: {
      34: {
        '34.1': '为什么写代码', '34.2': '建模与渲染', '34.3': '图像', '34.4': '3D', '34.5': '视频',
        '34.6': '训练路线', '34.7': '局限与趋势',
      },
      35: {
        '35.1': '能做什么', '35.2': '以前为什么慢', '35.3': '为什么快', '35.4': '表现与局限',
        '35.5': '与 Claude 对比', '35.6': '核心启发',
      },
      36: {
        '36.1': 'Voyager 想做什么', '36.2': '加速数字研发', '36.3': '进入物理世界', '36.4': '交付专业成果',
        '36.5': '监督长任务', '36.6': 'OpenAI 的方向', '36.7': '借鉴',
      },
    },
    contentAnchor: ['<!-- PART4:END -->\n', 'after'],
    tocAnchor: ['<!-- PART4-TOC:END -->\n', 'after'],
    kmapAnchor: ['<!-- PART4-KMAP:END -->\n', 'after'],
  },
  {
    key: 'PART6', no: '六', dir: 'src/llm-basics-part6', id: 'part-6',
    title: '第六部分 · 代码仓解读', short: '代码仓解读', toc: '第六部分 · 代码仓解读',
    tocShort: { 37: 'Megatron-LM', 38: 'verl', 39: 'uni-agent' },
    subToc: {
      37: {
        '37.1': '仓库地图与调用链', '37.2': '用 spec 搭模型', '37.3': '张量并行与序列并行', '37.4': '进程组',
        '37.5': '流水线调度', '37.6': '数据并行与分布式优化器', '37.7': 'MoE 层', '37.8': '给 RL 用',
      },
      38: {
        '38.1': '定位与演进', '38.2': '单控制器', '38.3': '一个训练步', '38.4': '训练引擎抽象',
        '38.5': 'Rollout 与 Agent Loop', '38.6': '三种训练模式', '38.7': '权重同步',
      },
      39: {
        '39.1': '问题与整体结构', '39.2': 'Task Runner', '39.3': 'Gateway', '39.4': 'Framework',
        '39.5': '长程 rollout 的优化', '39.6': '公开的结果',
      },
    },
    outroToc: '结语：三层的分工',
    contentAnchor: ['<!-- PART5:END -->\n', 'after'],
    tocAnchor: ['<!-- PART5-TOC:END -->\n', 'after'],
    kmapAnchor: ['<!-- PART5-KMAP:END -->\n', 'after'],
  },
];

// Blocks of parts that no longer exist are removed from the page.
const RETIRED = [];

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
  return html.replace(/<(h2|h3|h4)( id="([^"]+)"[^>]*)>([\s\S]*?)<\/\1>/g, (m, tag, attrs, id, body) => {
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
let total = 27;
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

  let outro = null;
  const outroPath = path.join(srcDir, 'outro.html');
  if (fs.existsSync(outroPath)) {
    let html = fs.readFileSync(outroPath, 'utf8');
    const h2 = html.match(/<h2 id="([^"]+)">([^<]+)<\/h2>/);
    if (!h2) throw new Error('outro.html: missing <h2 id=…>');
    outro = { id: h2[1], title: h2[2].trim() };
    html = addAnchors(renderMath(inlineFigs(html, 'outro.html', srcDir), 'outro.html'));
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
    (outro ? `\n<li class="toc-ch"><a href="#${outro.id}" title="${outro.title}"><span class="tn">·</span><span class="tt">${P.outroToc}</span></a></li>` : '') +
    '\n</ul></li>\n';
  page = replaceBetween(page, `<!-- ${P.key}-TOC:BEGIN -->`, `<!-- ${P.key}-TOC:END -->`, toc, ...P.tocAnchor);

  // 3. Knowledge map.
  const kmap =
    `<section class="kpart"><a class="khead" href="#${P.id}"><span class="kno">第${P.no}部分</span>${P.short}</a><ul>\n` +
    chapters.map((c) => `<li><a href="#${c.id}"><b>${c.no}</b>${c.title}</a></li>`).join('\n') +
    (outro ? `\n<li><a href="#${outro.id}"><b>·</b>${outro.title}</a></li>` : '') +
    '\n</ul></section>\n';
  page = replaceBetween(page, `<!-- ${P.key}-KMAP:BEGIN -->`, `<!-- ${P.key}-KMAP:END -->`, kmap, ...P.kmapAnchor);

  total += chapters.length;
  report.push(`${P.key}: ${chapters.map((c) => c.no).join(', ')}`);
}

for (const key of RETIRED) {
  for (const tag of [key, `${key}-TOC`, `${key}-KMAP`]) {
    const s = page.indexOf(`<!-- ${tag}:BEGIN -->`);
    if (s < 0) continue;
    const endTag = `<!-- ${tag}:END -->`;
    let e = page.indexOf(endTag, s) + endTag.length;
    if (page[e] === '\n') e++;
    if (page[s - 1] === '\n' && page[e - 1] !== '\n') e++;
    page = page.slice(0, s) + page.slice(e);
  }
}

// 4. Header counts.
page = page.replace(/<span><b>\d+<\/b> 个部分<\/span><span><b>\d+<\/b> 章<\/span>/, `<span><b>${3 + report.length}</b> 个部分</span><span><b>${total}</b> 章</span>`);

fs.writeFileSync(pagePath, page);
console.log(`${report.join('; ')}; total ${total} chapters`);

// 5. Chapter dates and reading times (the rebuilt parts come without them).
execFileSync('python3', [path.join(root, 'scripts/chapter_meta.py')], { cwd: root, stdio: 'inherit' });
