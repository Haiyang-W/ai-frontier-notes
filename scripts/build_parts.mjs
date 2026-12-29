// Build the generated parts of site/llm-basics/index.html: 第一部分 (frontier topics), 第五部分
// (tech reports of DeepSeek, Kimi, GLM, Qwen and MiniMax) and 第六部分 (walkthroughs of
// Megatron-LM, verl and uni-agent).
//
// Folder names, block markers and element ids (llm-basics-part5, PART5, #part-5) are stable
// names, not positions: they predate 2026-12-25, when the frontier topics moved from fifth to
// first place, and stay as they are so that shared links keep working. The visible number of a
// part is the one in its title: #part-5 = 第一部分, #part-1..4 = 第二 to 第五部分, #part-6 = 第六部分.
//
// Sources: src/llm-basics-partN/{intro.html, chNN.html, outro.html, figs/*.svg}, plain HTML
// with $…$ / $$…$$ math. The script pre-renders math with KaTeX (HTML output,
// same as the rest of the page), inlines figures, adds heading anchors, and
// replaces the PARTN blocks in index.html: content, sidebar TOC and knowledge
// map. It also updates the part / chapter counts in the page header, then runs
// scripts/chapter_meta.py to restamp chapter dates and reading times.
// Chapters are numbered from 1 within each part; a reference to another part names it
// (第四部分第 2 章), one without a part name stays in the current part (WRITING_SOP.md §1.5).
// 第一部分 is a stream of articles instead: they carry no number, are shown in the order of its
// `articles` list, number their sections and figures from 1, and refer to each other by name
// (见《Skydive》一篇). To add one, write chNN.html and put it first in the list; nothing else moves.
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
    key: 'PART5', no: '一', hot: true, // highlighted in the knowledge map
    dir: 'src/llm-basics-part5', id: 'part-5',
    title: '第一部分 · 前沿热点解读', short: '前沿热点解读', toc: '第一部分 · 前沿热点解读',
    // Display order, newest or most important first. toc: sidebar label; kmap: knowledge map label
    // when it differs; sub: sidebar labels of the sections.
    articles: [
      {
        file: 'ch36', toc: 'GPT-Ada 与 Voyager',
        sub: { 1: 'Voyager 想做什么', 2: '加速数字研发', 3: '提升具身能力', 4: 'OpenAI 的方向' },
      },
      {
        file: 'ch35', toc: 'Skydive', kmap: 'Skydive：实时操作电脑',
        sub: { 1: '能做什么', 2: '以前为什么慢', 3: '为什么快', 4: '表现与局限', 5: '与 Claude 对比', 6: '核心启发' },
      },
      {
        file: 'ch37', toc: 'RSI 递归自我改进', kmap: 'RSI：递归自我改进',
        sub: {
          1: '什么是 RSI', 2: '两个循环，三种载体', 3: 'discovery loop 与 AIDE', 4: '小循环：改 harness',
          5: '大循环：改模型', 6: '构建更强的 discovery loop', 7: '离加速还有多远',
        },
      },
      {
        file: 'ch34', toc: 'Visual Coding',
        sub: { 1: '为什么写代码', 2: '建模与渲染', 3: '图像', 4: '3D', 5: '视频', 6: '训练路线', 7: '局限与趋势' },
      },
      { // unfinished: kept last until 未来趋势 is written
        file: 'ch38', toc: 'ASI for Sci-Tech（未完成）',
        sub: { 1: '2026 年攻克记录', 2: '重要的科技问题' },
      },
    ],
    contentAnchor: ['<h1 id="part-1"', 'before'],
    tocAnchor: ['<li class="toc-part"><a href="#part-1">', 'before'],
    kmapAnchor: ['<section class="kpart"><a class="khead" href="#part-1">', 'before'],
  },
  {
    key: 'PART4', no: '五', xref: true, dir: 'src/llm-basics-part4', id: 'part-4',
    title: '第五部分 · 技术报告解读', short: '技术报告解读', toc: '第五部分 · 技术报告解读',
    tocShort: {
      1: 'DeepSeek 技术报告', 2: 'DeepSeek 论文', 3: 'Kimi 技术报告', 4: 'GLM 技术报告',
      5: 'Qwen 技术报告', 6: 'MiniMax 技术报告', 7: 'MiMo 技术报告',
    },
    // Label after a section heading: its stage in the guide's timeline (图 五.1) and the release month.
    // Chapter 2 is arranged by topic, not by time, and has none. Same stages as the roadmap figures.
    stages: {
      '1.1': ['一', '2024.01'], '1.2': ['一', '2024.05'], '1.3': ['一', '2024.12'], '1.4': ['二', '2025.01'],
      '1.5': ['三', '2025.08–12'], '1.6': ['四', '2026.04'], '1.7': ['四', '2026.09'],
      '3.1': ['二', '2025.01–02'], '3.2': ['三', '2025.07'], '3.3': ['三', '2025.11'], '3.4': ['四', '2026.01–04'],
      '3.5': ['三', '2025.10'], '3.6': ['四', '2026.07'], '3.7': ['四', '2026.10–12'],
      '4.1': ['三', '2025.07'], '4.2': ['四', '2026.02'], '4.3': ['四', '2026.04–08'], '4.4': ['四', '2026.08–11'],
      '5.1': ['一', '2024.06–2025.01'], '5.2': ['二', '2025.04–07'], '5.3': ['三', '2025.09'],
      '5.4': ['四', '2026.02–08'], '5.5': ['四', '2026.08–12'],
      '6.1': ['二', '2025.01–06'], '6.2': ['三', '2025.10'], '6.3': ['三四', '2025.12–2026.03'],
      '6.4': ['四', '2026.06–10'], '6.5': ['四', '2026.12'],
      '7.1': ['二', '2025.04–06'], '7.2': ['三', '2025.12'], '7.3': ['四', '2026.03–07'],
      '7.4': ['四', '2026.02–09'], '7.5': ['四', '2026.09'],
    },
    // Every chapter gets an expandable sub-list of its sections in the sidebar, with these short labels.
    subToc: {
      1: {
        '1.1': 'DeepSeek LLM', '1.2': 'DeepSeek-V2', '1.3': 'DeepSeek-V3', '1.4': 'DeepSeek-R1',
        '1.5': 'DeepSeek-V3.1 与 V3.2', '1.6': 'DeepSeek-V4', '1.7': 'DeepSeek-V4.1-Flash',
      },
      2: {
        '2.1': 'MoE 与负载均衡', '2.2': 'NSA 稀疏注意力', '2.3': 'mHC 与 Engram', '2.4': 'Math-Shepherd 与 GRPO',
        '2.5': 'GRM 与 Math-V2', '2.6': 'Prover 三代', '2.7': 'Coder 与 CodeI/O', '2.8': '集群、DualPath 与 DSpark',
        '2.9': 'DSec 沙箱', '2.10': '图像：VL、Janus 与 OCR', '2.11': '总结：从论文到主干',
      },
      3: {
        '3.1': 'k1.5 与 Moonlight', '3.2': 'Kimi K2', '3.3': 'K2 Thinking', '3.4': 'K2.5 与 K2.6',
        '3.5': 'Kimi Linear', '3.6': 'Kimi K3', '3.7': 'K3.1 与 K3.2',
      },
      4: { '4.1': 'GLM-4.5', '4.2': 'GLM-5', '4.3': 'GLM-5.1 到 5.3', '4.4': '5.3-Flash 与 5.4' },
      5: { '5.1': 'Qwen2 与 Qwen2.5', '5.2': 'Qwen3', '5.3': 'Qwen3-Next', '5.4': 'Qwen3.5 到 3.8-Max', '5.5': '3.8-Flash-Next 与 Qwen4' },
      6: { '6.1': 'MiniMax-01 与 M1', '6.2': 'M2', '6.3': 'M2.1 到 M2.7', '6.4': 'M3：MSA', '6.5': 'M4' },
      7: { '7.1': 'MiMo-7B 与 MiMo-VL', '7.2': 'MiMo-V2-Flash', '7.3': 'V2-Pro 与 V2.5', '7.4': 'HySparse 两代', '7.5': 'MiMo-V2.6' },
    },
    introToc: '导读：四个阶段', // intro.html opens with its own <h2>: a reading guide
    outroToc: '结语：横向对比',
    contentAnchor: ['<h2 id="sec-31">', 'before'],
    tocAnchor: ['<li class="toc-ch"><a href="#sec-26" title="第 12 章 RL 训练系统"><span class="tn">12</span><span class="tt">RL 训练系统</span></a></li>\n</ul></li>\n', 'after'],
    kmapAnchor: ['<li><a href="#sec-26"><b>12</b>RL 训练系统</a></li>\n</ul></section>\n', 'after'],
  },
  {
    key: 'PART6', no: '六', dir: 'src/llm-basics-part6', id: 'part-6',
    title: '第六部分 · 代码仓解读', short: '代码仓解读', toc: '第六部分 · 代码仓解读',
    tocShort: { 1: 'Megatron-LM', 2: 'verl', 3: 'uni-agent' },
    kmapShort: { 1: 'Megatron-LM：预训练', 2: 'verl：RL 训练框架', 3: 'uni-agent：Agent 训练' },
    subToc: {
      1: {
        '1.1': '仓库地图与调用链', '1.2': '用 spec 搭模型', '1.3': '张量并行与序列并行', '1.4': '进程组',
        '1.5': '流水线调度', '1.6': '数据并行与分布式优化器', '1.7': 'MoE 层', '1.8': '给 RL 用',
      },
      2: {
        '2.1': '定位与演进', '2.2': '单控制器', '2.3': '一个训练步', '2.4': '训练引擎抽象',
        '2.5': 'Rollout 与 Agent Loop', '2.6': '三种训练模式', '2.7': '权重同步',
      },
      3: {
        '3.1': '问题与整体结构', '3.2': 'Task Runner', '3.3': 'Gateway', '3.4': 'Framework',
        '3.5': '长程 rollout 的优化', '3.6': '公开的结果',
      },
    },
    outroToc: '结语：三层的分工',
    contentAnchor: ['<!-- PART4:END -->\n', 'after'],
    tocAnchor: ['<!-- PART4-TOC:END -->\n', 'after'],
    kmapAnchor: ['<!-- PART4-KMAP:END -->\n', 'after'],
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

// Clickable cross-references for the parts with `xref: true`. "第 4.2.1 节", "第三部分第 2 章" and
// figures of another chapter ("图 五.3") become quiet links whose tooltip is the title they point to.
// The text itself does not change, so chapter dates are not affected. Runs after every part is in
// the page, because a reference may point to any of them. scripts/check_page.py reports references
// without a target; here they simply stay plain text.
const SKIP = /^(?:a|h[1-4]|svg|script|style|code|pre)$/;
function mapText(html, fn) {
  // fn sees text nodes only, outside links, headings, figures' drawings, code and formulas.
  let depth = 0, tag = '';
  return html.replace(/<(\/?)([a-zA-Z][\w-]*)([^>]*)>|[^<]+/g, (tok, close, name, attrs) => {
    if (name === undefined) return depth ? tok : fn(tok);
    if (depth) {
      if (name === tag && !attrs.endsWith('/')) depth += close ? -1 : 1;
    } else if (!close && (SKIP.test(name) || /class="(?:katex|ch-meta)/.test(attrs))) {
      tag = name; depth = 1;
    }
    return tok;
  });
}

function linkRefs(page, P) {
  const plain = (s) => s.replace(/<a class="anchor"[\s\S]*?<\/a>/g, '').replace(/<[^>]+>/g, '').trim();
  const heads = new Map(); // "五 4.2.1" -> { id, title }
  let part = '';
  for (const [, tag, id, inner] of page.matchAll(/<(h[1-4]) id="([^"]+)"[^>]*>([\s\S]*?)<\/\1>/g)) {
    const title = plain(inner);
    if (tag === 'h1') { part = title.match(/^第([一二三四五六])部分/)?.[1] || ''; continue; }
    const no = title.match(/^第 (\d+) 章/)?.[1] || title.match(/^(\d+(?:\.\d+)+) /)?.[1];
    if (part && no) heads.set(`${part} ${no}`, { id, title });
  }
  const begin = `<!-- ${P.key}:BEGIN -->`, end = `<!-- ${P.key}:END -->`;
  const s = page.indexOf(begin) + begin.length, e = page.indexOf(end);
  // Figure ids, by the chapter (or the part, for its introduction and conclusion) in the caption.
  const figs = new Map();
  let block = page.slice(s, e).replace(/<figure class="([^"]*)">((?:(?!<\/figure>)[\s\S])*?<figcaption>图 ([\d一二三四五六]+)\.(\d+)\u3000([^<。]*))/g,
    (_, cls, rest, unit, k, title) => {
      const id = `fig-${P.id}-${unit === P.no ? 0 : unit}-${k}`;
      figs.set(`${unit}.${k}`, { id, title: `图 ${unit}.${k} ${title}` });
      return `<figure id="${id}" class="${cls}">${rest}`;
    });
  const link = (t, text) => `<a class="xref" href="#${t.id}" title="${t.title.replace(/"/g, '&quot;')}">${text}</a>`;
  block = block.split(/(?=<h2 id=)/).map((sec) => {
    const unit = sec.match(/^<h2 [^>]*>第 (\d+) 章/)?.[1] || P.no;
    return mapText(sec, (text) => text
      .replace(/(第([一二三四五六])部分)?第 (\d[\d.]*(?:、\d[\d.]*)*) ([章节])/g, (m, _, no, list, kind) => {
        const nums = list.split('、'), at = nums.map((n) => heads.get(`${no || P.no} ${n}`));
        if (at.some((x) => !x)) return m;
        if (nums.length === 1) return link(at[0], m);
        return `${no ? `第${no}部分` : ''}第 ${nums.map((n, i) => link(at[i], n)).join('、')} ${kind}`;
      })
      .replace(/(?<!部分|论文)图 ([\d一二三四五六]+)\.(\d+)(?!\d|\u3000)/g, (m, u, k) => {
        const t = figs.get(`${u}.${k}`);
        return t && u !== unit ? link(t, m) : m;
      }));
  }).join('');
  return page.slice(0, s) + block + page.slice(e);
}

// Stage labels after the section headings (see `stages`). The wording sits in an attribute and is drawn
// by CSS, so headings, contents lists and chapter dates do not see it.
function stageLabels(page, P) {
  const tone = { 一: 's1', 二: 's3', 三: 's2', 四: 's1' };
  const s = page.indexOf(`<!-- ${P.key}:BEGIN -->`), e = page.indexOf(`<!-- ${P.key}:END -->`);
  const left = new Set(Object.keys(P.stages));
  const block = page.slice(s, e).replace(/<h3 id="[^"]+"[^>]*>(\d+\.\d+) [^<]+/g, (m, no) => {
    if (!P.stages[no]) return m;
    left.delete(no);
    const [stage, when] = P.stages[no], text = `阶段${[...stage].join('、')} · ${when}`;
    return `${m}<a class="stg ${tone[stage.at(-1)]}" href="#fig-${P.id}-0-1" data-s="${text}" title="各阶段的划分见图 ${P.no}.1" aria-label="${text}"></a>`;
  });
  if (left.size) throw new Error(`stages: no such section: ${[...left].join(', ')}`);
  return page.slice(0, s) + block + page.slice(e);
}

let page = fs.readFileSync(pagePath, 'utf8');
let total = 27;
const report = [];

for (const P of PARTS) {
  const srcDir = path.join(root, P.dir);
  if (!fs.existsSync(srcDir)) continue;
  const introPath = path.join(srcDir, 'intro.html');
  let intro = fs.existsSync(introPath) ? renderMath(inlineFigs(fs.readFileSync(introPath, 'utf8'), 'intro.html', srcDir), 'intro.html').trim() + '\n' : '';
  const guideH2 = P.introToc && intro.match(/<h2 id="([^"]+)">([^<]+)<\/h2>/);
  if (P.introToc && !guideH2) throw new Error('intro.html: missing <h2 id=…>');
  const guide = guideH2 ? { id: guideH2[1], title: guideH2[2].trim() } : null;
  if (guide) intro = addAnchors(intro) + '<hr />\n';
  const found = fs.readdirSync(srcDir).filter((f) => /^ch\d+\.html$/.test(f)).sort();
  const files = P.articles ? P.articles.map((a) => `${a.file}.html`) : found;
  const unlisted = found.filter((f) => !files.includes(f));
  if (unlisted.length) throw new Error(`${P.key}: not in the articles list: ${unlisted.join(', ')}`);
  const chapters = [];
  let body = '';
  for (const f of files) {
    let html = fs.readFileSync(path.join(srcDir, f), 'utf8');
    const h2 = html.match(/<h2 id="([^"]+)">(?:第 (\d+) 章 )?([^<]+)<\/h2>/);
    if (!h2 || !h2[2] !== !!P.articles) throw new Error(`${f}: expected <h2 id=…>${P.articles ? '' : '第 N 章 '}…</h2>`);
    const title = h2[3].trim();
    const A = P.articles?.find((a) => `${a.file}.html` === f);
    const c = A
      ? { id: h2[1], no: '·', title, full: title, toc: A.toc, kmap: A.kmap || A.toc, sub: A.sub }
      : {
        id: h2[1], no: h2[2], title, full: `第 ${h2[2]} 章 ${title}`, toc: P.tocShort[h2[2]] || title,
        kmap: P.kmapShort?.[h2[2]] || P.tocShort[h2[2]] || title, sub: P.subToc[h2[2]],
      };
    if (c.sub) {
      c.secs = [...html.matchAll(/<h3 id="([^"]+)">([\d.]+) ([^<]+)<\/h3>/g)].map((m) => ({ id: m[1], no: m[2], title: m[3].trim() }));
    }
    chapters.push(c);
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
    (guide ? `<li class="toc-ch"><a href="#${guide.id}" title="${guide.title}"><span class="tn">·</span><span class="tt">${P.introToc}</span></a></li>\n` : '') +
    chapters.map((c) => {
      const a = `<a href="#${c.id}" title="${c.full}"><span class="tn">${c.no}</span><span class="tt">${c.toc}</span></a>`;
      if (!c.secs) return `<li class="toc-ch">${a}</li>`;
      const items = c.secs.map((s) => `<li class="toc-sec"><a href="#${s.id}" title="${s.no} ${s.title}"><span class="tn">${s.no}</span><span class="tt">${c.sub[s.no] || s.title}</span></a></li>`).join('\n');
      return `<li class="toc-ch has-sub"><button class="toc-tg" type="button" aria-label="展开小节" aria-expanded="false"></button>${a}<ul class="toc-sub">\n${items}\n</ul></li>`;
    }).join('\n') +
    (outro ? `\n<li class="toc-ch"><a href="#${outro.id}" title="${outro.title}"><span class="tn">·</span><span class="tt">${P.outroToc}</span></a></li>` : '') +
    '\n</ul></li>\n';
  page = replaceBetween(page, `<!-- ${P.key}-TOC:BEGIN -->`, `<!-- ${P.key}-TOC:END -->`, toc, ...P.tocAnchor);

  // 3. Knowledge map. Every entry stays on one line in the narrowest card (about 164 px of text,
  // 11 Chinese characters); the full title is the tooltip.
  const kmapItem = (id, no, label, title) => `<li><a href="#${id}"${label === title ? '' : ` title="${title}"`}><b>${no}</b>${label}</a></li>`;
  const kmap =
    `<section class="kpart${P.hot ? ' hot' : ''}"><a class="khead" href="#${P.id}"><span class="kno">第${P.no}部分</span>${P.short}</a><ul>\n` +
    (guide ? kmapItem(guide.id, '·', P.introToc, guide.title) + '\n' : '') +
    chapters.map((c) => kmapItem(c.id, c.no, c.kmap, c.title)).join('\n') +
    (outro ? '\n' + kmapItem(outro.id, '·', P.outroToc, outro.title) : '') +
    '\n</ul></section>\n';
  page = replaceBetween(page, `<!-- ${P.key}-KMAP:BEGIN -->`, `<!-- ${P.key}-KMAP:END -->`, kmap, ...P.kmapAnchor);

  total += chapters.length;
  report.push(`${P.key}: ${P.articles ? `${chapters.length} articles` : chapters.map((c) => c.no).join(', ')}`);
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

for (const P of PARTS) if (P.xref) page = linkRefs(page, P);
for (const P of PARTS) if (P.stages) page = stageLabels(page, P);

// 4. Header counts.
page = page.replace(/<span><b>\d+<\/b> 个部分<\/span><span><b>\d+<\/b> 章<\/span>/, `<span><b>${3 + report.length}</b> 个部分</span><span><b>${total}</b> 章</span>`);

fs.writeFileSync(pagePath, page);
console.log(`${report.join('; ')}; total ${total} chapters`);

// 5. Chapter dates and reading times (the rebuilt parts come without them).
execFileSync('python3', [path.join(root, 'scripts/chapter_meta.py')], { cwd: root, stdio: 'inherit' });
