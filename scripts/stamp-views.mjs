// Run at deploy time on the site/ folder (it rewrites files in place, so do not commit its output):
// 1. every page loads views.js, so every blog counts visits even if its HTML was regenerated without it;
// 2. every "阅读全文 →" entry on the list pages gets a slot that shows the blog's view count;
// 3. views.js links carry a content-based version, so browsers never keep an outdated copy.
import { readFileSync, writeFileSync, readdirSync, statSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join, relative, dirname, sep } from 'node:path';

const site = process.argv[2] || 'site';
const version = createHash('sha256').update(readFileSync(join(site, 'views.js'))).digest('hex').slice(0, 10);
const pages = [];
const walk = (dir) => readdirSync(dir).forEach((name) => {
  const path = join(dir, name);
  if (statSync(path).isDirectory()) walk(path);
  else if (name.endsWith('.html')) pages.push(path);
});
walk(site);

for (const page of pages) {
  let html = readFileSync(page, 'utf8');
  const before = html;
  const depth = relative(site, dirname(page)).split(sep).filter(Boolean).length;
  const src = `${depth ? '../'.repeat(depth) : './'}views.js?v=${version}`;
  if (/views\.js["?]/.test(html)) {
    html = html.replace(/views\.js(\?v=[0-9a-f]*)?"/g, `views.js?v=${version}"`);
  } else if (html.includes('</body>')) {
    html = html.replace(/<\/body>(?![\s\S]*<\/body>)/, `<script src="${src}" defer></script>\n</body>`);
  }
  html = html.replace(/<a href="(\.\/[^"]+\/)">阅读全文 →<\/a>(?!<span class="views")/g,
    (link, href) => `${link}<span class="views" data-views="${href}" hidden></span>`);
  if (html !== before) writeFileSync(page, html);
  console.log(`${html !== before ? 'updated' : 'ok     '} ${page}`);
}
console.log(`views.js?v=${version}`);
