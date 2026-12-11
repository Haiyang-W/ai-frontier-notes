// 阅读次数统计（GoatCounter）。
// 1. 每个页面加载本脚本时，向 GoatCounter 记一次访问；本地预览（localhost、file://）不计数。
// 2. 列表页中带 data-views="./文章路径/" 的元素，会显示该文章的累计阅读次数。
(() => {
  const CODE = 'haiyang-notes';
  if (!CODE || CODE === 'GOATCOUNTER_CODE') return;
  const endpoint = `https://${CODE}.goatcounter.com`;
  // 统一路径：/x/index.html 与 /x/ 计为同一页，忽略查询参数
  const normalize = (pathname) => pathname.replace(/index\.html$/, '');

  window.goatcounter = { path: () => normalize(location.pathname) };
  const counter = document.createElement('script');
  counter.async = true;
  counter.src = 'https://gc.zgo.at/count.js';
  counter.dataset.goatcounter = `${endpoint}/count`;
  document.head.appendChild(counter);

  // GoatCounter 会缓存计数结果，不带日期的查询曾长时间返回过期的 404。
  // 带上统计区间可绕开旧缓存；end 不含当天，取两天后（UTC），且每天变化，缓存最多滞后一天。
  const end = new Date(Date.now() + 2 * 86400000).toISOString().slice(0, 10);
  const range = `?start=2026-12-01&end=${end}`;

  const show = () => document.querySelectorAll('[data-views]').forEach(async (el) => {
    const path = normalize(new URL(el.dataset.views, location.href).pathname);
    try {
      const response = await fetch(`${endpoint}/counter/${encodeURIComponent(path)}.json${range}`);
      // 404 表示这篇文章还没有访问记录
      const count = response.ok ? (await response.json()).count : response.status === 404 ? '0' : null;
      if (count === null) return;
      el.textContent = ` · ${count} 次阅读`;
      el.hidden = false;
    } catch { /* 统计服务不可用时不显示 */ }
  });
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', show);
  else show();
})();
