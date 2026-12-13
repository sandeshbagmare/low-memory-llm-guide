'use strict';
const byId = id => document.getElementById(id);
const form = byId('calculator');
if (form) {
  const value = id => Number(byId(id).value);
  const format = bytes => bytes >= 2 ** 30 ? (bytes / 2 ** 30).toFixed(2) + ' GiB' : (bytes / 2 ** 20).toFixed(2) + ' MiB';
  function estimate() {
    const result = byId('estimate');
    const available = value('ram') * 1e9 - value('reserve') * 2 ** 30;
    result.classList.add('warn');
    if (form.querySelector(':invalid')) {
      result.textContent = 'Check the highlighted values. Counts must be positive whole numbers.';
      return;
    }
    if (available <= 0) {
      result.textContent = 'The reserve uses all available RAM. Reduce the reserve or choose a larger device.';
      return;
    }
    const weights = value('params') * 1e6 * value('bits') / 8;
    const kv = 2 * value('layers') * value('heads') * value('dim') * value('context') * value('kvbytes');
    const margin = available - weights - kv;
    result.classList.toggle('warn', margin < 0);
    result.textContent = 'Weights ' + format(weights) + ' + cache ' + format(kv) + ' = ' + format(weights + kv) + '. ' +
      format(Math.abs(margin)) + (margin < 0 ? ' over budget.' : ' left after the reserve. Verify peak memory.');
  }
  form.addEventListener('input', estimate);
  form.addEventListener('change', estimate);
  form.addEventListener('reset', () => setTimeout(estimate, 0));
  form.addEventListener('submit', e => e.preventDefault());
  estimate();
}
const filters = byId('filters');
if (filters) {
  const q = byId('q'), cat = byId('cat'), items = [...document.querySelectorAll('.entry')];
  const params = new URLSearchParams(location.search);
  filters.hidden = false;
  cat.value = params.get('category') || 'all';
  if (!cat.value) cat.value = 'all';
  q.value = params.get('q') || '';
  function filter() {
    const words = q.value.toLowerCase().trim().split(/\s+/);
    let total = 0;
    for (const row of items) {
      const txt = row.textContent.toLowerCase();
      row.hidden = !(cat.value === 'all' || row.dataset.category === cat.value) || !words.every(word => txt.includes(word));
      if (!row.hidden) total++;
    }
    byId('count').textContent = total ? 'Showing ' + total + ' of ' + items.length + ' projects. Select a name for details.' : 'No matches. Clear the filters or try a shorter search.';
  }
  function update() {
    filter();
    const url = new URL(location.href);
    url.hash = '';
    url.search = '';
    if (q.value) url.searchParams.set('q', q.value);
    if (cat.value !== 'all') url.searchParams.set('category', cat.value);
    if (url.protocol !== 'file:') history.replaceState(null, '', url);
  }
  function reveal() {
    const target = byId(location.hash.slice(1));
    if (!target?.classList.contains('entry')) return;
    if (target.hidden) { q.value = ''; cat.value = 'all'; filter(); }
    target.open = true;
    target.scrollIntoView();
  }
  filters.addEventListener('input', update);
  filters.addEventListener('change', update);
  filters.addEventListener('submit', e => e.preventDefault());
  filters.addEventListener('reset', () => setTimeout(() => {update(); q.focus();}, 0));
  window.addEventListener('hashchange', reveal);
  filter(); reveal();
}
if (navigator.clipboard?.writeText) {
  document.querySelectorAll('pre').forEach(pre => {
    const bar = document.createElement('div'), button = document.createElement('button');
    bar.className = 'copyrow';
    bar.textContent = 'Setup';
    button.textContent = 'Copy code';
    button.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(pre.textContent); button.textContent = 'Copied'; }
      catch { button.textContent = 'Select the code to copy'; }
      setTimeout(() => {button.textContent = 'Copy code';}, 2400);
    });
    bar.append(button); pre.before(bar);
  });
}
