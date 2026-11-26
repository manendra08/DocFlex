/* ═══════════════════════════════════════════
   DocFlex — shared client helpers (window.DF)
   ═══════════════════════════════════════════ */
const DF = (() => {
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  async function request(url, opts = {}) {
    const res = await fetch(url, opts);
    let data = null;
    try { data = await res.json(); } catch { /* non-JSON */ }
    if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
    return data;
  }
  const get = url => request(url);
  const post = (url, body) => request(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
  const del = url => request(url, { method: 'DELETE' });

  function busy(btn, on, label) {
    if (!btn) return;
    if (on) { btn.dataset.html = btn.innerHTML; btn.disabled = true; btn.innerHTML = `<span class="spinner"></span> ${label || 'Working…'}`; }
    else { btn.disabled = false; if (btn.dataset.html) btn.innerHTML = btn.dataset.html; }
  }

  // Tiny offline Markdown renderer (used if the CDN libraries can't load). Escapes first → safe.
  function miniMarkdown(src) {
    const inline = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/(^|[^*])\*([^*]+)\*/g, '$1<em>$2</em>')
      .replace(/`([^`]+)`/g, '<code>$1</code>');
    const out = []; let list = null;
    const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
    for (const raw of src.split('\n')) {
      const l = raw.trimEnd(); let m;
      if ((m = l.match(/^(#{1,4})\s+(.*)/))) { close(); const n = Math.min(m[1].length + 1, 4); out.push(`<h${n}>${inline(m[2])}</h${n}>`); }
      else if ((m = l.match(/^\s*[-*•]\s+(.*)/))) { if (list !== 'ul') { close(); out.push('<ul>'); list = 'ul'; } out.push(`<li>${inline(m[1])}</li>`); }
      else if ((m = l.match(/^\s*\d+[.)]\s+(.*)/))) { if (list !== 'ol') { close(); out.push('<ol>'); list = 'ol'; } out.push(`<li>${inline(m[1])}</li>`); }
      else if (!l.trim()) close();
      else { close(); out.push(`<p>${inline(l)}</p>`); }
    }
    close(); return out.join('');
  }

  // ── Markdown with inline citation chips ──
  function md(text, sources) {
    const titles = {};
    (sources || []).forEach(s => titles[s.n] = `${s.title} — ${s.section}`);
    let html;
    if (window.marked && window.DOMPurify) html = DOMPurify.sanitize(marked.parse(text || ''));
    else html = miniMarkdown(text || '');
    return html.replace(/\[(\d{1,2})\](?![(:])/g, (m, n) => `<span class="cite" title="${esc(titles[n] || 'source ' + n)}">${n}</span>`);
  }

  function sourcesHTML(sources) {
    if (!sources || !sources.length) return '';
    const items = sources.map(s => {
      const refs = (s.references || []).filter(r => r.url).slice(0, 2)
        .map(r => `<a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.name)}</a>`).join(' · ');
      return `<li><b>${esc(s.title)}</b> — ${esc(s.section)}${refs ? `<br><span class="muted">References: ${refs}</span>` : ''}</li>`;
    }).join('');
    return `<div class="sources"><b>Sources</b><ol>${items}</ol></div>`;
  }

  // ── Server-Sent Events over fetch (POST) ──
  async function stream(url, body, onEvent) {
    const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    if (!res.ok || !res.body) {
      let msg = `Request failed (${res.status})`;
      try { msg = (await res.json()).error || msg; } catch { }
      onEvent({ type: 'error', message: msg }); return;
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        const line = chunk.split('\n').find(l => l.startsWith('data: '));
        if (line) { try { onEvent(JSON.parse(line.slice(6))); } catch (e) { console.error(e); } }
      }
    }
  }

  /** Stream an AI answer into an element, rendering markdown progressively. */
  async function streamInto(url, body, el, extra = {}) {
    let text = '', sources = [], notices = [], timer = null;
    const render = (final) => {
      el.innerHTML = notices.map(n => `<div class="notice">${esc(n)}</div>`).join('') +
        `<div class="${final ? '' : 'typing'}">${md(text, sources)}</div>` + (final ? sourcesHTML(sources) : '');
    };
    el.innerHTML = '<p class="muted"><span class="spinner dark"></span> Thinking…</p>';
    await stream(url, body, ev => {
      if (ev.type === 'token') { text += ev.text; if (!timer) timer = setTimeout(() => { timer = null; render(false); }, 60); }
      else if (ev.type === 'sources') sources = ev.sources;
      else if (ev.type === 'notice') notices.push(ev.message);
      else if (ev.type === 'error') { notices.push(ev.message); }
      if (extra.onEvent) extra.onEvent(ev);
    });
    clearTimeout(timer); render(true);
    return { text, sources };
  }

  // ── Prediction rendering ──
  const LEVEL_COLOR = { high: 'var(--red)', elevated: 'var(--red)', borderline: 'var(--amber)', low: 'var(--green)' };

  function shapHTML(shap) {
    if (!shap) return '';
    if (shap.error) return `<p class="muted">SHAP explanation unavailable: ${esc(shap.error)}</p>`;
    const rows = shap.contributions;
    const max = Math.max(...rows.map(r => Math.abs(r.shap)), 1e-9);
    const unit = shap.space === 'probability' ? 'pp' : 'logit';
    const fmt = v => shap.space === 'probability' ? `${v > 0 ? '+' : ''}${(v * 100).toFixed(1)}` : `${v > 0 ? '+' : ''}${v.toFixed(2)}`;
    const body = rows.map(r => {
      const w = (Math.abs(r.shap) / max * 50).toFixed(1);
      const flag = r.flag && r.flag !== 'normal' ? ` <span class="tag ${r.flag === 'high' ? 'high' : 'low-flag'}">${r.flag}</span>` : '';
      return `<div class="shap-row ${r.imputed ? 'imputed' : ''}" title="${esc(r.label)} ${r.direction} the estimate by ${fmt(r.shap)} ${unit}">
        <div class="lbl">${esc(r.label)}${flag}<small>${r.imputed ? 'estimated (not provided)' : esc(r.display_value + ' ' + (r.unit || ''))}</small></div>
        <div class="shap-track"><div class="shap-bar ${r.shap >= 0 ? 'up' : 'down'}" style="width:${w}%"></div></div>
        <div class="val">${fmt(r.shap)}</div></div>`;
    }).join('');
    return `<div class="row small mb-1"><span class="section-label">What drove this result</span><span class="spacer"></span>
      <span class="muted">SHAP · ${unit === 'pp' ? 'percentage points' : 'log-odds'}</span></div>${body}
      <p class="muted small mt-1">Red raises risk, green lowers it. Faded rows were estimated.</p>`;
  }

  function renderPrediction(res, opts = {}) {
    const pct = Math.round(res.probability * 100);
    const lvl = res.risk_level;
    const imputedNote = res.imputed && res.imputed.length
      ? `<div class="warn-box">${res.imputed.length} value(s) were missing and estimated (±${Math.round(res.uncertainty * 50)} pts). Add them for a more reliable result.</div>` : '';
    const docs = (res.doctors || []).length ? `<div class="mt-2"><span class="section-label">Specialists nearby</span>
      <div class="grid grid-2 mt-1">${res.doctors.map(d => `<div class="doc-card"><b>${esc(d.name)}</b> · ${esc(d.spec)}<br>${esc(d.address)}<br>${esc(d.phone)}</div>`).join('')}</div></div>` : '';
    return `<div class="result ${lvl}">
      <div class="result-head">
        <div class="gauge" style="--p:${pct};--c:${LEVEL_COLOR[lvl]}"><b>${pct}%</b></div>
        <div style="flex:1;min-width:200px">
          <div class="result-title">${esc(res.title)}</div>
          <div class="row small mt-1"><span class="tag ${lvl}">${lvl} risk</span><span class="muted">${esc(res.model)}</span></div>
        </div>
        ${opts.explainButton ? `<button class="btn btn-violet btn-sm" data-explain="${res.id}">Explain with AI</button>` : ''}
      </div>
      <div class="result-body">${shapHTML(res.shap)}${imputedNote}${docs}</div>
    </div>`;
  }

  // ── AI status pill ──
  let healthPromise = null;
  function health() { return healthPromise || (healthPromise = get('/api/health').catch(() => ({ llm: {}, rag: {} }))); }
  document.addEventListener('DOMContentLoaded', () => {
    const pill = document.getElementById('ai-status');
    if (!pill) return;
    health().then(h => {
      const ok = h.llm && h.llm.ollama_running && h.llm.chat_model_in_use;
      pill.classList.add(ok ? 'ok' : 'off');
      pill.querySelector('.txt').textContent = ok ? h.llm.chat_model_in_use : 'AI offline';
      pill.title = ok ? `Ollama running at ${h.llm.base_url}` : `Ollama not reachable at ${h.llm.base_url || 'localhost:11434'} — predictions still work; AI text falls back to templates.`;
    });
  });

  return { esc, get, post, del, busy, md, sourcesHTML, stream, streamInto, renderPrediction, shapHTML, health };
})();
