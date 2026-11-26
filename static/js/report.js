/* Report upload → extraction review → prediction → AI explanation */
(() => {
  let SCHEMA = null, REPORT = null;
  const $ = id => document.getElementById(id);
  const esc = DF.esc;

  function setStep(n) {
    document.querySelectorAll('#steps .s').forEach(s => {
      const k = +s.dataset.step;
      s.className = 's' + (k < n ? ' done' : k === n ? ' on' : '');
    });
  }

  // ───────── upload ─────────
  const dz = $('dropzone'), fileInput = $('file');
  ['dragenter', 'dragover'].forEach(e => dz.addEventListener(e, ev => { ev.preventDefault(); dz.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach(e => dz.addEventListener(e, ev => { ev.preventDefault(); dz.classList.remove('drag'); }));
  dz.addEventListener('drop', ev => { if (ev.dataTransfer.files[0]) upload(ev.dataTransfer.files[0]); });
  fileInput.addEventListener('change', () => { if (fileInput.files[0]) upload(fileInput.files[0]); });

  async function upload(file) {
    const status = $('upload-status');
    if (file.size > 15 * 1024 * 1024) { status.innerHTML = '<span style="color:var(--red)">File is larger than 15 MB.</span>'; return; }
    status.innerHTML = '<span class="spinner dark"></span> Reading report…';
    dz.style.pointerEvents = 'none';
    const fd = new FormData();
    fd.append('file', file);
    fd.append('use_llm', $('use-llm').checked ? '1' : '0');
    try {
      const res = await fetch('/api/reports/upload', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Upload failed');
      history.replaceState(null, '', `/reports/${data.id}`);
      status.textContent = '';
      await show(data);
    } catch (e) {
      status.innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`;
    } finally { dz.style.pointerEvents = ''; }
  }

  // ───────── review ─────────
  const METHOD = { digital: 'digital text layer', ocr: 'OCR (scanned)', mixed: 'digital + OCR', none: '—' };

  function displayValue(k, m) {
    const v = m.value;
    if (k === 'urine_rbc') return v === '0' || v === 0 ? 'Abnormal' : 'Normal';
    if (k === 'urine_albumin' || k === 'urine_sugar') return v === 0 ? 'Nil' : v === 0.5 ? 'Trace' : '+'.repeat(Math.round(v));
    if (k === 'hypertension') return v === '1' ? 'Yes (history)' : 'No';
    return typeof v === 'number' ? (+v.toFixed(3)).toString() : esc(v);
  }

  function measureTable(ms) {
    const keys = Object.keys(ms);
    if (!keys.length) return '<tr><td class="muted">No lab values recognised.</td></tr>';
    const rows = keys.map(k => {
      const m = ms[k];
      const flag = m.flag && m.flag !== 'normal' ? `<span class="tag ${m.flag === 'high' ? 'high' : 'low-flag'}">${m.flag}</span>`
        : m.flag === 'normal' ? '<span class="tag normal">normal</span>' : '';
      const urineAbn = (k === 'urine_rbc' && String(m.value) === '0') || ((k === 'urine_albumin' || k === 'urine_sugar') && m.value > 0);
      const src = m.method === 'llm' ? '<span class="tag src-llm">AI</span>' : '<span class="tag src-rules">rules</span>';
      const note = m.note ? `<div class="muted small">${esc(m.note)}</div>` : '';
      return `<tr><td>${esc(m.label || k)}${note}</td><td><b>${displayValue(k, m)}</b></td><td class="muted">${esc(m.unit || '')}</td>
        <td class="muted">${m.normal ? m.normal[0] + ' – ' + m.normal[1] : ''}</td><td>${urineAbn ? '<span class="tag abnormal">abnormal</span>' : flag}</td><td>${src}</td></tr>`;
    }).join('');
    return `<tr><th>Test</th><th>Result</th><th>Unit</th><th>Normal range</th><th>Flag</th><th>Source</th></tr>${rows}`;
  }

  function diseaseBlocks(data) {
    return Object.entries(SCHEMA).map(([d, spec]) => {
      const inp = (data.model_inputs || {})[d] || {};
      const rd = (data.readiness || {})[d] || { status: 'insufficient', coverage: 0 };
      const on = rd.status !== 'insufficient';
      const statusTag = { complete: '<span class="tag normal">Complete</span>', partial: '<span class="tag borderline">Partial</span>',
        insufficient: '<span class="tag est">Insufficient data</span>' }[rd.status];
      const fields = spec.fields.map(f => {
        const e = inp[f.key];
        const cls = e ? (e.origin === 'report' ? 'from-report' : 'derived') : '';
        const val = e ? e.value : '';
        const hint = e && e.note ? esc(e.note) : (e ? (e.origin === 'report' ? '' : e.origin === 'llm' ? 'AI-extracted' : 'calculated') : '');
        const control = f.kind === 'cat'
          ? `<select name="${f.key}"><option value="">— estimate —</option>${f.options.map(o => `<option value="${esc(o.value)}" ${String(val) === String(o.value) ? 'selected' : ''}>${esc(o.label)}</option>`).join('')}</select>`
          : `<input type="number" name="${f.key}" step="${f.step}" value="${val === '' ? '' : val}" placeholder="estimate">`;
        return `<div class="field ${cls}"><label>${esc(f.label)} ${f.unit ? `<span class="unit">(${esc(f.unit)})</span>` : ''}</label>${control}<div class="hint">${hint}</div></div>`;
      }).join('');
      return `<div class="disease-block ${on ? '' : 'off'}" data-disease="${d}">
        <div class="disease-head"><label class="row" style="gap:.5rem"><input type="checkbox" class="inc" ${on ? 'checked' : ''}>
          <h3>${esc(spec.title)}</h3></label>
          ${statusTag}<div class="cov" title="${rd.coverage}% of inputs found"><i style="width:${rd.coverage}%"></i></div>
          <span class="muted small">${rd.coverage}%</span></div>
        <div class="form-grid">${fields}</div></div>`;
    }).join('');
  }

  async function show(data) {
    REPORT = data;
    SCHEMA = SCHEMA || await DF.get('/api/schema');
    $('step-upload').classList.add('hidden');
    $('step-review').classList.remove('hidden');
    setStep(2);
    const doc = data.document || {};
    $('doc-name').textContent = data.filename || doc.filename || '';
    $('doc-meta').innerHTML = `${doc.pages || 0} page(s) · ${doc.method === 'ocr' ? 'scanned (OCR)' : doc.method === 'mixed' ? 'digital + OCR' : 'digital'}` +
      (doc.ocr_confidence != null ? ` · ${doc.ocr_confidence}% OCR confidence` : '');
    const warns = [...(doc.warnings || []), ...(data.warnings || [])];
    $('doc-warnings').innerHTML = warns.length ? `<div class="warn-box"><ul>${warns.map(w => `<li>${esc(w)}</li>`).join('')}</ul></div>` : '';
    $('measure-table').innerHTML = measureTable(data.measurements || {});
    $('raw-text').textContent = data.text_preview || '';
    $('disease-blocks').innerHTML = diseaseBlocks(data);
    document.querySelectorAll('.disease-block .inc').forEach(cb =>
      cb.addEventListener('change', () => cb.closest('.disease-block').classList.toggle('off', !cb.checked)));
    $('chat-link').href = `/chat?report=${data.id}`;
    if (data.predictions && data.predictions.length) renderPredictions(data.predictions, {});
    if (data.explanation) {
      $('step-explain').classList.remove('hidden');
      $('explain-out').innerHTML = DF.md(data.explanation) + '<p class="muted small mt-1">Saved explanation — click “Generate explanation” to refresh it.</p>';
    }
  }

  // ───────── predict ─────────
  $('run-pred').addEventListener('click', async ev => {
    const inputs = {}, diseases = [];
    document.querySelectorAll('.disease-block').forEach(b => {
      if (!b.querySelector('.inc').checked) return;
      const d = b.dataset.disease; diseases.push(d); inputs[d] = {};
      b.querySelectorAll('input[name], select[name]').forEach(el => { if (el.value !== '') inputs[d][el.name] = el.value; });
    });
    if (!diseases.length) { alert('Select at least one disease to assess.'); return; }
    DF.busy(ev.currentTarget, true, 'Predicting…');
    try {
      const res = await DF.post(`/api/reports/${REPORT.id}/predict`, { inputs, diseases });
      renderPredictions(res.predictions, res.errors);
    } catch (e) { alert(e.message); }
    finally { DF.busy(ev.currentTarget, false); }
  });

  function renderPredictions(preds, errors) {
    $('step-results').classList.remove('hidden');
    $('step-explain').classList.remove('hidden');
    setStep(3);
    const errs = Object.entries(errors || {}).map(([d, m]) => `<div class="err-box mb-1">${esc(SCHEMA[d].title)}: ${esc(m)}</div>`).join('');
    $('pred-results').innerHTML = errs + preds.map(p => DF.renderPrediction(p)).join('');
    $('step-results').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // ───────── explain ─────────
  $('explain-btn').addEventListener('click', async ev => {
    DF.busy(ev.currentTarget, true, 'Writing…');
    setStep(4);
    await DF.streamInto(`/api/reports/${REPORT.id}/explain`, {}, $('explain-out'));
    DF.busy(ev.currentTarget, false);
  });

  $('delete-report').addEventListener('click', async () => {
    if (!confirm('Delete this report, its predictions and the stored file? This cannot be undone.')) return;
    await DF.del(`/api/reports/${REPORT.id}`);
    location.href = '/upload';
  });

  if (window.REPORT_ID) DF.get(`/api/reports/${window.REPORT_ID}`).then(show).catch(e => alert(e.message));
})();
