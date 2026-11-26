/* AI Health Assistant chat */
(() => {
  const $ = id => document.getElementById(id);
  const log = $('log'), msg = $('msg'), form = $('chat-form'), sendBtn = $('send');
  let chatId = window.CHAT_ID || null, busy = false;

  const params = new URLSearchParams(location.search);
  if (params.get('report')) $('report-select').value = params.get('report');

  function addUser(text) {
    $('empty')?.remove();
    const d = document.createElement('div');
    d.className = 'msg user'; d.textContent = text;
    log.appendChild(d); log.scrollTop = log.scrollHeight;
  }
  function addAssistant(html) {
    $('empty')?.remove();
    const d = document.createElement('div');
    d.className = 'msg assistant md'; d.innerHTML = html || '';
    log.appendChild(d); log.scrollTop = log.scrollHeight;
    return d;
  }
  function lockReport(name) {
    $('report-ctl').classList.add('hidden');
    const b = $('report-badge');
    if (name) { b.textContent = '📄 ' + name; b.classList.remove('hidden'); }
    $('del-chat').classList.remove('hidden');
  }

  async function send(text) {
    text = text.trim();
    if (!text || busy) return;
    busy = true; DF.busy(sendBtn, true, '');
    addUser(text); msg.value = ''; autosize();
    const out = addAssistant();
    const body = { message: text, chat_id: chatId, report_id: chatId ? null : ($('report-select').value || null) };
    const obs = new MutationObserver(() => { log.scrollTop = log.scrollHeight; });
    obs.observe(out, { childList: true, subtree: true });
    await DF.streamInto('/api/chat', body, out, {
      onEvent: ev => {
        if (ev.type === 'chat' && !chatId) {
          chatId = ev.chat_id;
          history.replaceState(null, '', `/chat/${chatId}`);
          const sel = $('report-select');
          lockReport(ev.report_id ? sel.options[sel.selectedIndex].text : null);
        }
      }
    });
    obs.disconnect();
    busy = false; DF.busy(sendBtn, false); msg.focus();
  }

  form.addEventListener('submit', e => { e.preventDefault(); send(msg.value); });
  msg.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(msg.value); } });
  function autosize() { msg.style.height = 'auto'; msg.style.height = Math.min(msg.scrollHeight, 160) + 'px'; }
  msg.addEventListener('input', autosize);
  document.querySelectorAll('.chip').forEach(c => c.addEventListener('click', () => send(c.dataset.q)));

  $('del-chat').addEventListener('click', async () => {
    if (!chatId || !confirm('Delete this conversation?')) return;
    await DF.del(`/api/chats/${chatId}`);
    location.href = '/chat';
  });

  if (chatId) {
    DF.get(`/api/chats/${chatId}`).then(c => {
      lockReport(c.report_name);
      c.messages.forEach(m => m.role === 'user' ? addUser(m.content) : addAssistant(DF.md(m.content, m.sources) + DF.sourcesHTML(m.sources)));
    });
  }
})();
