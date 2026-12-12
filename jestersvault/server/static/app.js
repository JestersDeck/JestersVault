// JestersVault web UI: one codebase for phone and desktop. No build step.
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

// ---- auth: a pairing link (?token=...) is remembered, then removed from the address bar
const qs = new URLSearchParams(location.search);
if (qs.get('token')) { localStorage.setItem('cv_token', qs.get('token')); history.replaceState({}, '', location.pathname); }
const TOKEN = localStorage.getItem('cv_token') || '';
const withTok = u => TOKEN ? u + (u.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(TOKEN) : u;
async function api(path, opts = {}) {
  opts.headers = Object.assign({}, opts.headers, TOKEN ? {'X-Token': TOKEN} : {});
  const r = await fetch(path, opts);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch {} throw Object.assign(new Error(m), {status: r.status}); }
  return r.json();
}
const post = (p, body) => api(p, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})});
function toast(msg) { const t = $('#toast'); t.textContent = msg; t.style.display = 'block'; clearTimeout(toast.t); toast.t = setTimeout(() => t.style.display = 'none', 2600); }

// ---- tabs
function showTab(name) {
  document.querySelectorAll('section').forEach(s => s.classList.toggle('on', s.id === name));
  document.querySelectorAll('#nav button').forEach(b => b.classList.toggle('on', b.dataset.tab === name));
  if (name === 'inbox') loadInbox(); if (name === 'coll') loadColl(); if (name === 'pair') loadPair();
}
$('#nav').onclick = e => e.target.dataset.tab && showTab(e.target.dataset.tab);

// ---- meta
let META = {games: []};
async function init() {
  try {
    META = await api('/api/health');
    $('#game').innerHTML = META.games.map(g => `<option value="${g.id}">${esc(g.name)}${g.indexed ? '' : ' (not indexed)'}</option>`).join('');
    $('#conn').textContent = `● ${META.printings.toLocaleString()} cards loaded`; $('#conn').style.color = 'var(--ok)';
  } catch (e) { $('#conn').textContent = '● cannot reach PC'; $('#conn').style.color = 'var(--bad)'; }
  $('#device').value = localStorage.getItem('cv_device') || (/Mobi|Android|iPhone/.test(navigator.userAgent) ? 'phone' : 'desktop');
  refreshBadge(); migrateOldQueue().then(renderQueue, renderQueue);
}
$('#device').onchange = () => localStorage.setItem('cv_device', $('#device').value);

// ---- offline queue (IndexedDB): photos taken while the PC is unreachable wait here
const idb = new Promise((res, rej) => { const r = indexedDB.open('jestersvault', 1); r.onupgradeneeded = () => r.result.createObjectStore('q', {keyPath: 'id', autoIncrement: true}); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
const qop = async (mode, fn) => { const db = await idb; return new Promise((res, rej) => { const st = db.transaction('q', mode).objectStore('q'); const rq = fn(st); rq.onsuccess = () => res(rq.result); rq.onerror = () => rej(rq.error); }); };
const qAdd = item => qop('readwrite', s => s.add(item)); const qAll = () => qop('readonly', s => s.getAll()); const qDel = id => qop('readwrite', s => s.delete(id));

// photos queued before the rename sit in the old 'cardvault' database: move them over once
const migrateOldQueue = () => new Promise(done => {
  const r = indexedDB.open('cardvault');
  r.onupgradeneeded = () => r.transaction.abort();  // it never existed: don't create it
  r.onerror = e => { e.preventDefault(); done(); };
  r.onsuccess = () => {
    const old = r.result, finish = () => { old.close(); done(); };
    if (!old.objectStoreNames.contains('q')) return finish();
    const rq = old.transaction('q').objectStore('q').getAll();
    rq.onerror = finish;
    rq.onsuccess = async () => {
      try { for (const {id, ...item} of rq.result) { await qAdd(item); old.transaction('q', 'readwrite').objectStore('q').delete(id); } }
      finally { finish(); }
    };
  };
});

const uploads = [];  // in-memory log of this session
async function sendFile(file, game, device) {
  const fd = new FormData(); fd.append('file', file); fd.append('game', game); fd.append('device', device);
  return api('/api/scans', {method: 'POST', body: fd});
}
async function handleFiles(fileList) {
  const game = $('#game').value, device = $('#device').value || 'unknown';
  for (const file of fileList) {
    const u = {name: file.name, thumb: URL.createObjectURL(file), state: 'uploading'}; uploads.unshift(u); renderQueue();
    try {
      const s = await sendFile(file, game, device);
      const top = s.result.candidates[0]; u.state = 'done'; u.label = top ? `${top.name} (${top.set_code.toUpperCase()} ${top.collector_number})` : 'no match'; u.conf = s.result.confident;
    } catch (e) {
      if (e.status && e.status < 500 && e.status !== 503) { u.state = 'error'; u.label = e.message; }
      else { await qAdd({blob: file, name: file.name, game, device}); u.state = 'queued'; u.label = 'Saved on this device. Will upload when the PC is reachable.'; }
    }
    renderQueue(); refreshBadge();
  }
}
async function retryQueued() {
  const items = await qAll(); let ok = 0;
  for (const it of items) { try { await sendFile(new File([it.blob], it.name), it.game, it.device); await qDel(it.id); ok++; } catch (e) { break; } }
  toast(ok ? `Uploaded ${ok} queued photo${ok > 1 ? 's' : ''}` : 'PC still unreachable'); renderQueue(); refreshBadge();
}
async function renderQueue() {
  const q = await qAll().catch(() => []);
  $('#queuePanel').style.display = (uploads.length || q.length) ? 'block' : 'none';
  $('#offline').style.display = $('#retry').style.display = q.length ? '' : 'none';
  $('#offline').textContent = `${q.length} waiting on this device`;
  $('#uploads').innerHTML = uploads.slice(0, 30).map(u => `<div class="up"><img src="${u.thumb}" width="40" style="border-radius:4px">
    <div style="flex:1;min-width:0"><div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(u.label || u.name)}</div></div>
    <span class="pill ${u.state === 'done' ? (u.conf ? 'ok' : 'warn') : u.state === 'error' ? 'bad' : 'warn'}">${u.state === 'done' ? (u.conf ? 'matched' : 'review') : u.state}</span></div>`).join('');
}
$('#retry').onclick = retryQueued;
$('#camBtn').onclick = () => $('#cam').click(); $('#filesBtn').onclick = () => $('#files').click();
$('#cam').onchange = e => { handleFiles(e.target.files); e.target.value = ''; };
$('#files').onchange = e => { handleFiles(e.target.files); e.target.value = ''; };
const drop = $('#drop');
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => handleFiles([...e.dataTransfer.files].filter(f => f.type.startsWith('image/'))));

async function refreshBadge() {
  try { const n = (await api('/api/scans?status=pending')).length; const b = $('#inboxBadge'); b.textContent = n; b.style.display = n ? '' : 'none'; } catch {}
}

// ---- inbox / review
const draft = {};   // scanId -> {printing, finish, condition, qty}
const VERDICT = {agree: ['ok', 'picture and printed text agree'], ocr_rescue: ['ok', 'matched by its printed number'],
  conflict: ['bad', 'picture and printed text name different cards'], card_confirmed: ['', 'card name confirmed by printed text']};
function howDecided(r) {
  const o = r.ocr, q = r.quality || {}, rows = (r.checks || []).map(c => `<div>${esc(c.name)} <span class="mute">· ${c.ms} ms · ${esc(c.note || '')}</span></div>`).join('');
  const read = o ? `<div>Printed text read: ${[o.number != null ? `#${o.number}${o.total ? '/' + o.total : ''}` : '', o.set_code ? o.set_code.toUpperCase() : '', o.title || ''].filter(Boolean).map(esc).join(' · ') || 'nothing legible'}</div>` : '';
  return `<details style="margin-top:8px"><summary class="mute small" style="cursor:pointer">How this was decided</summary><div class="small" style="padding:6px 0">${rows}${read}</div></details>`;
}
const price = (p, f) => { const v = (p.prices || {})[{nonfoil: 'usd', foil: 'usd_foil', etched: 'usd_etched'}[f] || 'usd']; return v ? '$' + v : '—'; };
const cardImg = p => p.local_image || p.image_url || '';
async function loadInbox() {
  let scans; try { scans = await api('/api/scans?status=pending'); } catch (e) { return toast(e.message); }
  $('#inboxInfo').textContent = scans.length ? `${scans.length} scan${scans.length > 1 ? 's' : ''} waiting for your review` : 'Nothing waiting. Scan some cards!';
  $('#commitConf').style.display = scans.length ? '' : 'none';
  const b = $('#inboxBadge'); b.textContent = scans.length; b.style.display = scans.length ? '' : 'none';
  for (const s of scans) if (!draft[s.id]) {
    const top = s.result.candidates[0];
    if (top) draft[s.id] = {printing: top, finish: (s.result.finish || {}).finish || top.finishes[0], condition: 'NM', qty: 1};
  }
  $('#inboxList').innerHTML = scans.map(scanCard).join('');
}
function scanCard(s) {
  const r = s.result, d = draft[s.id];
  if (!d) return `<div class="panel"><div class="scan"><img class="crop" src="${withTok(s.card_url)}"><div><div class="h">No match found</div>
    <div class="mute small">${r.detected ? '' : "Couldn't find the card edges. Try a plainer background. "}Search for it below or reject.</div>${searchBox(s.id)}
    <div class="row" style="margin-top:10px"><button class="btn bad" onclick="reject('${s.id}')">Reject</button></div></div></div></div>`;
  const p = d.printing, conds = (META.games[0] || {}).conditions || ['NM'];
  const fin = r.finish || {}, both = p.finishes.length > 1;
  const alts = r.candidates.map(c => `<div class="alt ${c.id === p.id ? 'sel' : ''}" onclick="pick('${s.id}','${c.id}')">
      <img src="${cardImg(c)}" loading="lazy"><div>${esc(c.set_code.toUpperCase())} #${esc(c.collector_number)}<br>${Math.round(c.score * 100)}%</div></div>`).join('');
  return `<div class="panel" id="scan-${s.id}"><div class="scan">
    <div><img class="crop" src="${withTok(s.card_url)}"><div class="mute small" style="margin-top:4px">${esc(s.device_name || '')}</div></div>
    <div style="min-width:0">
      <div class="row"><span class="h" style="font-size:17px">${esc(p.name)}</span>
        ${r.confident ? '<span class="pill ok">confident</span>' : '<span class="pill warn">please check</span>'}
        ${r.ambiguous_printing ? '<span class="pill warn">same card, several printings look alike</span>' : ''}
        ${VERDICT[r.verdict] && VERDICT[r.verdict][1] ? `<span class="pill ${VERDICT[r.verdict][0]}">${VERDICT[r.verdict][1]}</span>` : ''}</div>
      ${(r.quality && r.quality.problems && r.quality.problems.length) ? `<div class="small" style="color:var(--warn);margin-top:4px">Retake may help: photo looks ${r.quality.problems.map(esc).join(', ')}.</div>` : ''}
      <div class="mute">${esc(p.set_name)} · ${esc(p.set_code.toUpperCase())} #${esc(p.collector_number)} · ${esc(p.rarity)} · <b>${price(p, d.finish)}</b></div>
      <div class="row" style="margin:10px 0">
        <label class="small mute">Finish <select onchange="upd('${s.id}','finish',this.value)">${p.finishes.map(f => `<option ${f === d.finish ? 'selected' : ''}>${f}</option>`).join('')}</select></label>
        <label class="small mute">Condition <select onchange="upd('${s.id}','condition',this.value)">${conds.map(c => `<option ${c === d.condition ? 'selected' : ''}>${c}</option>`).join('')}</select></label>
        <label class="small mute">Qty <input type="number" min="1" value="${d.qty}" onchange="upd('${s.id}','qty',+this.value)"></label>
      </div>
      ${both ? `<div class="small ${fin.confidence >= 0.8 ? 'mute' : ''}" style="color:var(--warn);margin-bottom:6px">Finish is a guess (${esc(fin.reason || '')}). Check your card: foil vs. non-foil can't be reliably told from one photo.</div>` : ''}
      <div class="mute small">Other possible matches</div><div class="alts">${alts}</div>
      ${searchBox(s.id)}
      ${howDecided(r)}
      <div class="row" style="margin-top:10px"><button class="btn" onclick="commit('${s.id}')">Add to collection</button>
        <button class="btn bad" onclick="reject('${s.id}')">Reject</button></div>
    </div></div></div>`;
}
const searchBox = id => `<div style="margin-top:6px"><input type="search" placeholder="Not it? Search by name…" style="width:100%" oninput="searchCards('${id}',this)"><div class="results" style="display:none"></div></div>`;
let searchT;
function searchCards(id, el) {
  clearTimeout(searchT); const box = el.nextElementSibling;
  if (el.value.trim().length < 2) { box.style.display = 'none'; return; }
  searchT = setTimeout(async () => {
    const res = await api('/api/printings/search?limit=30&q=' + encodeURIComponent(el.value.trim()));
    box.style.display = res.length ? '' : 'none';
    box.innerHTML = res.map((p, i) => `<div data-i="${i}">${esc(p.name)} <span class="mute small">· ${esc(p.set_name)} #${esc(p.collector_number)}</span></div>`).join('');
    box.onclick = e => { const i = e.target.closest('[data-i]')?.dataset.i; if (i == null) return; setPrinting(id, res[i]); };
  }, 250);
}
function setPrinting(id, p) {
  const old = draft[id] || {};
  draft[id] = {printing: p, finish: p.finishes.includes(old.finish) ? old.finish : p.finishes[0], condition: old.condition || 'NM', qty: old.qty || 1};
  rerender(id);
}
let lastScans = [];
async function rerender(id) {
  const scans = await api('/api/scans?status=pending'); const s = scans.find(x => x.id === id); if (!s) return;
  const el = document.getElementById('scan-' + id);
  if (el) el.outerHTML = scanCard(s); else loadInbox();
}
window.pick = async (id, pid) => { const s = (await api('/api/scans?status=pending')).find(x => x.id === id); setPrinting(id, s.result.candidates.find(c => c.id === pid)); };
window.upd = (id, k, v) => { draft[id][k] = v; if (k === 'finish') rerender(id); };
window.commit = async id => { const d = draft[id]; try { await post(`/api/scans/${id}/commit`, {printing_id: d.printing.id, finish: d.finish, condition: d.condition, qty: d.qty}); toast(`Added ${d.printing.name}`); delete draft[id]; loadInbox(); } catch (e) { toast(e.message); } };
window.reject = async id => { await post(`/api/scans/${id}/reject`); delete draft[id]; loadInbox(); };
$('#commitConf').onclick = async () => { const r = await post('/api/scans/commit_confident'); toast(r.committed ? `Committed ${r.committed} confident scan${r.committed > 1 ? 's' : ''}` : 'Nothing confident enough to auto-commit. Review them below.'); loadInbox(); };

// ---- collection
async function loadColl() {
  const q = $('#collQ').value;
  const [items, st] = await Promise.all([api('/api/collection?q=' + encodeURIComponent(q)), api('/api/collection/stats')]);
  $('#stats').innerHTML = `<div class="stat"><b>${st.cards}</b><span class="mute small">cards</span></div><div class="stat"><b>${st.unique}</b><span class="mute small">unique entries</span></div>
    <div class="stat"><b>$${st.value_usd.toLocaleString()}</b><span class="mute small">est. value${st.unpriced ? ` (${st.unpriced} unpriced)` : ''}</span></div>`;
  $('#export').href = withTok('/api/collection/export.csv');
  $('#collTable').innerHTML = items.length ? `<tr><th></th><th>Card</th><th class="hide-mobile">Set</th><th>Finish</th><th>Cond</th><th>Qty</th><th>Price</th><th></th></tr>` +
    items.map(i => `<tr><td>${i.local_image ? `<img src="${i.local_image}" loading="lazy">` : ''}</td><td><b>${esc(i.name)}</b></td>
      <td class="hide-mobile mute">${esc(i.set_code.toUpperCase())} #${esc(i.collector_number)}</td><td>${esc(i.finish)}</td><td>${esc(i.condition)}</td>
      <td><input type="number" min="0" value="${i.qty}" onchange="setQty(${i.id},+this.value)"></td>
      <td>${i.unit_price != null ? '$' + (i.unit_price * i.qty).toFixed(2) : '—'}</td>
      <td><button class="btn bad" onclick="del(${i.id})" title="Remove">✕</button></td></tr>`).join('') :
    '<tr><td class="mute" style="padding:20px">Your collection is empty. Scan cards and commit them from the Inbox.</td></tr>';
}
let collT; $('#collQ').oninput = () => { clearTimeout(collT); collT = setTimeout(loadColl, 250); };
window.setQty = async (id, qty) => { await api('/api/collection/' + id, {method: 'PATCH', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({qty})}); loadColl(); };
window.del = async id => { await api('/api/collection/' + id, {method: 'DELETE'}); loadColl(); };

// ---- pairing
async function loadPair() {
  try { const p = await api('/api/pair'); $('#pairUrl').textContent = p.url; $('#qr').src = withTok('/api/pair/qr.svg?t=' + Date.now()); }
  catch (e) { $('#pairUrl').textContent = e.message; }
}
init();
