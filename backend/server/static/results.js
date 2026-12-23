// Results / processing page: status polling, 3D viewer, measurements, reference comparison.
import { $, api, fmt, ui, esc, renameScan } from './common.js?v=6';
import { makeViewer, ringColour } from './viewer.js?v=6';
let viewer = null;
export function disposeResults() { if (viewer) { viewer.dispose(); viewer = null; } }

// the scan's name with a rename button next to it
const title = n => `<div class="ttl"><h2 id="sname">${esc(n)}</h2><button class="sec" id="rename" title="Rename">✎ Rename</button></div>`;
function nameButton(id, s) {
  $('#rename').onclick = async () => {
    try { const n = await renameScan(id, s.meta.name); if (n) { s.meta.name = n; $('#sname').textContent = n; } }
    catch (e) { alert('Rename failed: ' + e.message); }
  };
}

// ---------------- scan page ----------------
export async function scanPage(id) {
  const app = $('#app');
  app.innerHTML = `<div id="sp"><div class="card"><span class="mut">Loading…</span></div></div>`;
  let shown = null;
  const tick = async () => {
    let s; try { s = await api('/api/scans/' + id); } catch (e) { app.innerHTML = '<div class="card">Scan not found</div>'; clearInterval(ui.pollTimer); return; }
    const st = s.status.stage;
    if (st === 'done' && s.measurements) { if (shown !== 'done' || (s.compare.length && !shown_cmp)) { shown = 'done'; shown_cmp = s.compare.length > 0; renderResult(id, s); } clearInterval(ui.pollTimer); return; }
    shown = st;
    $('#sp').innerHTML = `<div class="card">${title(s.meta.name)}
      <div class="row" style="align-items:center"><div style="flex:3"><div class="bar"><i style="width:${100 * (s.status.progress || 0)}%"></i></div></div><span class="pill ${st === 'failed' ? 'bad' : 'run'}" style="flex:0">${st}</span></div>
      <p class="small mut">${s.n_input} file(s) uploaded. ${st === 'failed' ? '<b style="color:var(--bad)">' + (s.status.error || '') + '</b>' : (s.meta.mode === 'walk' ? 'Processing takes about half a minute.' : 'Processing takes about 2–3 min.') + ' You can close this page.'}</p>
      <pre>${(s.log_tail || []).join('\n')}</pre>
      ${st === 'capturing' ? `<button id="go">Start processing</button>` : ''}
      ${st === 'failed' ? `<button class="sec" id="retry">Retry</button>` : ''}
      <button class="sec" id="del" style="margin-top:8px">Delete</button></div>`;
    nameButton(id, s);
    $('#go') && ($('#go').onclick = () => api(`/api/scans/${id}/start`, { method: 'POST' }));
    $('#retry') && ($('#retry').onclick = () => api(`/api/scans/${id}/start`, { method: 'POST' }));
    $('#del').onclick = async () => { if (confirm('Delete scan?')) { await fetch('/api/scans/' + id, { method: 'DELETE' }); location.hash = '/'; } };
  };
  let shown_cmp = false;
  ui.pollTimer = setInterval(tick, 1000); await tick();
}

function qa(m, warning) {
  const s = m.scale || {}; const e = Math.abs(s.edge_vs_sheet_pct ?? 99);
  if (s.vi) {  // walk-around scan: the size from the phone's motion sensors
    // (its own +- is not shown: it said 0.5 % for an arm that was 3 % too big, because it cannot see the arm's movement)
    const sd = s.vi.scale_sd_pct, ok = sd != null && sd < 1 && !warning;
    return { ok, html: `<span class="pill ${ok ? 'ok' : 'run'}">${ok ? 'Size measured (motion sensors)' : 'Size not certain'}</span>
      <span class="small mut"> ${s.vi.frames_placed} of ${s.vi.frames_total} video frames placed · ${s.sfm_images} photos</span>` };
  }
  if (s.method === 'ar') {  // phone AR tracking (WebXR / ARKit): no card
    const ok = s.ar_scale_spread_pct < 0.8 && s.ar_frames >= 20 && s.ar_path_mm > 300;
    return { ok, html: `<span class="pill ${ok ? 'ok' : 'bad'}">${ok ? 'Scale verified (phone AR)' : 'Scale check FAILED'}</span>
      <span class="small mut"> ${s.ar_frames}/${s.ar_frames_total} AR frames · camera path ${fmt(s.ar_path_mm / 10, 0)} cm · scale consistency ±${fmt(s.ar_scale_spread_pct, 2)}% · ${s.sfm_images} views
      ${ok ? '' : '<br><b style="color:var(--bad)">Rescan moving the phone further around the arm (at least 30 cm path).</b>'}</span>` };
  }
  if (s.card_views != null) {  // ID-1 card reference
    const ok = e < 0.6 && s.card_views >= 8 && (s.median_reproj_px ?? 9) < 1.5;
    return { ok, html: `<span class="pill ${ok ? 'ok' : 'bad'}">${ok ? 'Scale verified (card)' : 'Scale check FAILED'}</span>
      <span class="small mut"> card seen in ${s.card_views} photos · sides ${(s.card_sides_mm || []).map(x => fmt(x, 1)).join(' / ')} mm · shape check ${fmt(s.edge_vs_sheet_pct, 2)}% · reproj ${fmt(s.median_reproj_px, 2)} px · ${s.sfm_images} views
      ${ok ? '' : '<br><b style="color:var(--bad)">Rescan with the card fully visible in more photos.</b>'}</span>` };
  }
  const ok = e < 0.5 && (s.sheet_fits || []).length >= 1 && (s.median_reproj_px ?? 9) < 1.5;
  return { ok, html: `<span class="pill ${ok ? 'ok' : 'bad'}">${ok ? 'Scale verified (sheets)' : 'Scale check FAILED'}</span>
    <span class="small mut"> sheets ${(s.sheet_fits || []).length} · markers ${s.markers} · fit RMS ${fmt((s.sheet_fits || [])[0]?.rms_mm, 2)} mm · edge check ${fmt(s.edge_vs_sheet_pct, 2)}% · reproj ${fmt(s.median_reproj_px, 2)} px · ${s.sfm_images} views</span>` };
}

function renderResult(id, s) {
  disposeResults();
  const m = s.measurements, L = m.landmarks || {};
  const f = n => `/api/scans/${id}/file/result/${n}`;
  const q = qa(m, s.warning);
  const cmpRows = s.compare.map(c => `<tr><td>${c.reference}</td><td>${fmt(c.surface_median_abs_mm, 2)}</td><td>${fmt(c.girth_mean_abs_diff_mm, 1)}</td><td>${fmt(c.girth_mean_diff_mm, 1)}</td><td>${fmt(c.zone_volume_diff_pct, 1)}%</td><td>${fmt(c.coverage_pct_within_3mm, 0)}%</td></tr>`).join('');
  $('#sp').innerHTML = `
  <div class="card">${title(s.meta.name)}${q.html}
    <div style="margin-top:6px"><span class="pill ${m.mesh.data_coverage_pct >= 90 ? 'ok' : 'bad'}">Surface seen: ${fmt(m.mesh.data_coverage_pct, 0)}%</span>
    <span class="small mut">${m.mesh.data_coverage_pct >= 90 ? 'complete capture' : 'parts of the limb were not seen and are interpolated — rescan with more views of the grey areas / better light'}</span></div></div>
  <div class="card" style="padding:8px" id="vcard"><div id="viewer"><div class="vbar vtop">
      <button data-v="front">Front</button><button data-v="back">Back</button><button data-v="left">Side</button><button data-v="right">Side</button><button data-v="tips">Tips</button>
      <span class="sp"></span><button data-a="spin" title="Spin">⟳</button><button data-a="png" title="Save picture">⤓</button><button data-a="full" title="Full screen">⛶</button></div>
      <div class="vhint">drag: rotate around the arm · two fingers / right-drag: move · pinch / wheel: zoom · double-tap: look at that spot</div></div>
    <div class="vbar" style="padding:8px 2px 2px"><span class="seg" id="shade"><button data-s="clay">Shape</button><button data-s="colour" class="on">Colour</button><button data-s="wire">Mesh</button></span>
      <button data-a="rings" id="rbtn">Girth rings</button>
      <span class="seg" id="layers" ${s.compare.length ? '' : 'hidden'}><button data-l="limb" class="on">Scan</button>${s.compare.map(c => `<button data-l="heat:${c.key}">Δ ${c.key.slice(0, 14)}</button>`).join('')}</span></div>
    <div class="small mut" style="padding:4px 6px 4px" id="legend"></div></div>
  <div class="card" id="photos"><div class="row" style="align-items:center;flex-wrap:nowrap"><h2 style="flex:1;margin:0">Photos</h2>
    <label class="small mut" style="flex:0 0 auto;display:flex;gap:6px;align-items:center"><input type="checkbox" id="ph_out" checked> cut-out in red</label></div>
    <p class="small mut" id="ph_note" style="margin:6px 0 10px">Loading…</p><div class="phgrid" id="ph_grid"></div></div>
  ${warningCard(s)}
  ${elbowCard(s.status.summary)}
  ${agreedCard(s, f)}
  <div class="card"><h2>Measurements</h2><div class="grid">
    <div class="stat"><div class="v">${fmt(L.wrist?.girth_mm)}</div><div class="k">Wrist girth (mm)</div></div>
    <div class="stat"><div class="v">${fmt(L.wrist_plus_50?.girth_mm)}</div><div class="k">Girth wrist +50 mm</div></div>
    <div class="stat"><div class="v">${fmt(L.wrist_plus_100?.girth_mm)}</div><div class="k">Girth wrist +100 mm</div></div>
    <div class="stat"><div class="v">${fmt(L.wrist_plus_150?.girth_mm)}</div><div class="k">Girth wrist +150 mm</div></div>
    <div class="stat"><div class="v">${fmt(L.hand_max?.girth_mm)}</div><div class="k">Hand girth incl. thumb (mm)</div></div>
    <div class="stat"><div class="v">${fmt(m.length_mm, 0)}</div><div class="k">Scanned length (mm)</div></div>
    <div class="stat"><div class="v">${fmt(m.volume_ml, 0)}</div><div class="k">Forearm volume wrist→+150 (ml)</div></div>
    <div class="stat"><div class="v">${fmt(m.mesh.surface_area_cm2, 0)}</div><div class="k">Surface (cm²)</div></div></div>
    <h3>Girth profile (from fingertips)</h3><canvas id="chart"></canvas></div>
  ${s.compare.length ? `<div class="card"><h2>Accuracy vs reference scans</h2><p class="small mut">Forearm zone (wrist → +170 mm), after rigid alignment. Hand/fingers excluded because posture differs between sessions.</p>
    <table><tr><th>Reference</th><th>Surface median |Δ| mm</th><th>Girth mean |Δ| mm</th><th>Girth bias mm</th><th>Volume Δ</th><th>Coverage</th></tr>${cmpRows}</table></div>` : ''}
  <div class="card"><h2>Export</h2><div class="row"><a class="btn sec" href="${f('limb.stl')}">STL</a><a class="btn sec" href="${f('limb.obj')}">OBJ</a><a class="btn sec" href="${f('limb.ply')}">PLY (colour)</a><a class="btn sec" href="${f('limb_surface.ply')}">Raw surface</a><a class="btn sec" href="${f('measurements.json')}">Measurements JSON</a></div></div>`;
  viewer = makeViewer($('#viewer'), { centrelineUrl: f('centreline.npy'), landmarks: L });
  viewer.setMode('colour');  // colour by default; scans without colour fall back to the shape view
  viewer.load(f('limb.glb'));
  const ringLegend = () => Object.entries(L).map(([k, v]) => `<b style="color:${ringColour(k)}">━</b> ${k.replace('wrist_plus_', 'wrist +').replace('hand_max', 'hand max').replace('_', ' ')} ${fmt(v.girth_mm)} mm`).join(' · ');
  const st = { rings: false, spin: false, layer: 'limb', shade: 'clay' };
  const legend = () => { $('#legend').innerHTML = [st.layer !== 'limb' ? 'Deviation from reference: <b style="color:#58f">−3 mm</b> · <b style="color:#3f3">0</b> · <b style="color:#f55">+3 mm</b> · grey = outside ±10 mm' : '', st.rings ? ringLegend() : ''].filter(Boolean).join('<br>'); };
  const seg = (box, b) => { box.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); };
  document.querySelectorAll('#vcard [data-v]').forEach(b => b.onclick = () => viewer.view(b.dataset.v));
  $('#shade').querySelectorAll('button').forEach(b => b.onclick = () => { seg($('#shade'), b); const v = b.dataset.s; viewer.setWire(v === 'wire'); viewer.setMode(v === 'colour' ? 'colour' : 'clay'); });
  $('#layers').querySelectorAll('button').forEach(b => b.onclick = () => { seg($('#layers'), b); st.layer = b.dataset.l;
    viewer.load(st.layer === 'limb' ? f('limb.glb') : `/api/scans/${id}/file/compare/${encodeURIComponent('heatmap_' + st.layer.split(':')[1] + '.glb')}`, { heat: st.layer !== 'limb' }); legend(); });
  document.querySelectorAll('#vcard [data-a]').forEach(b => b.onclick = () => {
    const a = b.dataset.a;
    if (a === 'rings') { st.rings = !st.rings; b.classList.toggle('on', st.rings); viewer.setRings(st.rings); legend(); }
    if (a === 'spin') { st.spin = !st.spin; b.classList.toggle('on', st.spin); viewer.setSpin(st.spin); }
    if (a === 'png') { const l = document.createElement('a'); l.href = viewer.snapshot(); l.download = `${(s.meta.name || id).replace(/[\\/:*?"<>|]/g, '_')}.png`; l.click(); }
    if (a === 'full') { const c = $('#vcard'); if (document.fullscreenElement) document.exitFullscreen(); else if (c.requestFullscreen) c.requestFullscreen().catch(() => c.classList.toggle('vfull')); else c.classList.toggle('vfull'); }
  });
  nameButton(id, s);
  drawChart($('#chart'), m, s.compare[0]);
  photos(id);
}

// every photo the server used, with its limb cut-out in red (tap: full size); photos left out of the model marked
async function photos(id) {
  let r; try { r = await api(`/api/scans/${id}/photos`); } catch (e) { $('#ph_note').textContent = 'Photos not available.'; return; }
  const out = new Set(r.left_out || []);
  const src = (n, size) => `/api/scans/${id}/photo/${n}?size=${size}&outline=${$('#ph_out').checked ? 1 : 0}&v=2`;
  const draw = () => {
    $('#ph_note').textContent = `${r.photos.length} photos in capture order` + (out.size ? ` · ${out.size} left out of the model (crossed)` : '') + '. Tap one to enlarge.';
    $('#ph_grid').innerHTML = r.photos.map((n, i) => `<figure class="ph${out.has(n) ? ' out' : ''}" data-n="${n}"><img loading="lazy" src="${src(n, 240)}" alt=""><figcaption>${i + 1}</figcaption></figure>`).join('');
    document.querySelectorAll('#ph_grid .ph').forEach(f => f.onclick = () => {
      const o = document.createElement('div'); o.className = 'phbox';
      o.innerHTML = `<img src="${src(f.dataset.n, 1400)}" alt=""><div class="small">${f.dataset.n}${out.has(f.dataset.n) ? ' · left out of the model' : ''} · tap to close</div>`;
      o.onclick = () => o.remove(); document.body.appendChild(o);
    });
  };
  $('#ph_out').onchange = draw; draw();
}

function drawChart(c, m, cmp) {
  const dpr = devicePixelRatio || 1; c.width = c.clientWidth * dpr; c.height = c.clientHeight * dpr; const x = c.getContext('2d'); x.scale(dpr, dpr);
  const W = c.clientWidth, H = c.clientHeight, P = 34; const wl = m.landmarks.wrist; const pr = m.profile.filter(p => !wl || p.s_mm <= wl.s_mm + 190);
  const xs = pr.map(p => p.s_mm), ys = pr.map(p => p.girth_mm);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys) * .9, y1 = Math.max(...ys) * 1.05;
  const X = v => P + (v - x0) / (x1 - x0) * (W - P - 8), Y = v => H - 22 - (v - y0) / (y1 - y0) * (H - 30);
  x.strokeStyle = '#30363d'; x.fillStyle = '#8b949e'; x.font = '11px sans-serif';
  for (let g = Math.ceil(y0 / 50) * 50; g < y1; g += 50) { x.beginPath(); x.moveTo(P, Y(g)); x.lineTo(W, Y(g)); x.stroke(); x.fillText(g, 2, Y(g) + 4); }
  for (let g = 0; g < x1; g += 50) { x.fillText(g, X(g) - 8, H - 6); }
  const line = (a, b, col, w) => { x.beginPath(); a.forEach((v, i) => i ? x.lineTo(X(v), Y(b[i])) : x.moveTo(X(v), Y(b[i]))); x.strokeStyle = col; x.lineWidth = w; x.stroke(); };
  line(xs, ys, '#2f81f7', 2.5);
  if (cmp && m.landmarks.wrist) { const w = m.landmarks.wrist.s_mm; line(cmp.girths.map(g => w + g.s_from_wrist_mm), cmp.girths.map(g => g.ref_mm), '#d29922', 1.5); x.fillStyle = '#d29922'; x.fillText('reference ' + cmp.reference, W - 200, 14); }
  for (const [k, v] of Object.entries(m.landmarks).filter(([k, v]) => v.s_mm <= x1)) { x.fillStyle = '#3fb950'; x.beginPath(); x.arc(X(v.s_mm), Y(v.girth_mm), 4, 0, 7); x.fill(); x.fillText(k.replace('wrist_plus_', 'W+').replace('_max', ''), X(v.s_mm) + 5, Y(v.girth_mm) - 6); }
}

// The size the scans of this arm agree on (limbscan/agree.py): one scan's size is right to about 1 %, several scans of
// the same arm settle it and show the one that is off.
function agreedCard(s, f) {
  const a = s.agreed; if (!a || a.scans < 2) return '';  // one scan is the result as it is
  const pct = v => `${v >= 1 ? '+' : ''}${fmt((v - 1) * 100, 1)} %`;
  const head = a.state === 'agreed' ? `Agreed size from ${a.agreeing} scans of this arm`
    : 'The scans of this arm disagree: scan it once more';
  const rows = a.members.map(m => `<tr><td>${esc(m.name)}</td><td>${fmt(m.wrist_mm)}</td><td>${pct(m.factor)}</td><td>${m.agrees ? 'agrees' : 'left out'}</td></tr>`).join('');
  const g = a.girths, st = k => g[k] ? `<div class="stat"><div class="v">${fmt(g[k].agreed_mm)}</div><div class="k">${k.replace('wrist_plus_', 'Wrist +').replace('hand_max', 'Hand max').replace('wrist', 'Wrist')} (mm)</div></div>` : '';
  return `<div class="card"><h2>${head}</h2>
    <p class="small mut">This scan is ${pct(a.factor)} against the agreed size${a.agrees ? '' : ' and is left out of it'}.${a.best ? ' Its model needs the least resizing: print from this one.' : ''}</p>
    ${a.state === 'agreed' ? `<div class="grid">${['wrist', 'wrist_plus_50', 'wrist_plus_100', 'wrist_plus_150', 'hand_max'].map(st).join('')}</div>
    <div class="row" style="margin-top:10px"><a class="btn" href="${f('limb_agreed.stl')}">STL at the agreed size</a></div>` : ''}
    <table style="margin-top:10px"><tr><th>Scan</th><th>Wrist (mm)</th><th>Size vs agreed</th><th></th></tr>${rows}</table></div>`;
}

// A model that was to have the elbow in it: is it there, and was it seen all round? In the app's words (result_screen.dart).
function elbowCard(m) {
  const [h, t] = m?.elbow === false ? ['The model ends below the elbow', 'Too little of the upper arm was in the photos. For a model with the elbow: sleeve up to the shoulder, elbow in the air, and the second round with the phone low.']
    : m?.elbow_seen_pct < 85 ? ['Part of the elbow is a guess', `About ${100 - m.elbow_seen_pct} % of its skin, mostly the underside, was in no photo. Scan again and take the second round lower: phone below the elbow, looking up.`] : [];
  return h ? `<div class="card" style="border-color:#d29922"><h2 style="color:#d29922">${h}</h2><p class="small">${t}</p></div>` : '';
}

// What makes the size of this scan unreliable (server: _size_warning), in the app's words (result_screen.dart).
function warningCard(s) {
  const w = s.warning; if (!w) return '';
  const text = {
    moved: `The arm moved by about ${fmt(w.shift_mm / 10, 0)} cm while the phone slid left and right, so the girths can be a few percent off. Scan again and keep the arm still for those few seconds. A small movement later, during the walk, does no harm.`,
    overlap: 'Two neighbouring photos of this quick scan show too little of the same arm to be matched, so the size between them rests on the phone alone. Scan again with the whole hand and forearm in view at every dot, or use a full scan.',
  }[w.kind] || `The phone's tracking lost its place during this scan (the arm ended up ${fmt(w.shift_mm / 10, 0)} cm from where the app had placed it). Scans like this came out 4–11 % wrong in size in four of six cases. The shape can still be looked at; do not print from it.`;
  return `<div class="card" style="border-color:#d29922"><h2 style="color:#d29922">Size not reliable: scan again</h2>
    <p class="small">${text}</p></div>`;
}
