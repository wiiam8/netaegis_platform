/* console NetAegis : routeur + vues */
(function(){
'use strict';
var $ = function(s, r){ return (r || document).querySelector(s); }, $$ = function(s, r){ return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
var esc = NA.esc, n = NA.n;
/* Si l'utilisateur change de page pendant qu'une vue charge encore, cette vue est abandonnée au lieu d'écrire dans la nouvelle page. */
var gen = 0, STALE = {stale: true};
function api(){ var g = gen; return NA.api.apply(NA, arguments).then(function(r){ if (g !== gen) throw STALE; return r; }, function(e){ throw g !== gen ? STALE : e; }); }
var TABS = [['overview','Vue d\'ensemble'], ['live','Direct 24/7'], ['scan','Analyser'], ['incidents','Incidents'], ['models','Modèles'], ['connect','Capteurs & API'], ['admin','Administration']];
var me = null, timers = [], es = null, view = $('#view');

/* ---------- briques ---------- */
function head(t, sub, actions){ return '<div class="ph"><div><h1>' + t + '</h1>' + (sub ? '<p>' + sub + '</p>' : '') + '</div><div class="gap">' + (actions || '') + '</div></div>'; }
function kpi(l, v, d, cls){ return '<div class="kpi ' + (cls || '') + '"><div class="l">' + esc(l) + '</div><div class="v">' + v + '</div>' + (d ? '<div class="d">' + d + '</div>' : '') + '</div>'; }
function card(t, sub, body, id, extra){ return '<div class="card"' + (id ? ' id="' + id + '"' : '') + '>' + (t ? '<div class="hd"><div><h3>' + t + '</h3>' + (sub ? '<div class="sub" style="margin:0">' + sub + '</div>' : '') + '</div>' + (extra || '') + '</div>' : '') + body + '</div>'; }
function table(cols, rows, o){
  o = o || {};
  return '<div class="tw"' + (o.max ? ' style="max-height:' + o.max + '"' : '') + '><table><thead><tr>' + cols.map(function(c){ return '<th class="' + (c.cls || '') + (c.sort ? ' sort' : '') + '"' + (c.sort ? ' data-sort="' + c.sort + '"' : '') + '>' + c.h + '</th>'; }).join('') + '</tr></thead><tbody>' +
    (rows.length ? rows.map(function(r, i){ return '<tr class="' + (o.click ? 'row' : '') + '" data-i="' + i + '">' + cols.map(function(c){ return '<td class="' + (c.cls || '') + '">' + c.f(r, i) + '</td>'; }).join('') + '</tr>'; }).join('') : '<tr><td colspan="' + cols.length + '"><div class="empty">' + (o.empty || 'Aucun résultat.') + '</div></td></tr>') + '</tbody></table></div>';
}
function every(ms, fn){ var id = setInterval(function(){ if (!document.hidden) fn().catch(function(){}); }, ms); timers.push(id); }
function cleanup(){ timers.forEach(clearInterval); timers = []; if (es) { es.close(); es = null; } closeDrawer(); }
function loading(){ view.innerHTML = '<div class="empty"><span class="spin"></span></div>'; }
function fail(e){ view.innerHTML = head('Oups', '') + '<div class="note bad">' + esc(e.message || e) + '</div>'; }
function openDrawer(html){ $('#drawer').innerHTML = '<button class="pill sm" id="dclose">fermer ✕</button>' + html; $('#drawer').classList.add('open'); $('#scrim').classList.add('open'); $('#dclose').onclick = closeDrawer; }
function closeDrawer(){ $('#drawer').classList.remove('open'); $('#scrim').classList.remove('open'); }
$('#scrim').onclick = closeDrawer; document.addEventListener('keydown', function(e){ if (e.key === 'Escape') closeDrawer(); });
function typeColor(types){ var m = {}; types.forEach(function(t, i){ m[t] = NA.TYPE_COLORS[i % NA.TYPE_COLORS.length]; }); return m; }
var ALL_TYPES = ['DDoS','DoS Hulk','DoS slowloris','PortScan','FTP-Patator','SSH-Patator','Web Attack - Brute Force','Bot','Infiltration','Unknown anomaly'];
var TCOL = typeColor(ALL_TYPES);
function can(role){ var r = {viewer: 1, analyst: 2, admin: 3}; return me && r[me.role] >= r[role]; }

/* ---------- authentification ---------- */
async function boot(){
  NA.onLogout = function(silent){ cleanup(); $('#login').hidden = false; if (silent) $('#lerr').textContent = 'Session expirée, reconnectez-vous.'; };
  if (NA.token) { try { me = await api('/api/auth/me'); return start(); } catch(e) {} }
  $('#login').hidden = false;
}
$('#loginform').onsubmit = async function(e){
  e.preventDefault(); $('#lerr').textContent = '';
  try {
    var r = await api('/api/auth/login', {method: 'POST', body: {username: $('#lu').value, password: $('#lp').value}});
    NA.setToken(r.token); me = r.user; $('#lp').value = ''; $('#login').hidden = true; start();
    if (r.default_password) setTimeout(function(){ NA.toast('Mot de passe par défaut : changez-le dans Administration.', true); }, 800);
  } catch(err) { $('#lerr').textContent = err.message; }
};
$('#logout').onclick = function(){ NA.logout(); };
function start(){
  $('#who').textContent = me.username + ' · ' + me.role;
  $('#tabs').innerHTML = TABS.filter(function(t){ return t[0] !== 'admin' || me.role === 'admin'; }).map(function(t){ return '<a href="#/' + t[0] + '" data-t="' + t[0] + '">' + t[1] + '</a>'; }).join('');
  route();
}
addEventListener('hashchange', function(){ if (me) route(); });

/* ---------- routeur ---------- */
async function route(){
  gen++; cleanup();
  var parts = (location.hash || '#/overview').slice(2).split('/'), name = parts[0] || 'overview';
  $$('#tabs a').forEach(function(a){ a.classList.toggle('on', a.dataset.t === name); });
  loading();
  try {
    if (name === 'scan' && parts[1]) await scanDetail(parts[1]);
    else await ({overview: overview, live: live, scan: scanHome, incidents: incidents, models: models, connect: connect, admin: admin}[name] || overview)();
  } catch(e) { if (e !== STALE) fail(e); }
}

/* ---------- vue d'ensemble ---------- */
async function overview(){
  var st; try { st = await api('/api/live/status'); } catch(e) { return view.innerHTML = head('Vue d\'ensemble', '') + '<div class="note bad">' + esc(e.message) + '</div>'; }
  if (!st.flows) {
    view.innerHTML = head('Bienvenue', 'Aucun trafic n\'a encore été analysé. Deux façons de commencer :') +
      '<div class="grid g2"><div class="card"><h3>Simuler une semaine complète</h3><div class="sub">7 jours, 24 h/24, trafic de bureau, nuits et week-ends calmes, 14 campagnes d\'attaques cachées dans le bruit.</div><button class="pill accent" id="gosim">lancer la simulation</button></div>' +
      '<div class="card"><h3>Analyser un fichier</h3><div class="sub">Une capture PCAP ou un CSV de flux : résultat en quelques secondes, avec des exemples prêts à l\'emploi.</div><a class="pill white" href="#/scan">ouvrir l\'analyse</a></div></div>';
    $('#gosim').onclick = async function(){ try { await api('/api/sim/start', {method: 'POST', body: {speed: 14400, days: 7, gnn: false}}); location.hash = '#/live'; } catch(e) { NA.toast(e.message, true); } };
    return;
  }
  var d = await Promise.all([api('/api/live/timeline?hours=168&buckets=84'), api('/api/live/heatmap'), api('/api/live/types'), api('/api/live/hosts?limit=8'), api('/api/incidents?limit=6'), api('/api/model')]);
  var tl = d[0], hm = d[1], ty = d[2], hosts = d[3], inc = d[4], mod = d[5], dr = mod.drift || {};
  view.innerHTML = head('Vue d\'ensemble', 'Ce que le réseau a fait sur la dernière semaine, jour et nuit.', '<a class="pill" href="#/live">direct 24/7</a><a class="pill white" href="#/scan">analyser un fichier</a>') +
    (mod.is_demo ? '<div class="note warn">⚠ Modèle de démonstration, entraîné sur du trafic simulé. Réentraînez-le sur vos données avant tout usage réel (voir Modèles).</div>' : '') +
    '<div class="grid g5">' + kpi('Flux analysés', n(st.flows), 'jusqu\'à ' + NA.time(st.last_event_ts) + ' UTC') + kpi('Attaques détectées', n(st.attacks), NA.pct(st.attacks / Math.max(st.flows, 1), 2) + ' du trafic', 'hot') +
    kpi('Incidents ouverts', n(st.open_incidents), st.urgent_incidents + ' urgents', st.urgent_incidents ? 'bad' : 'ok') + kpi('Capteurs', st.sensors_online + ' / ' + st.sensors, 'en ligne') + kpi('Latence par lot', n(st.last_batch_ms, 0) + ' ms', 'profil ' + esc(st.profile)) + '</div>' +
    '<div class="grid g21" style="margin-top:16px">' + card('Trafic sur 7 jours', 'flux analysés par période', '<div id="c1"></div>') + card('Attaques par type', 'sur la période', '<div id="c2"></div>') + '</div>' +
    '<div class="grid g21" style="margin-top:16px">' + card('Semaine type : jour × heure', 'où est le trafic, et où sont les attaques (points rouges)', '<div id="c3"></div>') + card('Santé du modèle', 'dérive des scores par rapport à la validation', '<div id="c4"></div>') + '</div>' +
    '<div class="grid g2" style="margin-top:16px">' + card('Hôtes les plus exposés', '', table([{h: 'Hôte', f: function(r){ return '<span class="mono">' + esc(r.ip) + '</span>'; }}, {h: 'Attaques émises', cls: 'right', f: function(r){ return n(r.attacks_out); }}, {h: 'Attaques reçues', cls: 'right', f: function(r){ return n(r.attacks_in); }}, {h: 'Risque', f: function(r){ return '<div class="bar" style="width:80px"><i style="width:' + Math.round(r.risk * 100) + '%"></i></div>'; }}], hosts, {max: '300px', empty: 'Aucun hôte suspect.'})) +
    card('Derniers incidents', '', table([{h: 'Gravité', f: function(r){ return NA.sevTag(r.severity); }}, {h: 'Type', f: function(r){ return esc(r.attack_type); }}, {h: 'Source → cible', f: function(r){ return '<span class="mono">' + esc(r.src) + ' → ' + esc(r.dst) + '</span>'; }}, {h: 'Vu', f: function(r){ return NA.time(r.last_seen); }}], inc.rows, {click: 1, max: '300px', empty: 'Aucun incident.'}), 'ci') + '</div>';
  var types = Object.keys(tl.by_type);
  C.area($('#c1'), {x0: tl.start, width: tl.width, series: [{name: 'flux', color: '#7aa2ff', values: tl.flows}, {name: 'attaques', color: '#ff4d6d', values: tl.attacks, fill: .7}], h: 240});
  var items = Object.keys(ty.types).map(function(k){ return {label: k, value: ty.types[k], color: TCOL[k] || '#999'}; }).sort(function(a, b){ return b.value - a.value; });
  C.donut($('#c2'), items);
  C.heat($('#c3'), hm.flows, hm.attacks, hm.days);
  var ds = {ok: ['stable', 'ok'], watch: ['à surveiller', 'warn'], drift: ['dérive', 'bad'], 'insufficient-data': ['en cours d\'apprentissage', 'mut']}[dr.status] || ['—', 'mut'];
  $('#c4').innerHTML = '<div class="row2"><span class="tag ' + ds[1] + '">' + ds[0] + '</span><span class="mut" style="font-size:.78rem">PSI ' + (dr.psi == null ? '—' : dr.psi.toFixed(3)) + ' · ' + (dr.hours || 0) + ' h observées</span></div><p class="mut" style="font-size:.78rem;margin-top:12px">Le PSI compare la distribution des scores du trafic bénin à celle de la validation. Au-delà de 0,25 le trafic a changé : recalibrez ou réentraînez.</p><div class="legend" style="margin-top:14px"><span>modèle ' + esc(mod.version) + '</span><span>seuil ' + (mod.threshold || 0).toFixed(3) + '</span></div>';
  $('#ci').onclick = function(e){ var tr = e.target.closest('tr.row'); if (tr) incidentDrawer(inc.rows[+tr.dataset.i].id); };
}

/* ---------- direct ---------- */
async function live(){
  view.innerHTML = head('Direct 24/7', 'Flux en continu : capteurs réels ou simulation d\'une semaine entière accélérée.', '<span class="pill sm"><span class="dot pulse" id="ldot"></span><span id="lstate">connexion…</span></span>') +
    '<div id="lk" class="grid g5"></div>' +
    '<div class="grid g21" style="margin-top:16px">' + card('Simulation de semaine', 'rejoue 7 jours de trafic (jour, nuit, week-end) avec des campagnes d\'attaques cachées', '<div class="gap" style="margin-bottom:12px"><label class="f" style="margin:0">vitesse</label><select id="sspeed"><option value="3600">1 h / seconde</option><option value="14400" selected>4 h / seconde</option><option value="43200">12 h / seconde</option></select><label class="f" style="margin:0">durée</label><select id="sdays"><option value="1">1 jour</option><option value="3">3 jours</option><option value="7" selected>7 jours</option></select><label class="gap" style="font-size:.78rem"><input type="checkbox" id="sgnn"> avec le GNN (plus lent)</label><span class="sp"></span><button class="pill accent" id="sgo">démarrer</button><button class="pill" id="sstop">arrêter</button></div><div class="bar"><i id="sbar" style="width:0"></i></div><div class="mut" style="font-size:.76rem;margin-top:8px" id="stxt"></div>', 'sim') +
    card('Alertes en direct', 'incidents au fil de l\'eau', '<div class="feed" id="feed"><div class="empty">En attente d\'événements…</div></div>') + '</div>' +
    '<div class="grid g2" style="margin-top:16px">' + card('Trafic des 6 dernières heures', '', '<div id="lt"></div>') + card('Graphe des hôtes (15 dernières minutes)', '', '<div id="lg"></div>') + '</div>' +
    '<div class="grid g2" style="margin-top:16px">' + card('Volume attendu par heure', 'appris en continu, séparément pour la semaine et le week-end : sert à repérer une nuit anormalement bruyante ou un capteur muet', '<div id="lb"></div>') + card('Données', 'repartir de zéro', '<p class="mut" style="font-size:.8rem;margin-bottom:12px">Efface les statistiques et incidents du direct (pas les analyses de fichiers).</p><button class="pill danger" id="lreset">effacer les données du direct</button>') + '</div>';
  var first = true, lastFeedId = 0;
  async function refresh(){
    var s = await api('/api/live/status'), sim = s.sim || {};
    $('#ldot').className = 'dot' + (sim.running || (Date.now() / 1000 - s.last_ingest_wall < 120) ? ' pulse' : ' off');
    $('#lstate').textContent = sim.running ? 'simulation en cours' : (s.last_ingest_wall && Date.now() / 1000 - s.last_ingest_wall < 120 ? 'capteur actif' : 'en attente');
    $('#lk').innerHTML = kpi('Flux', n(s.flows), 'jusqu\'à ' + (s.last_event_ts ? NA.time(s.last_event_ts) : '—')) + kpi('Attaques', n(s.attacks), '', 'hot') + kpi('Incidents ouverts', n(s.open_incidents), s.urgent_incidents + ' urgents', s.urgent_incidents ? 'bad' : '') + kpi('Capteurs en ligne', s.sensors_online + ' / ' + s.sensors, '') + kpi('Lot', n(s.last_batch_ms, 0) + ' ms', 'lots : ' + n(s.batches));
    $('#sbar').style.width = Math.round(100 * (sim.progress || 0)) + '%';
    $('#stxt').textContent = sim.error ? 'Erreur : ' + sim.error : sim.running ? (sim.sim_time ? 'Temps simulé : ' + NA.time(sim.sim_time) + ' UTC · ' : '') + n(sim.flows_sent) + ' / ' + n(sim.total) + ' flux · ' + (sim.stage || '') : sim.stage ? sim.stage : 'prête';
    $('#sgo').disabled = !!sim.running; $('#sstop').disabled = !sim.running;
    var tl = await api('/api/live/timeline?hours=6&buckets=72');
    C.area($('#lt'), {x0: tl.start, width: tl.width, series: [{name: 'flux', color: '#7aa2ff', values: tl.flows}, {name: 'attaques', color: '#ff4d6d', values: tl.attacks, fill: .7}], h: 220, fmtX: NA.time});
    if (first || Math.random() < .25) { C.graph($('#lg'), await api('/api/live/graph'), {h: 340}); }
    if (first) { var b = await api('/api/live/baseline'); C.area($('#lb'), {x0: 0, width: 1, fmtX: function(i){ return i + ' h'; }, h: 200, series: [{name: 'semaine : flux/h moyens', color: '#ff7a3d', values: b.slice(0, 24).map(function(x){ return x.mean; })}, {name: 'week-end : flux/h moyens', color: '#7aa2ff', values: b.slice(24).map(function(x){ return x.mean; })}]}); }
    first = false;
  }
  await refresh(); every(2500, refresh);
  $('#sgo').onclick = async function(){ try { await api('/api/sim/start', {method: 'POST', body: {speed: +$('#sspeed').value, days: +$('#sdays').value, gnn: $('#sgnn').checked}}); NA.toast('Simulation démarrée'); refresh(); } catch(e) { NA.toast(e.message, true); } };
  $('#sstop').onclick = async function(){ await api('/api/sim/stop', {method: 'POST'}); NA.toast('Arrêt demandé'); };
  $('#lreset').onclick = async function(){ if (!confirm('Effacer toutes les données du direct ?')) return; try { await api('/api/live/data', {method: 'DELETE'}); NA.toast('Données effacées'); route(); } catch(e) { NA.toast(e.message, true); } };
  var feed = $('#feed'), cnt = 0;
  es = new EventSource('/api/live/stream?token=' + encodeURIComponent(NA.token));
  function push(html){ if (!cnt) feed.innerHTML = ''; cnt++; feed.insertAdjacentHTML('afterbegin', '<div class="it">' + html + '</div>'); while (feed.children.length > 60) feed.lastChild.remove(); }
  es.addEventListener('incident', function(e){ var d = JSON.parse(e.data); push('<span class="t">' + NA.clock(d.ts) + '</span><div>' + NA.sevTag(d.severity) + ' <b>' + esc(d.attack_type) + '</b><div class="mut">' + esc(d.src) + ' → ' + esc(d.dst) + ' · ' + n(d.n_flows) + ' flux</div></div>'); });
  es.addEventListener('escalation', function(e){ var d = JSON.parse(e.data); push('<span class="t">↑</span><div>incident #' + d.id + ' escaladé : ' + NA.sevTag(d.severity) + ' ' + esc(d.attack_type) + '</div>'); });
}

/* ---------- analyser ---------- */
async function scanHome(){
  var d = await Promise.all([api('/api/scans'), api('/api/samples')]), scans = d[0], samples = d[1];
  view.innerHTML = head('Analyser un fichier', 'Déposez une capture ou des flux : NetAegis reconstruit les flux, détecte, regroupe en incidents et explique.') +
    '<div class="drop" id="drop"><h3>Déposez un fichier ici</h3><p>.pcap · .pcapng · .csv (CICFlowMeter) · .parquet · .json — ou cliquez pour parcourir</p><input type="file" id="file" hidden accept=".pcap,.pcapng,.cap,.csv,.parquet,.json,.jsonl"><div class="gap" style="justify-content:center;margin-top:18px"><label class="gap" style="font-size:.78rem"><input type="checkbox" id="ugnn" checked> utiliser aussi le GNN</label></div><div id="upst" style="margin-top:10px"></div></div>' +
    '<h3 style="font-weight:400;margin:30px 0 12px">Ou essayez avec un exemple</h3><div class="grid g3">' + samples.map(function(s){ return '<div class="card"><h3>' + esc(s.name) + '</h3><div class="sub">' + esc(s.description) + '</div><button class="pill ghost sm" data-s="' + esc(s.file) + '">analyser cet exemple</button></div>'; }).join('') + '</div>' +
    '<h3 style="font-weight:400;margin:30px 0 12px">Analyses précédentes</h3><div class="card pad0" id="hist"></div>';
  function renderHist(list){ $('#hist').innerHTML = table([{h: 'Nom', f: function(r){ return esc(r.name); }}, {h: 'Type', f: function(r){ return '<span class="tag mut">' + esc(r.kind) + '</span>'; }}, {h: 'État', f: function(r){ return r.status === 'done' ? '<span class="tag ok">terminée</span>' : r.status === 'failed' ? '<span class="tag bad">échec</span>' : '<span class="tag warn">' + Math.round(r.progress * 100) + ' % · ' + esc(r.stage) + '</span>'; }}, {h: 'Flux', cls: 'right', f: function(r){ return n(r.n_flows); }}, {h: 'Attaques', cls: 'right', f: function(r){ return n(r.n_attacks); }}, {h: 'Incidents', cls: 'right', f: function(r){ return r.incidents || 0; }}, {h: 'Date', f: function(r){ return NA.full(r.created); }}, {h: '', f: function(r){ return '<button class="pill sm danger" data-del="' + r.id + '">supprimer</button>'; }}], list, {click: 1, empty: 'Aucune analyse pour l\'instant.'}); }
  renderHist(scans);
  $('#hist').onclick = async function(e){ var del = e.target.closest('[data-del]'); if (del) { e.stopPropagation(); if (!confirm('Supprimer cette analyse ?')) return; try { await api('/api/scans/' + del.dataset.del, {method: 'DELETE'}); route(); } catch(er) { NA.toast(er.message, true); } return; } var tr = e.target.closest('tr.row'); if (tr) location.hash = '#/scan/' + scans[+tr.dataset.i].id; };
  every(3000, async function(){ if (!scans.some(function(s){ return s.status === 'queued' || s.status === 'running'; })) return; scans = await api('/api/scans'); renderHist(scans); });
  var drop = $('#drop'), file = $('#file');
  async function send(f){
    $('#upst').innerHTML = '<span class="spin"></span> envoi de ' + esc(f.name) + ' (' + (f.size / 1048576).toFixed(1) + ' Mo)…';
    var fd = new FormData(); fd.append('file', f); fd.append('use_gnn', $('#ugnn').checked ? 'true' : 'false');
    try { var r = await api('/api/scans', {method: 'POST', body: fd}); location.hash = '#/scan/' + r.id; } catch(e) { $('#upst').innerHTML = '<span class="tag bad">' + esc(e.message) + '</span>'; }
  }
  drop.onclick = function(e){ if (e.target.closest('label,input')) return; file.click(); }; file.onchange = function(){ if (file.files[0]) send(file.files[0]); };
  drop.ondragover = function(e){ e.preventDefault(); drop.classList.add('over'); }; drop.ondragleave = function(){ drop.classList.remove('over'); };
  drop.ondrop = function(e){ e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) send(e.dataTransfer.files[0]); };
  $$('[data-s]').forEach(function(b){ b.onclick = async function(){ b.disabled = true; try { var r = await api('/api/samples/' + encodeURIComponent(b.dataset.s) + '/scan', {method: 'POST'}); location.hash = '#/scan/' + r.id; } catch(e) { NA.toast(e.message, true); b.disabled = false; } }; });
}

async function scanDetail(sid){
  var sc = await api('/api/scans/' + sid);
  if (sc.status !== 'done') {
    view.innerHTML = head(esc(sc.name), 'Analyse en cours…') + '<div class="card"><div class="bar"><i id="pb" style="width:' + Math.round(sc.progress * 100) + '%"></i></div><p class="mut" id="pt" style="margin-top:12px">' + esc(sc.stage) + '</p></div>';
    if (sc.status === 'failed') { view.innerHTML = head(esc(sc.name), '') + '<div class="note bad">Échec de l\'analyse : ' + esc(sc.error) + '</div><a class="pill" href="#/scan">retour</a>'; return; }
    var id = setInterval(async function(){ try { var s = await api('/api/scans/' + sid); if (s.status === 'done' || s.status === 'failed') { clearInterval(id); route(); } else { var pb = $('#pb'); if (pb) { pb.style.width = Math.round(s.progress * 100) + '%'; $('#pt').textContent = s.stage; } } } catch(e) {} }, 1200); timers.push(id); return;
  }
  var sm = sc.summary, incs = await api('/api/scans/' + sid + '/incidents'), tm = sm.timings || {};
  var types = Object.keys(sm.by_type).sort(function(a, b){ return sm.by_type[b] - sm.by_type[a]; });
  view.innerHTML = head(esc(sc.name), '<span class="tag mut">' + esc(sc.kind) + '</span> ' + NA.full(sm.start) + ' → ' + NA.full(sm.end) + ' · modèle ' + esc(tm.model) + ' · profil ' + esc(tm.profile) + (tm.gnn ? ' · GNN actif' : ''),
      '<a class="pill" href="#/scan">← analyses</a><button class="pill" data-dl="pdf">rapport PDF</button><button class="pill" data-dl="csv">alertes CSV</button><button class="pill" data-dl="json">JSON</button>') +
    '<div class="grid g5">' + kpi('Flux analysés', n(sm.n_flows), 'lecture ' + tm.read_s + ' s · détection ' + tm.detect_s + ' s') + kpi('Flux suspects', n(sm.n_attacks), NA.pct(sm.attack_rate, 2), sm.n_attacks ? 'hot' : 'ok') + kpi('Incidents', n(sm.incidents), Object.keys(sm.incidents_by_severity || {}).map(function(k){ return sm.incidents_by_severity[k] + ' ' + k; }).join(' · ') || 'aucun', sm.incidents ? 'bad' : 'ok') + kpi('Vitesse', n(tm.flows_per_s), 'flux / seconde') + kpi('Types d\'attaque', types.length, types.slice(0, 3).map(esc).join(', ') || '—') + '</div>' +
    (sm.n_attacks === 0 ? '<div class="note" style="margin-top:16px">✓ Aucune attaque détectée dans ce fichier.</div>' : '') +
    '<div class="grid g21" style="margin-top:16px">' + card('Chronologie', 'flux et attaques dans le temps', '<div id="s1"></div>') + card('Attaques par type', '', '<div id="s2"></div>') + '</div>' +
    '<div class="grid g12" style="margin-top:16px">' + card('Incidents', 'campagnes regroupées', '<div id="s3" style="max-height:440px;overflow:auto"></div>') + card('Graphe des hôtes', 'qui parle à qui, et d\'où viennent les flux suspects', '<div id="s4"></div>') + '</div>' +
    (sm.ground_truth ? '<div id="gt" style="margin-top:16px"></div>' : '') +
    '<div class="grid g3" style="margin-top:16px">' + card('Sources les plus actives', '', '<div id="b1"></div>') + card('Cibles les plus touchées', '', '<div id="b2"></div>') + card('Ports visés', '', '<div id="b3"></div>') + '</div>' +
    '<div class="card pad0" style="margin-top:16px"><div style="padding:18px 22px" class="hd"><div><h3>Flux</h3><div class="sub" style="margin:0">cliquez une ligne pour l\'explication de la décision</div></div><div class="gap"><input type="search" id="fq" placeholder="IP ou port"><select id="ft"><option value="">tous les types</option>' + types.map(function(t){ return '<option>' + esc(t) + '</option>'; }).join('') + '</select><div class="seg" id="fa"><button data-v="1" class="on">suspects</button><button data-v="0">tous</button></div></div></div><div id="ftab"></div><div class="row2" style="padding:12px 22px"><button class="pill sm" id="fp">←</button><span class="mut" id="fi" style="font-size:.76rem"></span><button class="pill sm" id="fn">→</button></div></div>';
  $$('[data-dl]').forEach(function(b){ b.onclick = function(){ NA.download('/api/scans/' + sid + '/report.' + b.dataset.dl, 'netaegis-' + sid + (b.dataset.dl === 'csv' ? '-alertes.csv' : '.' + b.dataset.dl)).catch(function(e){ NA.toast(e.message, true); }); }; });
  var tlm = sm.timeline; C.area($('#s1'), {x0: tlm.start, width: tlm.width, series: [{name: 'flux', color: '#7aa2ff', values: tlm.flows}, {name: 'attaques', color: '#ff4d6d', values: tlm.attacks, fill: .7}], h: 230, fmtX: function(t){ return NA.clock(t).slice(0, 5); }});
  C.donut($('#s2'), types.map(function(t){ return {label: t, value: sm.by_type[t], color: TCOL[t] || '#999'}; }));
  $('#s3').innerHTML = incs.length ? incs.map(function(i){ return '<div class="row2" style="padding:11px 4px;border-bottom:1px solid rgba(255,255,255,.06);cursor:pointer" data-inc="' + i.id + '">' + NA.sevTag(i.severity) + '<div class="sp"><b style="font-weight:400">' + esc(i.attack_type) + '</b><div class="mut mono" style="font-size:.7rem">' + esc(i.src) + ' → ' + esc(i.dst) + '</div></div><span class="mut" style="font-size:.74rem">' + n(i.n_flows) + ' flux</span></div>'; }).join('') : '<div class="empty">Aucun incident.</div>';
  $('#s3').onclick = function(e){ var r = e.target.closest('[data-inc]'); if (r) incidentDrawer(+r.dataset.inc); };
  C.graph($('#s4'), sm.graph, {h: 400});
  C.bars($('#b1'), sm.top_attackers.map(function(x){ return {label: x[0], value: x[1], color: '#ff4d6d'}; })); C.bars($('#b2'), sm.top_victims.map(function(x){ return {label: x[0], value: x[1], color: '#ffc857'}; })); C.bars($('#b3'), sm.top_ports.map(function(x){ return {label: 'port ' + x[0], value: x[1], color: '#7aa2ff'}; }));
  if (sm.ground_truth) { var g = sm.ground_truth; $('#gt').innerHTML = card('Vérité terrain', 'ce fichier contient des labels : comparaison avec la détection', '<div class="grid g4">' + kpi('Rappel', NA.pct(g.recall), g.tp + ' attaques trouvées, ' + g.fn + ' manquées', g.recall > .9 ? 'ok' : '') + kpi('Précision', NA.pct(g.precision), g.fp + ' fausses alarmes') + kpi('Taux de fausses alarmes', NA.pct(g.fpr, 2), g.tn + ' flux bénins corrects') + '<div>' + '<div class="mut" style="font-size:.72rem;margin-bottom:6px">Rappel par classe</div><div id="gtb"></div></div></div>'); C.bars($('#gtb'), Object.keys(g.per_class).map(function(k){ return {label: k, value: g.per_class[k].recall, color: g.per_class[k].recall > .9 ? '#3ddc97' : '#ffc857', text: NA.pct(g.per_class[k].recall, 0) + ' · n=' + n(g.per_class[k].n)}; })); }
  var st = {page: 1, attack: true, q: '', type: '', total: 0, rows: []};
  async function loadFlows(){
    var r = await api('/api/scans/' + sid + '/flows?page=' + st.page + '&size=25&attack_only=' + st.attack + '&q=' + encodeURIComponent(st.q) + '&type=' + encodeURIComponent(st.type));
    st.total = r.total; st.rows = r.rows;
    $('#ftab').innerHTML = table([{h: 'Heure', f: function(x){ return NA.clock(x.ts_end); }}, {h: 'Source', f: function(x){ return '<span class="mono">' + esc(x.src_ip) + ':' + x.src_port + '</span>'; }}, {h: 'Destination', f: function(x){ return '<span class="mono">' + esc(x.dst_ip) + ':' + x.dst_port + '</span>'; }}, {h: 'Paquets', cls: 'right', f: function(x){ return n(x['Total Fwd Packets'] + x['Total Backward Packets']); }}, {h: 'Score', cls: 'right', f: function(x){ return x.score.toFixed(3); }}, {h: 'Verdict', f: function(x){ return x.is_attack ? NA.sevTag(x.severity) + ' ' + esc(x.attack_type) : '<span class="mut">bénin</span>'; }}], r.rows, {click: 1, max: '420px', empty: 'Aucun flux ne correspond.'});
    $('#fi').textContent = n(st.total) + ' flux · page ' + st.page + ' / ' + Math.max(1, Math.ceil(st.total / 25));
    $('#fp').disabled = st.page <= 1; $('#fn').disabled = st.page >= Math.ceil(st.total / 25);
  }
  $('#ftab').onclick = async function(e){ var tr = e.target.closest('tr.row'); if (!tr) return; var f = st.rows[+tr.dataset.i]; try { flowDrawer(sid, f, await api('/api/scans/' + sid + '/flows/' + encodeURIComponent(f.flow_id) + '/explain')); } catch(er) { NA.toast(er.message, true); } };
  $('#fp').onclick = function(){ st.page--; loadFlows(); }; $('#fn').onclick = function(){ st.page++; loadFlows(); };
  var deb; $('#fq').oninput = function(){ clearTimeout(deb); deb = setTimeout(function(){ st.q = $('#fq').value; st.page = 1; loadFlows(); }, 300); };
  $('#ft').onchange = function(){ st.type = $('#ft').value; st.page = 1; loadFlows(); };
  $$('#fa button').forEach(function(b){ b.onclick = function(){ $$('#fa button').forEach(function(x){ x.classList.remove('on'); }); b.classList.add('on'); st.attack = b.dataset.v === '1'; st.page = 1; loadFlows(); }; });
  if (!sm.n_attacks) { st.attack = false; $$('#fa button').forEach(function(b){ b.classList.toggle('on', b.dataset.v === '0'); }); }
  loadFlows();
}

function contribBars(list){
  var mx = Math.max.apply(null, list.map(function(x){ return Math.abs(x.contribution); }).concat([1e-6]));
  return list.map(function(x){ var w = Math.abs(x.contribution) / mx * 100, bad = x.contribution > 0; return '<div class="hb"><span class="n" title="' + esc(x.feature) + '">' + esc(x.feature) + '</span><span class="b"><i style="left:0;width:' + w + '%;background:' + (bad ? '#ff4d6d' : '#5b6cff') + '"></i></span><span class="x">' + (bad ? '+' : '') + x.contribution.toFixed(2) + '</span></div><div class="mut" style="font-size:.68rem;margin:-2px 0 6px 0">valeur ' + n(x.value, 2) + ' · ' + esc(x.vs_benign) + '</div>'; }).join('');
}
function flowDrawer(sid, f, ex){
  openDrawer('<h2>' + (ex.attack_type && ex.attack_type !== 'BENIGN' && f.is_attack ? esc(ex.attack_type) : 'Flux ' + (f.is_attack ? 'suspect' : 'bénin')) + '</h2><dl class="kv"><dt>Source</dt><dd class="mono">' + esc(ex.src) + '</dd><dt>Destination</dt><dd class="mono">' + esc(ex.dst) + ':' + ex.dst_port + '</dd><dt>Score final</dt><dd>' + ex.score.toFixed(4) + '</dd><dt>XGBoost</dt><dd>' + ex.p_xgb.toFixed(4) + '</dd><dt>E-GraphSAGE</dt><dd>' + (ex.p_gnn == null ? '<span class="mut">non utilisé</span>' : ex.p_gnn.toFixed(4)) + '</dd><dt>Heure</dt><dd>' + NA.full(f.ts_end) + '</dd></dl>' +
    '<h4>Pourquoi cette décision</h4><p class="mut" style="font-size:.76rem;margin-bottom:10px">Contribution de chaque feature au score XGBoost (valeurs de Shapley exactes). <span style="color:#ff8fa3">Rouge</span> : pousse vers « attaque » ; <span style="color:#9aa4ff">bleu</span> : vers « bénin ».</p>' + contribBars(ex.explain) +
    '<h4>Features globalement les plus importantes</h4>' + ex.global_importance.map(function(g){ return '<div class="hb"><span class="n">' + esc(g.feature) + '</span><span class="b"><i style="left:0;width:' + Math.min(100, g.importance * 400) + '%;background:#7aa2ff"></i></span><span class="x">' + (g.importance * 100).toFixed(1) + ' %</span></div>'; }).join(''));
}

/* ---------- incidents ---------- */
function incidentDrawer(id){
  api('/api/incidents/' + id).then(function(i){
    var d = i.detail || {}, s0 = (d.samples || [])[0];
    openDrawer('<div class="gap" style="margin-top:8px">' + NA.sevTag(i.severity) + ' ' + NA.statusTag(i.status) + '</div><h2>' + esc(i.attack_type) + ' <span class="mut" style="font-size:.9rem">#' + i.id + '</span></h2>' +
      '<dl class="kv"><dt>Source</dt><dd class="mono">' + esc(i.src) + '</dd><dt>Cible</dt><dd class="mono">' + esc(i.dst) + '</dd><dt>Début</dt><dd>' + NA.full(i.first_seen) + '</dd><dt>Fin</dt><dd>' + NA.full(i.last_seen) + ' (' + NA.dur(i.last_seen - i.first_seen) + ')</dd><dt>Flux</dt><dd>' + n(i.n_flows) + '</dd><dt>Score max</dt><dd>' + i.max_score.toFixed(3) + '</dd><dt>Détecté par</dt><dd>' + esc(i.method || '—') + '</dd><dt>Ports</dt><dd class="mono">' + esc((i.ports || []).join(', ') || '—') + '</dd></dl>' +
      ((d.top_sources || []).length ? '<h4>Sources</h4><div id="ds"></div><h4>Cibles</h4><div id="dt"></div>' : '') +
      (s0 && s0.explain ? '<h4>Pourquoi : flux le plus suspect</h4>' + contribBars(s0.explain) : '') +
      '<h4>Traitement</h4><div class="gap" style="margin-bottom:10px">' + ['ack:prendre en compte', 'resolved:résolu', 'false_positive:faux positif', 'new:rouvrir'].map(function(x){ var p = x.split(':'); return '<button class="pill sm' + (i.status === p[0] ? ' white' : '') + '" data-st="' + p[0] + '">' + p[1] + '</button>'; }).join('') + '</div><textarea id="inote" rows="3" placeholder="Note d\'analyste…">' + esc(i.note || '') + '</textarea><button class="pill sm" id="isave" style="margin-top:8px">enregistrer la note</button>');
    if ((d.top_sources || []).length) { C.bars($('#ds'), d.top_sources.map(function(x){ return {label: x[0], value: x[1], color: '#ff4d6d'}; })); C.bars($('#dt'), d.top_targets.map(function(x){ return {label: x[0], value: x[1], color: '#ffc857'}; })); }
    var patch = async function(body){ try { await api('/api/incidents/' + id, {method: 'PATCH', body: body}); NA.toast('Enregistré'); incidentDrawer(id); if (location.hash.indexOf('incidents') > 0) route(); } catch(e) { NA.toast(e.message, true); } };
    $$('[data-st]', $('#drawer')).forEach(function(b){ b.onclick = function(){ patch({status: b.dataset.st}); }; }); $('#isave').onclick = function(){ patch({note: $('#inote').value}); };
  }).catch(function(e){ NA.toast(e.message, true); });
}
async function incidents(){
  var stats = await api('/api/incidents/stats'), q = {status: 'new,ack', severity: '', type: '', q: '', offset: 0}, rows = [], total = 0, sel = {};
  view.innerHTML = head('Incidents', 'Les campagnes détectées en direct, à traiter par priorité.') +
    '<div class="grid g4">' + kpi('Total', n(stats.total), '') + kpi('Nouveaux', n(stats.by_status['new'] || 0), '', 'hot') + kpi('Critiques + élevés', n((stats.by_severity.critical || 0) + (stats.by_severity.high || 0)), '', 'bad') + kpi('Faux positifs', n(stats.by_status.false_positive || 0), 'marqués par les analystes') + '</div>' +
    '<div class="card pad0" style="margin-top:16px"><div class="hd" style="padding:16px 20px"><div class="gap"><div class="seg" id="qs"><button data-v="new,ack" class="on">ouverts</button><button data-v="resolved,false_positive">clos</button><button data-v="">tous</button></div><select id="qsev"><option value="">toutes gravités</option><option value="critical">critique</option><option value="high">élevée</option><option value="medium">moyenne</option><option value="low">faible</option></select><select id="qty"><option value="">tous types</option>' + Object.keys(stats.by_type).map(function(t){ return '<option>' + esc(t) + '</option>'; }).join('') + '</select><input type="search" id="qq" placeholder="IP"></div><div class="gap"><button class="pill sm" id="bk" disabled>accuser réception (sélection)</button><button class="pill sm" id="bf" disabled>faux positif (sélection)</button></div></div><div id="qt"></div><div class="row2" style="padding:12px 20px"><button class="pill sm" id="qp">←</button><span class="mut" id="qi" style="font-size:.76rem"></span><button class="pill sm" id="qn">→</button></div></div>';
  async function load(){
    var r = await api('/api/incidents?limit=25&offset=' + q.offset + '&status=' + q.status + '&severity=' + q.severity + '&type=' + encodeURIComponent(q.type) + '&q=' + encodeURIComponent(q.q)); rows = r.rows; total = r.total; sel = {};
    $('#qt').innerHTML = table([{h: '', f: function(x){ return '<input type="checkbox" data-sel="' + x.id + '">'; }}, {h: 'Gravité', f: function(x){ return NA.sevTag(x.severity); }}, {h: 'Type', f: function(x){ return esc(x.attack_type); }}, {h: 'Source → cible', f: function(x){ return '<span class="mono">' + esc(x.src) + ' → ' + esc(x.dst) + '</span>'; }}, {h: 'Flux', cls: 'right', f: function(x){ return n(x.n_flows); }}, {h: 'Dernier vu', f: function(x){ return NA.time(x.last_seen); }}, {h: 'Statut', f: function(x){ return NA.statusTag(x.status); }}], rows, {click: 1, max: '560px', empty: 'Aucun incident : tout est calme.'});
    $('#qi').textContent = n(total) + ' incidents · ' + (q.offset / 25 + 1 | 0) + ' / ' + Math.max(1, Math.ceil(total / 25)); $('#qp').disabled = q.offset <= 0; $('#qn').disabled = q.offset + 25 >= total; bulkBtns();
  }
  function bulkBtns(){ var k = Object.keys(sel).length; $('#bk').disabled = $('#bf').disabled = !k; }
  $('#qt').onclick = function(e){ var cb = e.target.closest('[data-sel]'); if (cb) { e.stopPropagation(); cb.checked ? sel[cb.dataset.sel] = 1 : delete sel[cb.dataset.sel]; return bulkBtns(); } var tr = e.target.closest('tr.row'); if (tr) incidentDrawer(rows[+tr.dataset.i].id); };
  async function bulk(status){ try { await api('/api/incidents/bulk', {method: 'POST', body: {ids: Object.keys(sel).map(Number), status: status}}); NA.toast('Mis à jour'); load(); } catch(e) { NA.toast(e.message, true); } }
  $('#bk').onclick = function(){ bulk('ack'); }; $('#bf').onclick = function(){ bulk('false_positive'); };
  $$('#qs button').forEach(function(b){ b.onclick = function(){ $$('#qs button').forEach(function(x){ x.classList.remove('on'); }); b.classList.add('on'); q.status = b.dataset.v; q.offset = 0; load(); }; });
  $('#qsev').onchange = function(){ q.severity = this.value; q.offset = 0; load(); }; $('#qty').onchange = function(){ q.type = this.value; q.offset = 0; load(); };
  var deb; $('#qq').oninput = function(){ clearTimeout(deb); var v = this.value; deb = setTimeout(function(){ q.q = v; q.offset = 0; load(); }, 300); };
  $('#qp').onclick = function(){ q.offset -= 25; load(); }; $('#qn').onclick = function(){ q.offset += 25; load(); };
  await load(); every(8000, async function(){ if (!Object.keys(sel).length && !$('#drawer').classList.contains('open')) await load(); });
}

/* ---------- modèles ---------- */
async function models(){
  var m = await api('/api/model');
  if (!m.loaded) return view.innerHTML = head('Modèles', '') + '<div class="note bad">' + esc(m.message) + '</div>';
  var t = m.metrics.test || {}, off = m.metrics.office_only_baseline, ops = m.operating_points || {}, bp = m.metrics.test_by_profile || {}, dr = m.drift || {}, cal = m.calibration;
  view.innerHTML = head('Modèles', 'Trois détecteurs complémentaires : XGBoost (flux), E-GraphSAGE (voisinage) et détection d\'anomalies (inconnu).') +
    (m.is_demo ? '<div class="note warn">⚠ <div><b>Modèle de démonstration.</b> Entraîné sur « ' + esc(m.trained_on) + ' ». Les scores ci-dessous sont mesurés sur du trafic simulé : ils ne prédisent pas les performances sur votre réseau. Entraînez sur CIC-IDS2017 puis calibrez sur votre trafic.</div></div>' : '') +
    '<div class="grid g5">' + kpi('PR-AUC (test)', (t.pr_auc || 0).toFixed(4), 'jeu de test chronologique') + kpi('Rappel', NA.pct(t.recall), 'attaques retrouvées', 'ok') + kpi('Fausses alarmes', NA.pct(t.fpr, 2), 'sur le trafic bénin') + kpi('F1', (t.f1 || 0).toFixed(3), 'précision ' + NA.pct(t.precision)) + kpi('Version', esc(m.version), 'créé ' + NA.full(new Date(m.created).getTime() / 1000)) + '</div>' +
    '<div class="grid g2" style="margin-top:16px">' + card('Profil de sensibilité', 'compromis entre alertes manquées et fausses alarmes', '<div class="seg" id="prof">' + m.profiles.map(function(p){ return '<button data-p="' + p + '"' + (p === m.profile ? ' class="on"' : '') + '>' + {strict: 'strict', balanced: 'équilibré', sensitive: 'sensible'}[p] + '</button>'; }).join('') + '</div><div style="margin-top:16px">' + table([{h: 'Profil', f: function(r){ return r[0]; }}, {h: 'Rappel', cls: 'right', f: function(r){ return NA.pct(r[1].recall); }}, {h: 'Fausses alarmes', cls: 'right', f: function(r){ return NA.pct(r[1].fpr, 2); }}, {h: 'Précision', cls: 'right', f: function(r){ return NA.pct(r[1].precision); }}], Object.keys(bp).map(function(k){ return [k, bp[k]]; }), {empty: ''}) + '</div><p class="mut" style="font-size:.74rem;margin-top:10px">Seuil actuel : ' + m.threshold.toFixed(4) + (cal ? ' (recalibré sur ' + n(cal.n_flows) + ' flux de votre réseau)' : ' (appris sur la validation)') + '</p>') +
    card('Jour et nuit', 'les jeux publics ne couvrent que les heures de bureau ; la simulation couvre 24 h/24', '<div class="grid g2"><div><div class="mut" style="font-size:.72rem">Fausses alarmes, heures de bureau</div><div style="font-size:1.8rem;font-weight:300">' + NA.pct(t.fpr_office, 2) + '</div></div><div><div class="mut" style="font-size:.72rem">Fausses alarmes, nuit et week-end</div><div style="font-size:1.8rem;font-weight:300">' + NA.pct(t.fpr_offhours, 2) + '</div></div></div>' + (off ? '<p class="mut" style="font-size:.76rem;margin-top:14px">Les fausses alarmes sont plus fréquentes la nuit : le trafic y est rare, donc chaque flux atypique pèse davantage. À titre de comparaison, un modèle entraîné <i>uniquement</i> sur les heures de bureau donne ' + NA.pct(off.fpr_offhours, 2) + ' la nuit et ' + NA.pct(off.fpr_office, 2) + ' en journée. Sur du trafic simulé cela ne tranche rien : seule une calibration sur <b>vos</b> nuits réelles règle la question.</p>' : '')) + '</div>' +
    '<div class="grid g2" style="margin-top:16px">' + card('Rappel par type d\'attaque', 'jeu de test', '<div id="mc"></div>') + card('Features les plus importantes', 'gain XGBoost', '<div id="mi"></div>') + '</div>' +
    '<div class="grid g3" style="margin-top:16px">' + card('Dérive', '', '<div class="row2"><span class="tag ' + ({ok: 'ok', watch: 'warn', drift: 'bad'}[dr.status] || 'mut') + '">' + esc(dr.status || '—') + '</span><span class="mut" style="font-size:.78rem">PSI ' + (dr.psi == null ? '—' : dr.psi.toFixed(3)) + '</span></div><p class="mut" style="font-size:.76rem;margin-top:10px">Un PSI supérieur à 0,25 indique que le trafic a changé par rapport à l\'entraînement.</p>') +
    card('Calibrer sur votre trafic', 'recommandé avant la mise en production', '<p class="mut" style="font-size:.78rem;margin-bottom:10px">Déposez un CSV de trafic <b>normal</b> de votre réseau (idéalement une semaine entière). Les seuils sont recalculés pour votre taux de fausses alarmes cible.</p><input type="file" id="calf" accept=".csv,.parquet,.pcap,.pcapng" style="font-size:.74rem;width:100%"><div class="gap" style="margin-top:10px"><button class="pill sm accent" id="calgo">calibrer</button>' + (cal ? '<button class="pill sm danger" id="calclr">retirer la calibration</button>' : '') + '</div>') +
    card('Liste d\'exceptions', 'hôtes ou services légitimes à ne pas alerter (scanner de vulnérabilités, supervision…)', '<textarea id="allow" rows="5" placeholder=\'[{"src":"10.0.0.5","note":"scanner Nessus"}]\'>' + esc(JSON.stringify(m.allowlist || [], null, 1)) + '</textarea><button class="pill sm" id="allowsave" style="margin-top:8px">enregistrer</button>') + '</div>' +
    (m.notes && m.notes.length ? card('Notes d\'entraînement', '', '<ul style="padding-left:18px;font-size:.8rem;color:#c9c9d2">' + [].concat(m.notes).map(function(x){ return '<li>' + esc(x) + '</li>'; }).join('') + '</ul>') : '');
  var pc = t.per_class || {}; C.bars($('#mc'), Object.keys(pc).map(function(k){ return {label: k, value: pc[k].recall, color: TCOL[k] || '#999', text: NA.pct(pc[k].recall, 1) + ' · n=' + n(pc[k].n)}; }));
  api('/api/scans').catch(function(){}); var imp = m.metrics.importance || []; C.bars($('#mi'), (Array.isArray(imp) ? imp : []).slice(0, 10).map(function(x){ return {label: x.feature, value: x.importance, color: '#7aa2ff', text: (x.importance * 100).toFixed(1) + ' %'}; }));
  $$('#prof button').forEach(function(b){ b.onclick = async function(){ try { await api('/api/model/profile', {method: 'POST', body: {profile: b.dataset.p}}); NA.toast('Profil : ' + b.textContent); route(); } catch(e) { NA.toast(e.message, true); } }; });
  $('#calgo').onclick = async function(){ var f = $('#calf').files[0]; if (!f) return NA.toast('Choisissez un fichier', true); var fd = new FormData(); fd.append('file', f); $('#calgo').disabled = true; try { var r = await api('/api/model/calibrate', {method: 'POST', body: fd}); NA.toast('Calibré sur ' + n(r.n_flows) + ' flux'); route(); } catch(e) { NA.toast(e.message, true); $('#calgo').disabled = false; } };
  if ($('#calclr')) $('#calclr').onclick = async function(){ await api('/api/model/calibrate', {method: 'DELETE'}); NA.toast('Calibration retirée'); route(); };
  $('#allowsave').onclick = async function(){ try { await api('/api/allowlist', {method: 'PUT', body: JSON.parse($('#allow').value || '[]')}); NA.toast('Exceptions enregistrées'); } catch(e) { NA.toast('JSON invalide ou droits insuffisants : ' + e.message, true); } };
}

/* ---------- capteurs & API ---------- */
async function connect(){
  var sens = await api('/api/sensors'), origin = location.origin;
  view.innerHTML = head('Capteurs & API', 'Branchez vos sondes (Zeek, CICFlowMeter, agent maison) et automatisez la détection.') +
    '<div class="grid g21">' + card('Capteurs', 'un capteur = une clé d\'API ; il est surveillé : alerte s\'il se tait plus de 10 minutes', table([{h: 'Nom', f: function(r){ return esc(r.name); }}, {h: 'Clé', f: function(r){ return '<span class="mono">' + esc(r.prefix) + '…</span>'; }}, {h: 'État', f: function(r){ return r.online ? '<span class="tag ok">en ligne</span>' : '<span class="tag mut">silencieux</span>'; }}, {h: 'Flux reçus', cls: 'right', f: function(r){ return n(r.flows_total); }}, {h: 'Dernier signe', f: function(r){ return r.last_seen ? NA.full(r.last_seen) : '—'; }}, {h: '', f: function(r){ return '<button class="pill sm danger" data-d="' + r.id + '">retirer</button>'; }}], sens, {empty: 'Aucun capteur enregistré.'}), 'st') +
    card('Nouveau capteur', '', '<label class="f">Nom</label><input type="text" id="sn" placeholder="ex. sonde-siege" style="width:100%"><button class="pill accent" id="sadd" style="margin-top:12px">créer la clé</button><div id="skey" style="margin-top:14px"></div>') + '</div>' +
    '<div class="grid g2" style="margin-top:16px">' + card('Envoyer des flux (capteur)', 'POST /api/ingest — jusqu\'à 20 000 flux par lot', '<pre>curl -X POST ' + esc(origin) + '/api/ingest \\\n  -H "X-API-Key: VOTRE_CLE" \\\n  -H "Content-Type: application/json" \\\n  -d \'{"flows":[{"src_ip":"10.0.0.8","dst_ip":"10.0.0.2",\n       "src_port":51514,"dst_port":22,"ts_end":1768100000,\n       "Protocol":6,"Flow Duration":120000, ...}]}\'</pre><p class="mut" style="font-size:.76rem;margin-top:10px">Les features absentes sont mises à zéro (au plus 30 manquantes acceptées). Les lots rejoués sont dédupliqués par <code>flow_id</code>.</p>') +
    card('Détecter à la demande', 'POST /api/detect — réponse immédiate, avec explications', '<pre>curl -X POST "' + esc(origin) + '/api/detect?explain=true" \\\n  -H "Authorization: Bearer TOKEN" \\\n  -H "Content-Type: application/json" \\\n  -d @flux.json</pre><p class="mut" style="font-size:.76rem;margin-top:10px">Documentation interactive : <a href="/api/docs" style="color:var(--peach)">/api/docs</a> · métriques Prometheus : <a href="/metrics" style="color:var(--peach)">/metrics</a>.</p>') + '</div>';
  $('#sadd').onclick = async function(){ try { var r = await api('/api/sensors', {method: 'POST', body: {name: $('#sn').value}}); $('#skey').innerHTML = '<div class="note warn" style="margin:0"><div><b>Clé à copier maintenant :</b><br><code>' + esc(r.api_key) + '</code><br>' + esc(r.note) + '</div></div>'; $('#sn').value = ''; var s = await api('/api/sensors'); } catch(e) { NA.toast(e.message, true); } };
  $('#st').onclick = async function(e){ var b = e.target.closest('[data-d]'); if (!b || !confirm('Retirer ce capteur ?')) return; try { await api('/api/sensors/' + b.dataset.d, {method: 'DELETE'}); route(); } catch(er) { NA.toast(er.message, true); } };
}

/* ---------- administration ---------- */
async function admin(){
  var d = await Promise.all([api('/api/users'), api('/api/audit?limit=60')]), users = d[0], aud = d[1];
  view.innerHTML = head('Administration', 'Comptes, mot de passe, journal d\'audit.') +
    '<div class="grid g21">' + card('Utilisateurs', 'viewer : lecture · analyst : analyse et incidents · admin : tout', table([{h: 'Utilisateur', f: function(r){ return esc(r.username); }}, {h: 'Rôle', f: function(r){ return '<span class="tag mut">' + esc(r.role) + '</span>'; }}, {h: 'Créé', f: function(r){ return NA.full(r.created); }}, {h: '', f: function(r){ return r.username === me.username ? '' : '<button class="pill sm danger" data-u="' + r.id + '">supprimer</button>'; }}], users), 'ut') +
    card('Ajouter / mot de passe', '', '<label class="f">Nouvel utilisateur</label><input type="text" id="nu" placeholder="identifiant" style="width:100%;margin-bottom:8px"><input type="password" id="np" placeholder="mot de passe (12 caractères min.)" style="width:100%;margin-bottom:8px"><select id="nr" style="width:100%"><option>analyst</option><option>viewer</option><option>admin</option></select><button class="pill accent" id="uadd" style="margin-top:10px">créer</button><hr style="border:0;border-top:1px solid var(--line);margin:20px 0"><label class="f">Changer mon mot de passe</label><input type="password" id="po" placeholder="ancien" style="width:100%;margin-bottom:8px"><input type="password" id="pn" placeholder="nouveau (12 caractères min.)" style="width:100%"><button class="pill" id="pchg" style="margin-top:10px">changer</button>') + '</div>' +
    '<div class="card pad0" style="margin-top:16px"><div style="padding:18px 22px"><h3>Journal d\'audit</h3></div>' + table([{h: 'Date', f: function(r){ return NA.full(r.ts); }}, {h: 'Utilisateur', f: function(r){ return esc(r.user); }}, {h: 'Action', f: function(r){ return esc(r.action); }}, {h: 'Détail', f: function(r){ return '<span class="mut">' + esc(r.detail) + '</span>'; }}], aud, {max: '380px'}) + '</div>';
  $('#uadd').onclick = async function(){ try { await api('/api/users', {method: 'POST', body: {username: $('#nu').value, password: $('#np').value, role: $('#nr').value}}); NA.toast('Utilisateur créé'); route(); } catch(e) { NA.toast(e.message, true); } };
  $('#pchg').onclick = async function(){ try { await api('/api/auth/password', {method: 'POST', body: {old: $('#po').value, new: $('#pn').value}}); NA.toast('Mot de passe changé'); $('#po').value = $('#pn').value = ''; } catch(e) { NA.toast(e.message, true); } };
  $('#ut').onclick = async function(e){ var b = e.target.closest('[data-u]'); if (!b || !confirm('Supprimer cet utilisateur ?')) return; try { await api('/api/users/' + b.dataset.u, {method: 'DELETE'}); route(); } catch(er) { NA.toast(er.message, true); } };
}

boot();
})();
