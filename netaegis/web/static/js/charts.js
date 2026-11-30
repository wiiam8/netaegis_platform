/* graphiques SVG sans dépendance */
var C = (function(){
  var esc = NA.esc, NS = 'http://www.w3.org/2000/svg';
  var tip = function(){ return document.getElementById('tip'); };
  function showTip(e, html){ var t = tip(); t.innerHTML = html; t.style.opacity = 1; var w = t.offsetWidth; t.style.left = Math.min(innerWidth - w - 10, e.clientX + 14) + 'px'; t.style.top = (e.clientY + 14) + 'px'; }
  function hideTip(){ tip().style.opacity = 0; }
  function nice(max){ if (max <= 0) return 1; var p = Math.pow(10, Math.floor(Math.log10(max))), f = max / p; return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p; }

  /* courbes temporelles (aires empilées ou lignes) */
  function area(el, o){
    var W = 900, H = o.h || 230, L = 46, R = 12, T = 12, B = 26, n = o.series[0].values.length;
    if (!n) { el.innerHTML = '<div class="empty">Pas encore de données.</div>'; return; }
    var max = 0; for (var i = 0; i < n; i++) { var s = 0; o.series.forEach(function(se){ s = o.stack ? s + se.values[i] : Math.max(s, se.values[i]); }); max = Math.max(max, s); }
    max = nice(max * 1.05 || 1);
    var X = function(i){ return L + (n === 1 ? 0 : i * (W - L - R) / (n - 1)); }, Y = function(v){ return T + (H - T - B) * (1 - v / max); };
    var g = '', defs = '';
    for (var k = 0; k <= 4; k++) { var yv = max * k / 4, y = Y(yv); g += '<line x1="' + L + '" x2="' + (W-R) + '" y1="' + y + '" y2="' + y + '" stroke="rgba(255,255,255,.07)"/><text x="' + (L-8) + '" y="' + (y+4) + '" text-anchor="end" fill="#6c6c78" font-size="11">' + NA.n(yv) + '</text>'; }
    var ticks = Math.min(7, n);
    for (var t = 0; t < ticks; t++) { var idx = Math.round(t * (n - 1) / Math.max(ticks - 1, 1)); var ts = o.x0 + idx * o.width; g += '<text x="' + X(idx) + '" y="' + (H-6) + '" text-anchor="middle" fill="#6c6c78" font-size="11">' + (o.fmtX ? o.fmtX(ts) : NA.time(ts)) + '</text>'; }
    var base = new Array(n).fill(0);
    o.series.forEach(function(se, si){
      var id = 'gr' + Math.random().toString(36).slice(2, 7);
      defs += '<linearGradient id="' + id + '" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="' + se.color + '" stop-opacity="' + (se.fill == null ? .45 : se.fill) + '"/><stop offset="1" stop-color="' + se.color + '" stop-opacity="0"/></linearGradient>';
      var top = se.values.map(function(v, i){ return (o.stack ? base[i] : 0) + v; });
      var line = top.map(function(v, i){ return (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(v).toFixed(1); }).join('');
      var low = o.stack ? base.slice().reverse().map(function(v, i){ return 'L' + X(n-1-i).toFixed(1) + ' ' + Y(v).toFixed(1); }).join('') : 'L' + X(n-1) + ' ' + Y(0) + 'L' + X(0) + ' ' + Y(0);
      g += '<path d="' + line + low + 'Z" fill="url(#' + id + ')"/><path d="' + line + '" fill="none" stroke="' + se.color + '" stroke-width="1.8" stroke-linejoin="round"/>';
      if (o.stack) base = top;
    });
    g += '<line id="cur" y1="' + T + '" y2="' + (H-B) + '" stroke="rgba(255,255,255,.35)" opacity="0"/>';
    el.innerHTML = '<svg class="chart" viewBox="0 0 ' + W + ' ' + H + '"><defs>' + defs + '</defs>' + g + '<rect x="' + L + '" y="0" width="' + (W-L-R) + '" height="' + H + '" fill="transparent" class="hit"/></svg>' +
      (o.legend === false ? '' : '<div class="legend">' + o.series.map(function(s){ return '<span><i style="background:' + s.color + '"></i>' + esc(s.name) + '</span>'; }).join('') + '</div>');
    var svg = el.querySelector('svg'), cur = svg.querySelector('#cur');
    el.querySelector('.hit').addEventListener('mousemove', function(e){
      var r = svg.getBoundingClientRect(), px = (e.clientX - r.left) / r.width * W, i = Math.max(0, Math.min(n - 1, Math.round((px - L) / ((W - L - R) / Math.max(n - 1, 1)))));
      cur.setAttribute('x1', X(i)); cur.setAttribute('x2', X(i)); cur.setAttribute('opacity', 1);
      showTip(e, '<b>' + (o.fmtX ? o.fmtX(o.x0 + i * o.width) : NA.time(o.x0 + i * o.width)) + '</b>' + o.series.map(function(s){ return '<div><span style="color:' + s.color + '">●</span> ' + esc(s.name) + ' : ' + NA.n(s.values[i]) + '</div>'; }).join(''));
    });
    el.querySelector('.hit').addEventListener('mouseleave', function(){ cur.setAttribute('opacity', 0); hideTip(); });
  }

  /* barres horizontales (HTML) */
  function bars(el, items, o){
    o = o || {}; if (!items.length) { el.innerHTML = '<div class="empty">Rien à afficher.</div>'; return; }
    var max = Math.max.apply(null, items.map(function(i){ return Math.abs(i.value); })) || 1;
    el.innerHTML = items.map(function(i){
      var w = Math.abs(i.value) / max * 100, col = i.color || '#ff7a3d';
      return '<div class="hb"' + (i.click ? ' style="cursor:pointer" data-k="' + esc(i.key == null ? i.label : i.key) + '"' : '') + '><span class="n" title="' + esc(i.label) + '">' + esc(i.label) + '</span><span class="b"><i style="left:0;width:' + w + '%;background:' + col + '"></i></span><span class="x">' + esc(i.text != null ? i.text : NA.n(i.value)) + '</span></div>';
    }).join('');
    if (o.onclick) el.querySelectorAll('[data-k]').forEach(function(d){ d.onclick = function(){ o.onclick(d.dataset.k); }; });
  }

  /* carte de chaleur jour x heure */
  function heat(el, flows, attacks, days){
    var W = 900, H = 230, L = 38, T = 6, B = 22, cw = (W - L) / 24, ch = (H - T - B) / 7, max = 0;
    flows.forEach(function(r){ r.forEach(function(v){ max = Math.max(max, v); }); });
    if (!max) { el.innerHTML = '<div class="empty">Pas encore de trafic : lancez la simulation ou branchez un capteur.</div>'; return; }
    var g = '';
    for (var d = 0; d < 7; d++) { g += '<text x="' + (L-8) + '" y="' + (T + d*ch + ch/2 + 4) + '" text-anchor="end" fill="#8e8e99" font-size="11">' + days[d] + '</text>';
      for (var h = 0; h < 24; h++) {
        var v = flows[d][h], a = attacks[d][h], f = v / max, rate = v ? a / v : 0;
        var col = v ? 'rgba(' + Math.round(70 + 185*f) + ',' + Math.round(60 + 62*f) + ',' + Math.round(255 - 195*f) + ',' + (0.2 + 0.78*f) + ')' : 'rgba(255,255,255,.035)';
        g += '<rect x="' + (L + h*cw + 1) + '" y="' + (T + d*ch + 1) + '" width="' + (cw-2) + '" height="' + (ch-2) + '" rx="5" fill="' + col + '" data-d="' + d + '" data-h="' + h + '"/>';
        if (a > 0) g += '<circle cx="' + (L + h*cw + cw/2) + '" cy="' + (T + d*ch + ch/2) + '" r="' + (2.5 + Math.min(6, 9*rate)) + '" fill="#ff4d6d" stroke="#000" stroke-width="1.5" pointer-events="none"/>';
      } }
    for (var hh = 0; hh < 24; hh += 3) g += '<text x="' + (L + hh*cw + cw/2) + '" y="' + (H-6) + '" text-anchor="middle" fill="#6c6c78" font-size="11">' + String(hh).padStart(2,'0') + 'h</text>';
    el.innerHTML = '<svg class="chart" viewBox="0 0 ' + W + ' ' + H + '">' + g + '</svg><div class="legend"><span><i style="background:#ff9a6a"></i>volume de flux</span><span><i style="background:#ff4d6d;border-radius:50%"></i>attaques détectées</span></div>';
    el.querySelectorAll('rect[data-d]').forEach(function(r){
      r.addEventListener('mousemove', function(e){ var d = +r.dataset.d, h = +r.dataset.h; showTip(e, '<b>' + days[d] + ' ' + String(h).padStart(2,'0') + 'h</b><div>' + NA.n(flows[d][h]) + ' flux</div><div>' + NA.n(attacks[d][h]) + ' attaques</div>'); });
      r.addEventListener('mouseleave', hideTip);
    });
  }

  /* anneau */
  function donut(el, items, o){
    o = o || {}; var tot = items.reduce(function(s, i){ return s + i.value; }, 0);
    if (!tot) { el.innerHTML = '<div class="empty">Aucune attaque détectée.</div>'; return; }
    var R = 62, r = 42, cx = 80, cy = 80, a0 = -Math.PI / 2, paths = '';
    items.forEach(function(i){
      var a1 = a0 + 2 * Math.PI * i.value / tot, big = a1 - a0 > Math.PI ? 1 : 0;
      if (items.length === 1) { a1 = a0 + 2 * Math.PI - 0.001; big = 1; }
      paths += '<path d="M' + (cx + R*Math.cos(a0)) + ' ' + (cy + R*Math.sin(a0)) + 'A' + R + ' ' + R + ' 0 ' + big + ' 1 ' + (cx + R*Math.cos(a1)) + ' ' + (cy + R*Math.sin(a1)) + 'L' + (cx + r*Math.cos(a1)) + ' ' + (cy + r*Math.sin(a1)) + 'A' + r + ' ' + r + ' 0 ' + big + ' 0 ' + (cx + r*Math.cos(a0)) + ' ' + (cy + r*Math.sin(a0)) + 'Z" fill="' + i.color + '" data-l="' + esc(i.label) + '" data-v="' + i.value + '" stroke="#000" stroke-width="2"/>';
      a0 = a1;
    });
    el.innerHTML = '<div class="row2" style="gap:18px"><svg viewBox="0 0 160 160" style="width:150px;flex:none">' + paths + '<text x="80" y="78" text-anchor="middle" fill="#fff" font-size="20" font-weight="300">' + NA.n(tot) + '</text><text x="80" y="94" text-anchor="middle" fill="#8e8e99" font-size="9">' + esc(o.unit || 'attaques') + '</text></svg><div class="legend" style="flex-direction:column;gap:7px;margin:0">' +
      items.slice(0, 9).map(function(i){ return '<span><i style="background:' + i.color + '"></i>' + esc(i.label) + ' · ' + NA.n(i.value) + '</span>'; }).join('') + '</div></div>';
    el.querySelectorAll('path').forEach(function(p){ p.addEventListener('mousemove', function(e){ showTip(e, '<b>' + p.dataset.l + '</b><div>' + NA.n(+p.dataset.v) + ' (' + (100 * p.dataset.v / tot).toFixed(1) + ' %)</div>'); }); p.addEventListener('mouseleave', hideTip); });
  }

  /* graphe des hôtes : disposition par forces */
  var ROLE = {attacker: '#ff4d6d', victim: '#ffc857', normal: '#7aa2ff'};
  function graph(el, data, o){
    o = o || {}; var nodes = (data.nodes || []).map(function(n){ return Object.assign({}, n); });
    if (!nodes.length) { el.innerHTML = '<div class="empty">Pas de communications à tracer.</div>'; return; }
    var W = 900, H = o.h || 420, idx = {}; nodes.forEach(function(n, i){ idx[n.id] = i; n.x = W/2 + (Math.random()-.5)*400; n.y = H/2 + (Math.random()-.5)*260; n.vx = n.vy = 0; });
    var edges = (data.edges || []).filter(function(e){ return idx[e.source] != null && idx[e.target] != null; }).map(function(e){ return Object.assign({}, e, {a: idx[e.source], b: idx[e.target]}); });
    for (var it = 0; it < 260; it++) {
      var cool = 1 - it / 260;
      for (var i = 0; i < nodes.length; i++) for (var j = i + 1; j < nodes.length; j++) {
        var dx = nodes[i].x - nodes[j].x, dy = nodes[i].y - nodes[j].y, d2 = dx*dx + dy*dy + 30, f = 2600 / d2, d = Math.sqrt(d2);
        nodes[i].vx += dx/d*f; nodes[i].vy += dy/d*f; nodes[j].vx -= dx/d*f; nodes[j].vy -= dy/d*f;
      }
      edges.forEach(function(e){ var A = nodes[e.a], B = nodes[e.b], dx = B.x - A.x, dy = B.y - A.y, d = Math.sqrt(dx*dx + dy*dy) + .01, f = (d - 90) * .012; A.vx += dx/d*f; A.vy += dy/d*f; B.vx -= dx/d*f; B.vy -= dy/d*f; });
      nodes.forEach(function(n){ n.vx += (W/2 - n.x) * .004; n.vy += (H/2 - n.y) * .006; n.x += n.vx * .5 * cool; n.y += n.vy * .5 * cool; n.vx *= .6; n.vy *= .6; n.x = Math.max(30, Math.min(W-30, n.x)); n.y = Math.max(24, Math.min(H-24, n.y)); });
    }
    var mf = Math.max.apply(null, edges.map(function(e){ return e.flows; }).concat([1])), mn = Math.max.apply(null, nodes.map(function(n){ return n.flows; }).concat([1]));
    var g = edges.map(function(e){ var A = nodes[e.a], B = nodes[e.b], bad = e.attacks > 0; return '<line x1="' + A.x + '" y1="' + A.y + '" x2="' + B.x + '" y2="' + B.y + '" stroke="' + (bad ? '#ff4d6d' : '#5b6cff') + '" stroke-opacity="' + (bad ? .65 : .28) + '" stroke-width="' + (.6 + 3 * Math.sqrt(e.flows / mf)) + '"/>'; }).join('') +
      nodes.map(function(n){ var r = 5 + 11 * Math.sqrt(n.flows / mn), col = ROLE[n.role] || ROLE.normal; return '<g data-i="' + esc(n.id) + '"><circle cx="' + n.x + '" cy="' + n.y + '" r="' + (r+5) + '" fill="' + col + '" opacity=".14"/><circle cx="' + n.x + '" cy="' + n.y + '" r="' + r + '" fill="#050507" stroke="' + col + '" stroke-width="2"/>' + (n.role !== 'normal' ? '<text x="' + n.x + '" y="' + (n.y - r - 7) + '" text-anchor="middle" fill="#ddd" font-size="10">' + esc(n.id) + '</text>' : '') + '</g>'; }).join('');
    el.innerHTML = '<svg class="chart" viewBox="0 0 ' + W + ' ' + H + '">' + g + '</svg><div class="legend"><span><i style="background:#ff4d6d;border-radius:50%"></i>source d\'attaque</span><span><i style="background:#ffc857;border-radius:50%"></i>cible</span><span><i style="background:#7aa2ff;border-radius:50%"></i>hôte normal</span><span>taille = nombre de flux · trait rouge = flux suspects</span></div>';
    el.querySelectorAll('g[data-i]').forEach(function(gr){ gr.addEventListener('mousemove', function(e){ var n = nodes[idx[gr.dataset.i]]; showTip(e, '<b>' + esc(n.id) + '</b><div>' + NA.n(n.flows) + ' flux</div><div>attaques émises : ' + NA.n(n.attacks_out) + '</div><div>attaques reçues : ' + NA.n(n.attacks_in) + '</div>'); }); gr.addEventListener('mouseleave', hideTip); });
  }

  /* histogramme simple */
  function hist(el, counts, o){
    o = o || {}; var W = 420, H = 110, n = counts.length, max = Math.max.apply(null, counts.concat([1])), bw = W / n, g = '';
    counts.forEach(function(c, i){ var h = Math.max(c ? 2 : 0, Math.log10(1 + c) / Math.log10(1 + max) * (H - 22)); var col = i >= n * (o.cut || .5) ? '#ff7a3d' : '#5b6cff'; g += '<rect x="' + (i*bw+1) + '" y="' + (H-16-h) + '" width="' + (bw-2) + '" height="' + h + '" rx="2" fill="' + col + '" opacity=".85"/>'; });
    g += '<text x="0" y="' + (H-3) + '" fill="#6c6c78" font-size="10">0</text><text x="' + W + '" y="' + (H-3) + '" text-anchor="end" fill="#6c6c78" font-size="10">1</text>';
    el.innerHTML = '<svg class="chart" viewBox="0 0 ' + W + ' ' + H + '">' + g + '</svg>';
  }
  return {area: area, bars: bars, heat: heat, donut: donut, graph: graph, hist: hist};
})();
