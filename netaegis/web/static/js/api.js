/* client API + utilitaires */
var NA = (function(){
  var token = null;
  try { token = sessionStorage.getItem('na_token'); } catch(e) {}
  var esc = function(s){ return String(s == null ? '' : s).replace(/[&<>"']/g, function(c){ return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); };
  var api = async function(path, o){
    o = o || {};
    var h = o.headers || {};
    if (token) h['Authorization'] = 'Bearer ' + token;
    var body = o.body;
    if (body && !(body instanceof FormData) && typeof body !== 'string') { body = JSON.stringify(body); h['Content-Type'] = 'application/json'; }
    var r = await fetch(path, {method: o.method || 'GET', headers: h, body: body});
    if (r.status === 401 && token) { NA.logout(true); throw new Error('Session expirée'); }
    if (!r.ok) { var m = r.statusText; try { var j = await r.json(); m = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch(e) {} throw new Error(m); }
    var ct = r.headers.get('content-type') || '';
    return o.raw ? r : (ct.indexOf('json') >= 0 ? r.json() : r.text());
  };
  var DAYS = ['dim','lun','mar','mer','jeu','ven','sam'];
  var p2 = function(n){ return String(n).padStart(2,'0'); };
  return {
    esc: esc, api: api,
    get token(){ return token; },
    setToken: function(t){ token = t; try { t ? sessionStorage.setItem('na_token', t) : sessionStorage.removeItem('na_token'); } catch(e) {} },
    logout: function(silent){ NA.setToken(null); if (NA.onLogout) NA.onLogout(silent); },
    n: function(x, d){ if (x == null || isNaN(x)) return '—'; x = +x; if (Math.abs(x) >= 1e6) return (x/1e6).toFixed(1) + ' M'; if (Math.abs(x) >= 1e4) return (x/1e3).toFixed(1) + ' k'; return d != null ? x.toFixed(d) : x.toLocaleString('fr-FR'); },
    pct: function(x, d){ return x == null || isNaN(x) ? '—' : (100*x).toFixed(d == null ? 1 : d) + ' %'; },
    time: function(ts){ if (!ts) return '—'; var d = new Date(ts*1000); return DAYS[d.getUTCDay()] + ' ' + p2(d.getUTCHours()) + ':' + p2(d.getUTCMinutes()); },
    clock: function(ts){ var d = new Date(ts*1000); return p2(d.getUTCHours()) + ':' + p2(d.getUTCMinutes()) + ':' + p2(d.getUTCSeconds()); },
    full: function(ts){ if (!ts) return '—'; var d = new Date(ts*1000); return d.getUTCFullYear() + '-' + p2(d.getUTCMonth()+1) + '-' + p2(d.getUTCDate()) + ' ' + p2(d.getUTCHours()) + ':' + p2(d.getUTCMinutes()) + ' UTC'; },
    dur: function(s){ s = Math.max(0, s|0); return s >= 3600 ? Math.floor(s/3600) + ' h ' + p2(Math.floor(s%3600/60)) + ' min' : s >= 60 ? Math.floor(s/60) + ' min ' + p2(s%60) + ' s' : s + ' s'; },
    sevTag: function(s){ var lab = {critical:'critique',high:'élevée',medium:'moyenne',low:'faible',info:'info'}; return '<span class="tag ' + esc(s) + '">' + esc(lab[s] || s) + '</span>'; },
    statusTag: function(s){ var m = {'new':['nouveau','warn'],ack:['pris en compte','low'],resolved:['résolu','ok'],false_positive:['faux positif','mut']}[s] || [s,'mut']; return '<span class="tag ' + m[1] + '">' + m[0] + '</span>'; },
    toast: function(msg, bad){ var t = document.getElementById('toast'); t.textContent = msg; t.className = 'toast show' + (bad ? ' bad' : ''); clearTimeout(NA._tt); NA._tt = setTimeout(function(){ t.className = 'toast'; }, 3200); },
    download: async function(path, name){ var r = await api(path, {raw: true}); var b = await r.blob(); var a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = name; a.click(); setTimeout(function(){ URL.revokeObjectURL(a.href); }, 4000); },
    SEV: {critical:'#ff4d6d', high:'#ff7a3d', medium:'#ffc857', low:'#7aa2ff', info:'#8e8e99'},
    TYPE_COLORS: ['#ff7a3d','#7aa2ff','#ffc857','#3ddc97','#ff4d6d','#c18bff','#5ed8ff','#ffb48a','#9aa4ff','#a3e635']
  };
})();
