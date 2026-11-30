(function(){
  // carte de chaleur illustrative : volume attendu par jour et par heure (bureau fort, nuit et week-end faibles)
  var svg=document.getElementById('weekmap'),NS='http://www.w3.org/2000/svg',W=960,H=150,cw=W/24,ch=H/7;
  for(var d=0;d<7;d++)for(var h=0;h<24;h++){
    var office=d<5?Math.exp(-Math.pow((h-13)/4.2,2)):0.18*Math.exp(-Math.pow((h-15)/5,2));
    var v=Math.min(1,0.07+office*0.9);
    var r=document.createElementNS(NS,'rect');r.setAttribute('x',h*cw+1);r.setAttribute('y',d*ch+1);r.setAttribute('width',cw-2);r.setAttribute('height',ch-2);r.setAttribute('rx',4);
    r.setAttribute('fill','rgba('+Math.round(255*(0.4+0.6*v))+','+Math.round(122*v+40)+','+Math.round(255-190*v)+','+(0.18+0.8*v)+')');svg.appendChild(r);
  }
  // compteurs
  document.querySelectorAll('[data-count]').forEach(function(el){
    var to=+el.dataset.count,t0=performance.now();
    (function f(t){var p=Math.min(1,(t-t0)/1400);el.textContent=Math.round(to*(1-Math.pow(1-p,3)));if(p<1)requestAnimationFrame(f)})(t0);
  });
  // apparition au défilement
  var io=new IntersectionObserver(function(es){es.forEach(function(e){if(e.isIntersecting){e.target.classList.add('in');io.unobserve(e.target)}})},{threshold:.15});
  document.querySelectorAll('.reveal').forEach(function(el){io.observe(el)});
  // parallaxe des orbes
  var o=[['o1',.018],['o2',-.03],['o3',.024]].map(function(a){return[document.getElementById(a[0]),a[1]]});
  var hero=document.getElementById('hero');
  hero.addEventListener('pointermove',function(e){
    var x=e.clientX-innerWidth/2,y=e.clientY-innerHeight/2;
    o.forEach(function(p){p[0].style.translate=(x*p[1])+'px '+(y*p[1])+'px'});
  });
  addEventListener('scroll',function(){var s=scrollY;o[0][0].style.marginTop=(s*.08)+'px';o[2][0].style.marginTop=(-s*.05)+'px'},{passive:true});
})();
