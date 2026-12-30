(function(){
"use strict";
var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- scroll progress + reveals ---------- */
var prog=document.getElementById("progress");
addEventListener("scroll",function(){
  var h=document.documentElement, max=h.scrollHeight-h.clientHeight;
  prog.style.width=(max>0? (h.scrollTop/max*100):0)+"%";
},{passive:true});
var io=new IntersectionObserver(function(es){es.forEach(function(e){if(e.isIntersecting){e.target.classList.add("in");io.unobserve(e.target);}});},{threshold:.15});
document.querySelectorAll(".reveal").forEach(function(el){io.observe(el);});

/* ---------- manifesto word reveal ---------- */
var man=document.getElementById("manifesto");
(function(){
  var walk=function(node){
    Array.prototype.slice.call(node.childNodes).forEach(function(n){
      if(n.nodeType===3){
        var frag=document.createDocumentFragment();
        n.textContent.split(/(\s+)/).forEach(function(part){
          if(/^\s+$/.test(part)||part===""){frag.appendChild(document.createTextNode(part));}
          else{var s=document.createElement("span");s.className="w";s.textContent=part;frag.appendChild(s);}
        });
        node.replaceChild(frag,n);
      }else if(n.nodeType===1){walk(n);}
    });
  };
  walk(man);
  var words=man.querySelectorAll(".w");
  var onScroll=function(){
    var r=man.getBoundingClientRect(), vh=innerHeight;
    var p=Math.min(1,Math.max(0,(vh*0.85-r.top)/(r.height+vh*0.35)));
    var n=Math.floor(p*words.length);
    words.forEach(function(w,i){w.classList.toggle("on",i<n);});
  };
  addEventListener("scroll",onScroll,{passive:true}); onScroll();
})();

/* ---------- count-up stats ---------- */
var cio=new IntersectionObserver(function(es){es.forEach(function(e){
  if(!e.isIntersecting)return; cio.unobserve(e.target);
  var target=+e.target.getAttribute("data-count"), t0=null;
  var step=function(t){ if(!t0)t0=t; var p=Math.min(1,(t-t0)/1400);
    e.target.textContent=Math.round(target*(1-Math.pow(1-p,3))).toLocaleString("en-IN");
    if(p<1)requestAnimationFrame(step); };
  if(reduced){e.target.textContent=target.toLocaleString("en-IN");}else requestAnimationFrame(step);
});},{threshold:.4});
document.querySelectorAll("[data-count]").forEach(function(el){cio.observe(el);});

/* ---------- constellation: 400 topics, 5 clusters ---------- */
var CLUSTERS=[
  {name:"Mathematics",    color:"#16233f", cx:.16, cy:.34, n:80},
  {name:"Python",         color:"#2e6f6a", cx:.36, cy:.68, n:80},
  {name:"Machine Learning",color:"#e07b1f",cx:.55, cy:.30, n:80},
  {name:"Deep Learning",  color:"#b44a2e", cx:.74, cy:.66, n:80},
  {name:"Agentic AI",     color:"#6d4a7a", cx:.89, cy:.30, n:80}
];
var seed=42; function rnd(){seed=(seed*1103515245+12345)%2147483648;return seed/2147483648;}
function gauss(){return (rnd()+rnd()+rnd()-1.5)/1.5;}
var nodes=[], id=1;
CLUSTERS.forEach(function(c,ci){
  for(var i=0;i<c.n;i++){
    nodes.push({id:id++, c:ci,
      x:c.cx+gauss()*.085, y:c.cy+gauss()*.20,
      r:1.4+rnd()*2.6, mastery:Math.pow(rnd(),1.4),
      phase:rnd()*Math.PI*2, tw:.6+rnd()*1.4});
  }
});
/* faint links between near neighbours in same cluster */
var links=[];
nodes.forEach(function(a,i){
  var best=null,bd=1e9;
  nodes.forEach(function(b,j){ if(i===j||a.c!==b.c)return;
    var d=(a.x-b.x)*(a.x-b.x)+(a.y-b.y)*(a.y-b.y); if(d<bd){bd=d;best=j;} });
  if(best!==null&&bd<0.006) links.push([i,best]);
});

var canvas=document.getElementById("sky"), ctx=canvas.getContext("2d");
var tip=document.getElementById("tip"), readout=document.getElementById("readout");
var W=0,H=0, active=-1, hover=-1, sweep=0, pulses=[], lastPulse=0;
function resize(){
  var dpr=Math.min(2,devicePixelRatio||1), r=canvas.getBoundingClientRect();
  W=r.width; H=r.height; canvas.width=W*dpr; canvas.height=H*dpr;
  ctx.setTransform(dpr,0,0,dpr,0,0);
}
addEventListener("resize",resize); resize();

function draw(t){
  ctx.clearRect(0,0,W,H);
  /* ruled-paper grid */
  ctx.strokeStyle="rgba(22,35,63,.055)"; ctx.lineWidth=1;
  for(var gx=0;gx<W;gx+=44){ctx.beginPath();ctx.moveTo(gx,0);ctx.lineTo(gx,H);ctx.stroke();}
  for(var gy=0;gy<H;gy+=44){ctx.beginPath();ctx.moveTo(0,gy);ctx.lineTo(W,gy);ctx.stroke();}
  if(sweep<1.25) sweep+=0.006;
  /* links */
  ctx.lineWidth=1;
  links.forEach(function(l){
    var a=nodes[l[0]],b=nodes[l[1]];
    var dim=(active>=0&&a.c!==active);
    ctx.strokeStyle=dim?"rgba(22,35,63,.03)":"rgba(22,35,63,.13)";
    ctx.beginPath();ctx.moveTo(a.x*W,a.y*H);ctx.lineTo(b.x*W,b.y*H);ctx.stroke();
  });
  /* cluster labels */
  CLUSTERS.forEach(function(c,ci){
    var dim=(active>=0&&active!==ci);
    ctx.font="500 10px 'IBM Plex Mono',monospace";
    ctx.fillStyle=dim?"rgba(22,35,63,.25)":c.color;
    ctx.textAlign="center";
    ctx.fillText(c.name.toUpperCase(), c.cx*W, Math.max(18,(c.cy-.30)*H));
  });
  /* pulses: streak / revision rings */
  if(!reduced && t-lastPulse>900 && pulses.length<5){
    lastPulse=t;
    var src=nodes[Math.floor(Math.random()*nodes.length)];
    pulses.push({x:src.x,y:src.y,r:0,c:src.c});
  }
  pulses=pulses.filter(function(p){return p.r<70;});
  pulses.forEach(function(p){
    p.r+=1.1;
    ctx.strokeStyle=CLUSTERS[p.c].color; ctx.globalAlpha=Math.max(0,.45-p.r/160);
    ctx.beginPath();ctx.arc(p.x*W,p.y*H,p.r,0,7);ctx.stroke();ctx.globalAlpha=1;
  });
  /* nodes */
  nodes.forEach(function(nd,i){
    var c=CLUSTERS[nd.c], dim=(active>=0&&nd.c!==active);
    var lit = nd.mastery < sweep;                       /* mastery sweep lights the map */
    var tw = reduced?1:(0.82+0.18*Math.sin(t*0.001*nd.tw+nd.phase));
    var x=nd.x*W, y=nd.y*H, r=nd.r*(i===hover?1.9:1);
    if(lit&&!dim){ /* halo for mastered topics */
      ctx.fillStyle=c.color; ctx.globalAlpha=.14*nd.mastery;
      ctx.beginPath();ctx.arc(x,y,r*3.4,0,7);ctx.fill();ctx.globalAlpha=1;
    }
    ctx.globalAlpha=dim?0.16:(lit? (0.45+0.55*nd.mastery)*tw : 0.28);
    ctx.fillStyle=lit?c.color:"#8a7f63";
    ctx.beginPath();ctx.arc(x,y,r,0,7);ctx.fill();
    ctx.globalAlpha=1;
    if(i===hover){ctx.strokeStyle=c.color;ctx.lineWidth=1.5;
      ctx.beginPath();ctx.arc(x,y,r+5,0,7);ctx.stroke();}
  });
  if(!reduced) requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
if(reduced){sweep=2;draw(0);}

/* legend chips */
var legend=document.getElementById("legend");
var allChip=document.createElement("button"); allChip.className="chip active"; allChip.textContent="All 400";
legend.appendChild(allChip);
var chips=[allChip];
CLUSTERS.forEach(function(c,ci){
  var b=document.createElement("button"); b.className="chip";
  b.innerHTML="<i style='background:"+c.color+"'></i>"+c.name+"";
  b.addEventListener("click",function(){setActive(active===ci?-1:ci);});
  legend.appendChild(b); chips.push(b);
});
allChip.addEventListener("click",function(){setActive(-1);});
function setActive(ci){
  active=ci;
  chips.forEach(function(ch,i){
    ch.classList.toggle("active", i===ci+1);
    ch.classList.toggle("dim", ci>=0 && i!==0 && i!==ci+1);
  });
  if(ci>=0){
    var mine=nodes.filter(function(n){return n.c===ci;});
    var avg=mine.reduce(function(s,n){return s+n.mastery;},0)/mine.length;
    readout.textContent=CLUSTERS[ci].name+" — avg mastery "+Math.round(avg*100)+"%";
  }else readout.textContent="All five domains · 400 topics";
  if(reduced) draw(0);
}
/* hover / tap */
function pick(ev){
  var r=canvas.getBoundingClientRect();
  var mx=(ev.clientX-r.left)/r.width, my=(ev.clientY-r.top)/r.height;
  var best=-1,bd=1e9;
  nodes.forEach(function(n,i){
    var dx=(n.x-mx)*r.width, dy=(n.y-my)*r.height, d=dx*dx+dy*dy;
    if(d<bd){bd=d;best=i;}
  });
  hover=(bd<900)?best:-1;
  if(hover>=0){
    var n=nodes[hover];
    tip.textContent="Topic "+String(n.id).padStart(3,"0")+" · "+CLUSTERS[n.c].name+" · mastery "+Math.round(n.mastery*100)+"%";
    tip.style.opacity=1;
    var panel=canvas.parentElement.getBoundingClientRect();
    tip.style.left=Math.min(panel.width-190, ev.clientX-panel.left+14)+"px";
    tip.style.top=(ev.clientY-panel.top-14)+"px";
    readout.textContent="Topic "+String(n.id).padStart(3,"0")+" of 400 — "+CLUSTERS[n.c].name;
  }else tip.style.opacity=0;
  if(reduced) draw(0);
}
canvas.addEventListener("pointermove",pick);
canvas.addEventListener("pointerdown",function(ev){
  pick(ev);
  if(hover>=0) setActive(active===nodes[hover].c?-1:nodes[hover].c);
});
canvas.addEventListener("pointerleave",function(){hover=-1;tip.style.opacity=0;if(reduced)draw(0);});

/* ---------- marquee ---------- */
var words=["Linear algebra","Probability","Python fluency","Gradient descent","Transformers","Agents & tools","Regularisation","Attention","Evaluation","MLOps basics"];
var half=words.map(function(w){return "<span>"+w+" <b>✦</b></span>";}).join("");
document.getElementById("marquee").innerHTML=half+half;

/* ---------- feature rows ---------- */
var FEATURES=[
 ["Lessons + quizzes","Read a topic, then prove it. 1,310 questions sit directly beside the lessons they test, so recall is checked while the idea is still warm — not weeks later in a separate app.",
  ["400 topics, five domains","1,310 quiz questions","Instant, explained answers"]],
 ["Progress with mastery uncertainty","Your mastery score carries its evidence with it. Few attempts, wide band; many attempts, narrow band. You always know which numbers to trust and which topics need another pass.",
  ["Wilson-interval confidence bands","Per-topic & per-domain rollups","Revision due-dates from decay"]],
 ["Study plans that explain their picks","A plan is only useful if you believe it. Every suggested session states its reason — a prerequisite gap, a fading topic, a capstone milestone — so you can argue with it and adjust.",
  ["Reason attached to every pick","Goals: exam, project, gaps","Streaks without the guilt-trip"]],
 ["Project workspace","Capstones and side projects live next to the curriculum that feeds them. Notes, milestones and artefacts stay in the same ledger as your lessons.",
  ["12 capstone projects","Milestones & notes in place","Linked to prerequisite topics"]],
 ["ML Engineering Lab","Forty coding labs, many of them models built from scratch in NumPy — linear regression to attention — before any framework is allowed to help.",
  ["40 hands-on coding labs","NumPy-only implementations","Break-it exercises included"]],
 ["Backups & export","Your learning record is a file you own. Export it, back it up, move it to another machine, restore it years later. No export request form, no waiting period.",
  ["One-click backup","Portable export format","Restore anywhere"]],
 ["Offline & local-only","Everything runs on your device. On a train, in a hostel, during a power cut with a charged laptop — the workspace simply works, and nothing leaves the machine.",
  ["Zero accounts","Zero telemetry","Works fully offline"]]
];
var rowsEl=document.getElementById("rows");
FEATURES.forEach(function(f,i){
  var row=document.createElement("div"); row.className="row reveal";
  row.innerHTML="<button class='row-btn' aria-expanded='false'>"+
    "<span class='idx'>"+String(i+1).padStart(2,"0")+"</span>"+
    "<span class='ttl'>"+f[0]+"</span><span class='plus'>+</span></button>"+
    "<div class='row-body'><div class='row-inner'><span></span><p>"+f[1]+"</p><ul>"+
    f[2].map(function(x){return "<li>"+x+"</li>";}).join("")+"</ul></div></div>";
  var btn=row.querySelector(".row-btn"), body=row.querySelector(".row-body");
  btn.addEventListener("click",function(){
    var open=row.classList.toggle("open");
    btn.setAttribute("aria-expanded",open);
    body.style.maxHeight=open? body.scrollHeight+"px":"0";
  });
  rowsEl.appendChild(row); io.observe(row);
  if(i===0){row.classList.add("open");btn.setAttribute("aria-expanded","true");
    requestAnimationFrame(function(){body.style.maxHeight=body.scrollHeight+"px";});}
});

/* ---------- mastery uncertainty demo (Wilson interval) ---------- */
var att=document.getElementById("att"), cor=document.getElementById("cor");
function wilson(k,n){
  var z=1.96, p=k/n, d=1+z*z/n;
  var centre=(p+z*z/(2*n))/d;
  var half=z*Math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d;
  return [Math.max(0,centre-half), Math.min(1,centre+half), p];
}
function updMastery(){
  var n=+att.value, k=Math.min(+cor.value,n);
  cor.max=n; if(+cor.value>k)cor.value=k;
  document.getElementById("att-out").textContent=n;
  document.getElementById("cor-out").textContent=k;
  var w=wilson(k,n);
  document.getElementById("ci").style.left=(w[0]*100)+"%";
  document.getElementById("ci").style.width=((w[1]-w[0])*100)+"%";
  document.getElementById("pt").style.left="calc("+(w[2]*100)+"% - 1px)";
  document.getElementById("ci-label").textContent="95% band: "+Math.round(w[0]*100)+"–"+Math.round(w[1]*100)+"%";
  var width=Math.round((w[1]-w[0])*100);
  document.getElementById("mastery-out").innerHTML=
    "Point estimate <em>"+Math.round(w[2]*100)+"%</em> from "+n+" questions — "+
    (width>35?"a wide band. The platform would call this <em>unproven</em> and queue more questions.":
     width>18?"a narrowing band. Promising, but one more quiz set would settle it.":
              "a tight band. This number has earned your trust.");
}
att.addEventListener("input",updMastery); cor.addEventListener("input",updMastery); updMastery();

/* ---------- study plan picker ---------- */
var PLANS={
 "Exam soon":[
   ["Revision set: fading topics","Three topics crossed their decay threshold this week — cheapest marks available."],
   ["Mixed quiz, weakest domain","Your band is widest here; the plan spends questions where uncertainty is highest."],
   ["Formula & derivation drill","Exam questions reward derivation speed; two timed sets scheduled."]],
 "Build projects":[
   ["Next capstone milestone","Your current capstone is one milestone from a demoable result."],
   ["Lab: model from scratch","The NumPy lab that underpins the capstone's core component."],
   ["Prerequisite topic, just-in-time","One topic the project needs next week, pulled forward with its reason shown."]],
 "Fill the gaps":[
   ["Widest uncertainty band first","Topics with the least evidence get questions before new material."],
   ["Prerequisite chain repair","A shaky foundation topic is blocking two downstream topics."],
   ["Slow domain catch-up","The domain furthest behind the others, one lesson a day."]]
};
var planBtns=document.getElementById("plan-btns"), planList=document.getElementById("plan-list");
Object.keys(PLANS).forEach(function(name,i){
  var b=document.createElement("button"); b.className="chip"+(i===0?" active":""); b.textContent=name;
  b.addEventListener("click",function(){
    planBtns.querySelectorAll(".chip").forEach(function(c){c.classList.remove("active");});
    b.classList.add("active"); renderPlan(name);
  });
  planBtns.appendChild(b);
});
function renderPlan(name){
  planList.innerHTML=PLANS[name].map(function(p,i){
    return "<li><span class='n'>"+String(i+1).padStart(2,"0")+"</span><div><b>"+p[0]+"</b><span>Why: "+p[1]+"</span></div></li>";
  }).join("");
}
renderPlan("Exam soon");

/* ---------- lab code tabs ---------- */
var CODE={
 "Linear regression":
"<span class='c'># gradient descent, by hand — no sklearn</span>\n"+
"w = np.zeros(X.shape[1])\n"+
"<span class='k'>for</span> step <span class='k'>in</span> range(1000):\n"+
"    pred  = X @ w\n"+
"    grad  = X.T @ (pred - y) / len(y)\n"+
"    w    -= lr * grad\n"+
"    <span class='c'># watch the loss curve bend — that bend</span>\n"+
"    <span class='c'># is the whole of machine learning</span>",
 "Neural net (MLP)":
"<span class='c'># backprop is just the chain rule, organised</span>\n"+
"h  = relu(X @ W1 + b1)          <span class='c'># forward</span>\n"+
"p  = softmax(h @ W2 + b2)\n"+
"d2 = (p - onehot(y)) / len(y)   <span class='c'># backward</span>\n"+
"d1 = (d2 @ W2.T) * (h &gt; 0)\n"+
"W2 -= lr * h.T @ d2\n"+
"W1 -= lr * X.T @ d1",
 "Attention":
"<span class='c'># scaled dot-product attention, from the paper</span>\n"+
"Q, K, V = x @ Wq, x @ Wk, x @ Wv\n"+
"scores  = Q @ K.T / np.sqrt(d_k)\n"+
"weights = softmax(scores, axis=-1)\n"+
"out     = weights @ V\n"+
"<span class='c'># twelve lines. the transformer, demystified.</span>"
};
var tabsEl=document.getElementById("tabs"), codeEl=document.getElementById("code");
Object.keys(CODE).forEach(function(name,i){
  var b=document.createElement("button"); b.className="chip"+(i===0?" active":""); b.textContent=name;
  b.addEventListener("click",function(){
    tabsEl.querySelectorAll(".chip").forEach(function(c){c.classList.remove("active");});
    b.classList.add("active"); codeEl.innerHTML=CODE[name];
  });
  tabsEl.appendChild(b);
});
codeEl.innerHTML=CODE["Linear regression"];
})();
