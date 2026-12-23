"use strict";
const pages = [
  "Dashboard",
  "My Learning",
  "Curriculum",
  "Assessments",
  "Revision Schedule",
  "Recommendations",
  "My Projects",
  "Coding Labs",
  "Capstones",
  "ML Engineering Lab",
  "Settings and Backups",
];
const main = document.querySelector("main"),
  notice = document.querySelector("aside");
let s,
  topicId = "M001",
  projectId = "",
  page,
  runId = "reference",
  comparisonId = "",
  budget = 60,
  insightDays = 30,
  sequence = 0;
const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const opt = (v, title = v, selected = false) =>
  '<option value="' +
  esc(v) +
  '" ' +
  (selected ? "selected" : "") +
  ">" +
  esc(title) +
  "</option>";
const input = (k, title, type = "text", value = "", req = false) =>
  "<label>" +
  esc(title) +
  '<input name="' +
  k +
  '" type="' +
  type +
  '" value="' +
  esc(value) +
  '" ' +
  (type === "number" ? 'step="any" ' : "") +
  (req ? "required" : "") +
  "></label>";
const area = (k, title, value = "") =>
  "<label>" +
  esc(title) +
  '<textarea name="' +
  k +
  '">' +
  esc(value) +
  "</textarea></label>";
const select = (k, title, options) =>
  "<label>" +
  esc(title) +
  '<select name="' +
  k +
  '">' +
  options +
  "</select></label>";
const form = (action, fields, button) =>
  '<form data-action="' +
  action +
  '">' +
  fields +
  "<button>" +
  esc(button) +
  "</button></form>";
const list = (items, empty) =>
  items.length
    ? "<ul>" + items.map((x) => "<li>" + x + "</li>").join("") + "</ul>"
    : "<p>" + esc(empty) + "</p>";
const card = (title, body) =>
  "<section><h2>" + esc(title) + "</h2>" + body + "</section>";
const link = (id) =>
  '<a href="#My%20Learning/' +
  encodeURIComponent(id) +
  '">' +
  esc(id + " · " + s.topic.find((t) => t.id === id)?.title) +
  "</a>";
const topicSelect = () =>
  select(
    "topic",
    "Topic",
    s.topic
      .map((t) => opt(t.id, t.id + " · " + t.title, t.id === topicId))
      .join(""),
  );
const statuses = ["pending", "in-progress", "completed", "revision-needed"];
const dateText = (x) => (x ? new Date(x).toLocaleString() : "");
const fmt = (x) => (typeof x === "number" ? x.toFixed(4) : "—");
const pct = (x) => Math.round(x * 100) + "%";

// Reuse the installed package ID so an update keeps the learner's existing content history.
const academyPackage = () => s.academy.at(-1)?.package || "mastery.academy";
const nextAcademyVersion = () => String(1 + Math.max(0, ...s.academy.filter((a) => a.package === academyPackage()).map((a) => a.version)));
function firstRun() {
  if (s.academy.length) return "";
  return card("Set up your lessons",
    "<p>Your workspace is ready. Install the bundled lessons, quizzes, labs and capstones to start learning. This runs once and works offline.</p>" +
    form("academy-sync",
      '<input type="hidden" name="package" value="' + esc(academyPackage()) + '"><input type="hidden" name="version" value="1">',
      "Install lessons"));
}

let lastQuizResult = null;
function formatLesson(md) {
  return window.AcademyRenderer
    ? window.AcademyRenderer.renderMarkdown(md)
    : '<pre>' + esc(md) + '</pre>';
}

function today() {
  const d = new Date();
  return [
    d.getFullYear(),
    String(d.getMonth() + 1).padStart(2, "0"),
    String(d.getDate()).padStart(2, "0"),
  ].join("-");
}
async function api(path, data, key) {
  const args =
    data === undefined
      ? {}
      : {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": s.token,
            "Idempotency-Key": key ?? crypto.randomUUID(),
          },
          body: JSON.stringify(data),
        };
  const res = await fetch("/api/" + path, args),
    result = await res.json();
  if (!res.ok) throw Error(result.error || "Request failed");
  return result;
}
const navIcons = {Dashboard:"⌂", "My Learning":"▤", Curriculum:"▦", Assessments:"✓", "Revision Schedule":"◷", Recommendations:"✦", "My Projects":"◇", "Coding Labs":"⌘", "Capstones":"♜", "ML Engineering Lab":"⌬", "Settings and Backups":"⚙"};
const trackColors = ["#43dbe9", "#ae92ff", "#5ce1b6", "#ffc36b", "#7f9cff"];
const navHref = (name, id="") => "#" + encodeURIComponent(name) + (id ? "/" + encodeURIComponent(id) : "");
const topicTitle = id => s.topic.find(t=>t.id===id)?.title || id;
const displayStatus = x => String(x||"pending").replaceAll("-"," ");
function meter(value,total,color="#43dbe9") {
  const n = total ? Math.max(0,Math.min(100,100*value/total)) : 0;
  return '<div class="meter" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="'+ Math.round(n) +'"><span style="width:'+ n + '%;background:'+color+'"></span></div>';
}
function ring(value,total,label) {
  const n=total?Math.max(0,Math.min(100,100*value/total)):0;
  return '<div class="ring" role="img" aria-label="'+esc(Math.round(n)+" percent "+label)+'" style="--ring:'+n+'%"><div><strong>'+Math.round(n)+'%</strong><small>'+esc(label)+'</small></div></div>';
}
function streak() {
  const days = new Set(s.activity.filter(r=>["session","attempt","note","revision","status"].includes(r.kind)).map(r=>{
    const d = new Date(r.at); return [d.getFullYear(),String(d.getMonth()+1).padStart(2,"0"),String(d.getDate()).padStart(2,"0")].join("-");
  }));
  const d=new Date(); const key=()=>[d.getFullYear(),String(d.getMonth()+1).padStart(2,"0"),String(d.getDate()).padStart(2,"0")].join("-");
  if(!days.has(key()))d.setDate(d.getDate()-1); let count=0;
  while(days.has(key())) {count++;d.setDate(d.getDate()-1);} return count;
}
const metricCard = (icon,label,value,foot,cls="") => '<article class="metric '+cls+'"><div class="metric-icon" aria-hidden="true">'+icon+'</div><div><small>'+esc(label)+'</small><div class="metric-value">'+esc(value)+'</div>'+foot+'</div></article>';
function studyTrend(i) {
  const w=600,h=180, pad=30;const values=i.daily.map(d=>d.study_minutes);const m=Math.max(4,...values);const points=values.map((v,k)=>[pad+(w-2*pad)*k/Math.max(1,values.length-1),h-pad-(h-2*pad)*v/m]);
  const path=points.map(p=>p.join(",")).join(" ");
  const line=points.length?'<polygon points="'+pad+','+(h-pad)+' '+path+' '+(w-pad)+','+(h-pad)+'" fill="url(#study-fill)"/><polyline points="'+path+'" fill="none" stroke="#42e7e7" stroke-width="3" stroke-linejoin="round"/>'+points.map((p,k)=>'<circle cx="'+p[0]+'" cy="'+p[1]+'" r="3" fill="#42e7e7"><title>'+esc(i.daily[k].day+': '+values[k]+' minutes')+'</title></circle>').join(''):'';
  return '<svg class="trend-svg" viewBox="0 0 '+w+' '+h+'" role="img" aria-label="Recorded study minutes per day"><defs><linearGradient id="study-fill" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#27d5dd" stop-opacity=".36"/><stop offset="1" stop-color="#27d5dd" stop-opacity="0"/></linearGradient></defs>'+[0,.25,.5,.75,1].map(x=>'<path d="M'+pad+' '+(h-pad-x*(h-2*pad))+' H'+(w-pad)+'" stroke="#34415e" stroke-width=".7"/><text x="0" y="'+(h-pad-x*(h-2*pad)+4)+'">'+Math.round(x*m)+'</text>').join('')+line+'<text x="'+pad+'" y="'+(h-8)+'">'+esc(i.first_day.slice(5))+'</text><text x="'+(w-60)+'" y="'+(h-8)+'">'+esc(i.last_day.slice(5))+'</text></svg>';
}
function insightsPanel(i) {
  if (!i) return "";
  const dayOpts = [7, 30, 90]
    .map((d) => opt(d, d + " days", d === insightDays))
    .join("");
  const maxMinutes = Math.max(1, ...i.daily.map((d) => d.study_minutes));
  const chart = '<div class="study-chart" role="img" aria-label="Study minutes by day; details in chart labels">' +
    i.daily.map((d) => {
      const height = Math.round(100 * d.study_minutes / maxMinutes);
      return '<span class="study-bar-wrap" title="' + esc(d.day + ": " + d.study_minutes + " study minutes") +
        '"><span class="study-bar" style="height:' + height + '%"></span></span>';
    }).join("") + '</div>';
  const trackRows = i.by_track.map((t) =>
    '<tr><td>' + esc(t.track) + '</td><td>' + t.completed + ' / ' + t.total +
    '</td><td>' + t.assessed + '</td></tr>'
  ).join("");
  const metrics = [
    ["Closed-session study time", i.study_minutes + " min"],
    ["Independent assessments", i.eligible_assessments],
    ["Practice assessments", i.practice_assessments],
    ["Auto-graded quiz accuracy", i.objective_accuracy === null ? "Not assessed" : pct(i.objective_accuracy)],
    ["Topics marked completed", i.topics_completed + " / 400"],
    ["Revisions due", i.revisions_due],
  ];
  return card("Study Insights (saved evidence)",
    '<label class="insights-select">Period<select name="insight-days">' + dayOpts + '</select></label>' +
    '<div class="grid">' + metrics.map(([name, val]) =>
      '<article><div class="insight-number">' + esc(val) + '</div><small>' + esc(name) + '</small></article>'
    ).join("") + '</div>' +
    '<h3>Daily study minutes</h3>' + chart +
    '<div class="wrap"><table><thead><tr><th>Track</th><th>Completed</th><th>Assessed topics</th></tr></thead><tbody>' +
    trackRows + '</tbody></table></div>' +
    '<details><summary>How these numbers are calculated</summary><p>' + esc(i.methodology) +
    '</p><p>Open sessions: ' + i.open_sessions +
    ' · Sessions over 12 hours excluded from study-time totals: ' + i.excluded_long_sessions +
    ' · Human-review questions awaiting evaluation: ' + i.human_review_questions +
    ' · Correlated quiz retakes: ' + i.correlated_quiz_retakes + '</p></details>'
  );
}
function dashboard(insights, recommendations=[]) {
  const i=insights; const completed=i.topics_completed; const total=s.topic.length;const next=recommendations[0];
  const recent=s.activity.slice().reverse().slice(0,3);
  const tracks=i.by_track.map((t,k)=>'<div class="track-row"><div><span class="track-dot" style="background:'+trackColors[k%5]+'"></span>'+esc(t.track)+'<span>'+t.completed+' / '+t.total+'</span></div>'+meter(t.completed,t.total,trackColors[k%5])+'</div>').join('');
  const academy=s.academy_summary||{};const loaded=new Set((s.resources||[]).filter(r=>r.kind==='lesson').map(r=>r.topic)).size;
  return '<section class="welcome-banner"><div><div class="eyebrow">YOUR PERSONAL AI/ML ACADEMY</div><h2>Welcome back, Learner! <span class="wave" aria-hidden="true">👋</span></h2><p>Learn, practise and build advanced AI/ML systems at your own pace.</p><a class="button primary" href="'+navHref('Curriculum')+'">Explore curriculum <span aria-hidden="true">→</span></a></div><img src="/dashboard-art.png" alt="" class="welcome-art"></section>'+firstRun()+
    '<div class="metric-grid">'+metricCard('🔥','Learning streak',streak()+(streak()===1?' day':' days'),'<small>Consecutive days with activity</small>','amber')+
    metricCard('▤','Completed topics',completed+' / '+total,meter(completed,total),'cyan')+
    metricCard('◎','Quiz accuracy',i.objective_accuracy===null?'Not assessed':pct(i.objective_accuracy),'<small>Independent quizzes · '+i.period_days+' days</small>','purple')+
    metricCard('◷','Study hours',(i.study_minutes/60).toFixed(1)+' hrs','<small>Closed sessions · '+i.period_days+' days</small>','blue')+'</div>'+
    '<div class="dashboard-middle"><section class="recommendation"><div class="panel-heading"><h2><span aria-hidden="true">✦</span> Adaptive recommendation</h2><span class="pill">Saved evidence</span></div><div class="recommend-content"><div class="recommend-icon" aria-hidden="true">✣</div><div>'+(next?'<small>Next up</small><h3>'+esc(topicTitle(next.topic))+'</h3><p>'+esc(next.reason)+'</p><span class="badge">'+esc(next.minutes)+' min</span><a class="button warm" href="'+navHref('My Learning',next.topic)+'">Start learning →</a>':'<h3>Start your learning journey</h3><p>Browse a topic or adjust your available study time to see recommendations.</p><a class="button warm" href="'+navHref('Recommendations')+'">Explore recommendations →</a>')+'</div></div></section>'+
    '<section class="recent-panel"><div class="panel-heading"><h2>◷ Recent activity</h2><a href="'+navHref('My Learning')+'">View learning →</a></div>'+(recent.length?'<ul class="activity-list">'+recent.map(r=>'<li><span class="activity-icon">'+(r.kind==='attempt'?'◎':r.kind==='note'?'✎':'▤')+'</span><div><strong>'+esc(displayStatus(r.kind))+' · '+link(r.topic)+'</strong><small>'+esc(dateText(r.at))+'</small></div></li>').join('')+'</ul>':'<div class="empty-state">No activity yet. Your saved sessions, notes and assessments will appear here.</div>')+'</section></div>'+
    '<div class="dashboard-bottom"><section><div class="panel-heading"><h2>▥ Learning activity</h2><label class="period-label"><span class="sr-only">Period</span><select name="insight-days">'+[7,30,90].map(d=>opt(d,d+' days',d===insightDays)).join('')+'</select></label></div><small>Recorded study minutes per day</small>'+studyTrend(i)+'</section><section><div class="panel-heading"><h2>▤ Topic progress</h2><small>'+completed+' / '+total+' topics</small></div><div class="track-layout">'+ring(completed,total,'Completed')+'<div class="track-list">'+tracks+'</div></div></section></div>'+
    '<section><div class="panel-heading"><h2>Academy inventory</h2><a href="'+navHref('Settings and Backups')+'">Manage content →</a></div><div class="grid compact-grid">'+[['Installed lessons',loaded+' / '+total],['Quiz questions',Object.values(academy.questions_by_topic||{}).reduce((a,b)=>a+b,0)],['Coding labs',academy.lab_count||0],['Capstones',academy.capstone_count||0]].map(([k,v])=>'<article><div class="big">'+esc(v)+'</div><small>'+esc(k)+'</small></article>').join('')+'</div></section>'+
    '<div class="dashboard-bottom">'+card('Open study sessions',list(s.activity.filter(r=>r.kind==='session'&&!r.ended).map(r=>link(r.topic)+' · '+esc(dateText(r.at))),'No open sessions.'))+card('Due for revision',list(s.topic.filter(t=>s.progress[t.id].due&&s.progress[t.id].due<=today()).map(t=>link(t.id)),'No revisions due.'))+'</div>'+
    card('Project deadlines',list(s.project.filter(p=>p.deadline&&!['archived','completed'].includes(p.status)).sort((a,b)=>a.deadline.localeCompare(b.deadline)).map(p=>'<a href="'+navHref('My Projects',p.id)+'">'+esc(p.title)+'</a> · '+esc(p.deadline)),'No active project deadlines.'))+'<details><summary>Study Insights · detailed evidence</summary>'+insightsPanel(i).replace('<label class="insights-select">Period<select name="insight-days">'+[7,30,90].map(d=>opt(d,d+' days',d===insightDays)).join('')+'</select></label>','')+'</details>';
}
function learning(materials) {
  const t = s.topic.find((t) => t.id === topicId),
    p = s.progress[topicId],
    hist = s.activity.filter((r) => r.topic === topicId).reverse(),
    open = hist.find((r) => r.kind === "session" && !r.ended);
  const controls = card(
      t.title,
      "<p>" +
        esc(t.track) +
        " · " +
        esc(p.status) +
        (p.completed ? " · Completed " + esc(dateText(p.completed)) : "") +
        "</p><p>" +
        (p.n
          ? "Estimated pass probability <strong>" +
            pct(p.mean) +
            "</strong> · 95% interval " +
            p.interval.map(pct).join("–") +
            " · " +
            p.n +
            " eligible attempts · " +
            esc(p.rubric)
          : "Mastery unknown · No eligible assessments") +
        "</p>" +
        form(
          "status",
          select(
            "status",
            "Learning status",
            statuses.map((k) => opt(k, k, k === p.status)).join(""),
          ),
          "Save status",
        ) +
        (open
          ? form(
              "end",
              '<input type="hidden" name="id" value="' + esc(open.id) + '">',
              "End session",
            )
          : form("session", input("body", "Session plan"), "Start session")) +
        form("note", area("body", "Learning note"), "Save note"),
    );
  const history = card(
      "Learning history",
      list(
        hist.map(
          (r) =>
            "<b>" +
            esc(r.kind) +
            "</b> · " +
            esc(dateText(r.at)) +
            " · " +
            esc(r.status || r.body || "") +
            (r.ended ? " · Ended " + esc(dateText(r.ended)) : "") +
            (r.kind === "revision" ? " · " + esc(r.due || "Completed") : "") +
            (r.kind === "attempt"
              ? " · " +
                esc(
                  r.score +
                    "/" +
                    r.possible +
                    " · " +
                    r.rubric +
                    " · " +
                    (r.eligible ? "Independent" : "Practice") +
                    " · " +
                    r.mistake +
                    " " +
                    r.correction,
                )
              : ""),
        ),
        "No history yet.",
      ),
    );
  const content = card(
      "Academy materials",
      list(
        materials.slice().sort((a,b)=>(a.kind==='lesson'?0:1)-(b.kind==='lesson'?0:1)).map(
          (r) =>
            '<details class="material-block" '+(r.kind==='lesson'?'open':'')+'><summary>' +
            esc(r.kind + " · " + r.title) +
            "</summary>" +
            formatLesson(r.body) +
            "</details>",
        ),
        "No academy materials imported for this topic.",
      ),
    );
  const same=s.topic.filter(x=>x.track===t.track), k=same.findIndex(x=>x.id===topicId);
  const prev=same[k-1], next=same[k+1];
  return '<div class="lesson-toolbar"><div class="lesson-title"><div class="eyebrow">'+esc(t.track)+' · '+esc(t.id)+'</div><h2>'+esc(t.title)+'</h2><span class="badge">'+esc(displayStatus(p.status))+'</span><span class="badge">'+esc((s.academy_summary.questions_by_topic||{})[topicId]||0)+' quiz questions</span></div><div class="lesson-actions">'+(prev?'<a class="button secondary" href="'+navHref('My Learning',prev.id)+'">← Previous</a>':'')+(next?'<a class="button primary" href="'+navHref('My Learning',next.id)+'">Next →</a>':'')+'<a class="button secondary" href="'+navHref('Assessments',topicId)+'">Take quiz</a></div></div><div class="topic-picker">'+topicSelect()+'</div><div class="lesson-layout"><div class="lesson-content">'+content+'</div><div class="lesson-side">'+controls+history+'</div></div>';
}
function catalog() {
  return (
    input("search", "Search by title, ID or track") +
    '<p id="count"></p><div id="catalog"></div>'
  );
}
function filterCatalog(value) {
  const topics = s.topic.filter((t) =>
    (t.id + " " + t.title + " " + t.track)
      .toLowerCase()
      .includes(value.toLowerCase()),
  );
  document.querySelector("#count").textContent = topics.length + " topics";
  document.querySelector("#catalog").innerHTML = topics.length ? '<div class="catalog-grid">'+topics.map(t=>'<article class="catalog-card"><div class="eyebrow">'+esc(t.track)+' · '+esc(t.id)+'</div><h3>'+link(t.id)+'</h3><span class="badge">'+esc(displayStatus(s.progress[t.id].status))+'</span></article>').join('')+'</div>' : '<p>No matches.</p>';
}

function renderInteractiveQuiz(quiz) {
  if (!quiz || !quiz.questions || !quiz.questions.length) {
    return card("Interactive Academy Quiz", "<p>No imported Academy quiz questions for " + esc(topicId) + " yet. Import bundled Academy content in Settings.</p>");
  }
  const first = quiz.questions[0];
  const result = lastQuizResult && lastQuizResult.topic===topicId && lastQuizResult.package===first.package && lastQuizResult.version===first.version ? lastQuizResult : null;
  const feedback = new Map((result?.feedback||[]).map(f=>[f.question_id,f]));
  let fields = '<input type="hidden" name="topic" value="' + esc(topicId) + '">' +
    '<input type="hidden" name="package" value="' + esc(first.package) + '">' +
    '<input type="hidden" name="version" value="' + esc(String(first.version)) + '">';
  const outcome = f=>!f?'unanswered':f.is_correct===true?'correct':f.is_correct===false?'incorrect':'human';
  const outcomeLabel = f=>!f?'Not submitted':f.is_correct===true?'Correct':f.is_correct===false?'Incorrect':'Human review';
  const nav = '<div class="question-nav" aria-label="Question navigation">'+quiz.questions.map((q,k)=>'<button type="button" class="question-jump '+(result?outcome(feedback.get(q.question_id)):'')+'" data-question-target="q-'+esc(q.question_id)+'" aria-label="Question '+(k+1)+(result?', '+outcomeLabel(feedback.get(q.question_id)):'')+'">'+(k+1)+'</button>').join('')+'</div>';
  for (const [index,q] of quiz.questions.entries()) {
    const isHuman = q.grading_mode === "rubric_human_review", f=feedback.get(q.question_id);
    fields += '<div class="quiz-item" id="q-'+esc(q.question_id)+'" tabindex="-1"><div class="question-top"><span class="badge">Question '+(index+1)+' / '+quiz.questions.length+'</span><span class="badge">'+esc(q.difficulty)+'</span><span class="badge '+(isHuman?'badge-human':'')+'">'+(isHuman?'Human review':'Auto-graded')+'</span>'+(result?'<span class="badge outcome-'+outcome(f)+'">'+outcomeLabel(f)+'</span>':'')+'</div><p class="question-prompt">'+esc(q.prompt)+'</p>'+(q.code_context?'<pre class="code-block"><code>'+esc(q.code_context)+'</code></pre>':'');
    if (q.choices && q.choices.length) {
      fields += '<fieldset class="choice-list" '+(result?'disabled':'')+'><legend>'+ (result?'Submitted answer':'Select answer')+'</legend>'+q.choices.map(c=>{
        const checked=f&&String(f.submitted_answer).trim().toUpperCase()===String(c[0]).toUpperCase();
        const correct=f&&f.grading_mode==='objective_auto'&&String(f.correct_answer).trim().toUpperCase()===String(c[0]).toUpperCase();
        return '<label class="choice '+(correct?'choice-correct':checked&&f.is_correct===false?'choice-incorrect':'')+'"><input type="radio" name="ans__'+esc(q.question_id)+'" value="'+esc(c[0])+'" '+(checked?'checked':'')+'><span>'+esc(c)+'</span>'+(correct?'<span class="choice-mark" aria-label="Correct answer">✓</span>':'')+'</label>';
      }).join('')+'</fieldset>';
    } else if (result) {
      fields += '<div class="review-answer"><small>Your submitted answer</small><p>'+esc(f?f.submitted_answer:'Not submitted')+'</p>'+(f&&f.grading_mode==='objective_auto'?'<small>Expected answer</small><p>'+esc(f.correct_answer)+'</p>':'')+'</div>';
    } else if (q.modality === "numerical") {
      fields += input("ans__" + q.question_id, "Numeric answer", "text", "", true);
    } else {
      fields += area("ans__" + q.question_id, "Your written engineering analysis");
    }
    if(f) fields+='<div class="question-explanation"><h3>✦ Explanation</h3>'+formatLesson(f.step_by_step_solution)+(f.common_mistakes?.length?'<p><b>Common mistake:</b> '+esc(f.common_mistakes[0])+'</p>':'')+'</div>';
    fields += '</div>';
  }
  let fbHtml = "";
  if (result) {
    const counts=[['Correct',result.auto_score,'correct'],['Incorrect',result.auto_possible-result.auto_score,'incorrect'],['Human review',result.human_review_count,'human'],['Not submitted',quiz.questions.length-result.feedback.length,'unanswered']];
    fbHtml = '<div class="feedback-box"><div class="result-top">'+ring(result.auto_score,result.auto_possible,'Objective score')+'<div><h3>Assessment summary</h3><p><b>Result:</b> '+esc(result.auto_score+'/'+result.auto_possible)+' submitted objective items</p><small>'+esc(result.anti_inflation_note)+'</small></div></div><div class="question-overview"><h3>Question overview</h3>'+counts.map(([label,n,k])=>'<div><span class="badge outcome-'+k+'">'+label+'</span><strong>'+n+'</strong></div>').join('')+'</div><button type="button" data-quiz-reset>Start new attempt</button></div>';
  }
  return '<div class="quiz-layout"><div>'+card("Interactive Academy Quiz ("+topicId+")", '<p class="muted">'+(result?'Review your submitted responses and explanations.':'Complete the questions below. Solutions are revealed only after submission.')+'</p>'+nav+(result?'<div class="quiz-review">'+fields+'</div>':form("quiz-submit", fields, "Submit quiz & reveal solutions")))+'</div><div class="quiz-sidebar">'+(fbHtml||card('Assessment summary','<p class="empty-state">Submit your answers to reveal scores and explanations.</p>'))+card('Topic','<h3>'+esc(topicTitle(topicId))+'</h3><a href="'+navHref('My Learning',topicId)+'">Return to lesson →</a>')+'</div></div>';
}

function renderLabsCard(labs, showAll=false) {
  const rel = (labs || []).filter((l) => !l.topic_ids.length || l.topic_ids.includes(topicId));
  const items = !showAll && rel.length ? rel : (labs || []);
  return card(
    "Offline Coding Laboratories",
    list(
      items.map((l) => {
        const dl = "/api/lab-download?package=" + encodeURIComponent(l.package) + "&version=" + encodeURIComponent(l.version) + "&lab_id=" + encodeURIComponent(l.lab_id);
        return '<b>' + esc(l.lab_id + " — " + l.title) + '</b> · <span class="badge">' + esc(l.status) + '</span> · ' +
          '<a href="' + dl + '" download>Download offline ZIP (starter + tests)</a>' +
          form("lab-progress",
            '<input type="hidden" name="package" value="' + esc(l.package) + '">' +
            '<input type="hidden" name="version" value="' + esc(String(l.version)) + '">' +
            '<input type="hidden" name="lab_id" value="' + esc(l.lab_id) + '">' +
            select("status", "Lab status", ["not-started", "downloaded", "tests-passed", "completed"].map((st) => opt(st, st, st === l.status)).join("")) +
            input("notes", "Local test notes", "text", l.progress_notes || ""),
            "Save lab status"
          );
      }),
      "No laboratories imported yet."
    )
  );
}

function renderCapstonesCard(capstones) {
  return card(
    "Academy Capstone Projects (Independent from Topic Mastery)",
    list(
      (capstones || []).map((cp) =>
        '<b>' + esc(cp.capstone_id + " — " + cp.title) + '</b> · ' + esc(cp.difficulty + " · " + cp.compute_tier) +
        '<p>Topics: ' + esc(cp.topic_ids.join(", ")) + '</p>' +
        form("capstone-project",
          '<input type="hidden" name="package" value="' + esc(cp.package) + '">' +
          '<input type="hidden" name="version" value="' + esc(String(cp.version)) + '">' +
          '<input type="hidden" name="capstone_id" value="' + esc(cp.capstone_id) + '">' +
          input("title", "Workspace title", "text", cp.capstone_id + ": " + cp.title, true),
          "Create Project Workspace from Capstone"
        )
      ),
      "No capstones imported yet."
    )
  );
}

function assessment() {
  return (
    card(
      "Record an assessment",
      form(
        "attempt",
        topicSelect() +
          input("score", "Points earned", "number", "", true) +
          input("possible", "Points possible", "number", "100", true) +
          input("threshold", "Pass threshold (%)", "number", "70", true) +
          input("rubric", "Rubric and version", "text", "Personal v1", true) +
          select(
            "eligible",
            "Assessment occasion",
            opt("yes", "Independent assessment") +
              opt("no", "Practice or repeated item"),
          ) +
          area("mistake", "Mistake") +
          area("correction", "Correction"),
        "Record assessment",
      ),
    ) +
    card(
      "Assessment history",
      list(
        s.activity
          .filter((r) => r.kind === "attempt")
          .reverse()
          .map(
            (r) =>
              link(r.topic) +
              " · " +
              esc(
                r.score +
                  "/" +
                  r.possible +
                  " · " +
                  r.rubric +
                  " · " +
                  dateText(r.at),
              ),
          ),
        "No attempts recorded.",
      ),
    )
  );
}
function revision() {
  return (
    form(
      "revision",
      topicSelect() +
        input("due", "Due date", "date", "", true) +
        input("body", "Reason"),
      "Schedule or defer",
    ) +
    list(
      s.topic
        .filter((t) => s.progress[t.id].due)
        .sort((a, b) =>
          s.progress[a.id].due.localeCompare(s.progress[b.id].due),
        )
        .map(
          (t) =>
            link(t.id) +
            " · " +
            esc(s.progress[t.id].due) +
            form(
              "revision",
              '<input type="hidden" name="topic" value="' +
                esc(t.id) +
                '"><input type="hidden" name="complete" value="yes">',
              "Complete review",
            ),
        ),
      "No scheduled revisions.",
    )
  );
}
function projects() {
  const p = s.project.find((p) => p.id === projectId);
  const fields = (v) =>
    input("title", "Project name", "text", v.title, true) +
    area("description", "Description", v.description) +
    area("objectives", "Objectives", v.objectives) +
    input("stack", "Technology stack", "text", v.stack) +
    select(
      "status",
      "Status",
      ["planned", "active", "completed", "archived"]
        .map((k) => opt(k, k, k === v.status))
        .join(""),
    ) +
    input("deadline", "Deadline", "date", v.deadline);
  const projectCards=s.project.map(x=>{const tasks=s.task.filter(t=>t.project===x.id), done=tasks.filter(t=>t.done).length;return '<article class="project-card"><span class="metric-icon">◇</span><div><h3><a href="'+navHref('My Projects',x.id)+'">'+esc(x.title)+'</a></h3><small>'+esc(x.stack||'Project workspace')+'</small><span class="badge">'+esc(x.status)+'</span>'+meter(done,tasks.length)+'<small>'+done+' / '+tasks.length+' tasks completed</small></div></article>';}).join('');
  let html = '<section class="welcome-banner project-hero"><div><div class="eyebrow">BUILD · EXPERIMENT · SHIP</div><h2>Your engineering workspace</h2><p>Manage projects, milestones, experiments and capstones in one place.</p><div class="hero-actions"><a class="button primary" href="#project-create" data-open-project>＋ New project</a><a class="button secondary" href="'+navHref('Coding Labs')+'">Start a lab</a><a class="button secondary" href="'+navHref('Capstones')+'">Plan capstone</a></div></div><img src="/workspace-art.png" alt="" class="welcome-art"></section><div class="metric-grid">'+metricCard('◇','Projects',s.project.length,'<small>Saved workspaces</small>','cyan')+metricCard('✓','Tasks completed',s.task.filter(t=>t.done).length+' / '+s.task.length,'<small>Across your projects</small>','purple')+metricCard('⚑','Milestones',s.milestone.filter(t=>t.done).length+' / '+s.milestone.length,'<small>Completed milestones</small>','amber')+metricCard('✎','Development entries',s.entry.length,'<small>Notes and experiments</small>','blue')+'</div>' + '<div class="dashboard-middle">'+card('Task checklist',s.task.length?'<ul class="activity-list">'+s.task.slice(0,5).map(t=>'<li><span class="activity-icon">'+(t.done?'✓':'○')+'</span><div><a href="'+navHref('My Projects',t.project)+'">'+esc(t.title)+'</a><small>'+esc(t.done?'Completed':'Open')+'</small></div></li>').join('')+'</ul>':'<p class="empty-state">Create a project to add your first task.</p>')+card('Milestone tracker',s.milestone.length?'<div class="milestone-list">'+s.milestone.slice(0,5).map(m=>'<div class="milestone-item"><span class="milestone-dot '+(m.done?'done':'')+'">'+(m.done?'✓':'○')+'</span><a href="'+navHref('My Projects',m.project)+'">'+esc(m.title)+'</a></div>').join('')+'</div>':'<p class="empty-state">Your project milestones will appear here.</p>')+'</div>' +card('Projects',projectCards?'<div class="project-grid">'+projectCards+'</div>':'<p class="empty-state">No projects yet. Create a workspace or choose a capstone below.</p>') +
    '<details id="project-create"><summary>Create a project</summary>'  +
    form("new-project", fields({}), "Create project") +
    "</details>";
  if (!p) return html;
  const tasks = s.task.filter((t) => t.project === p.id),
    ms = s.milestone.filter((m) => m.project === p.id),
    entries = s.entry.filter((e) => e.project === p.id);
  return (
    html +
    card(
      p.title,
      form("project", fields(p), "Save project") +
        (tasks.length
          ? tasks.filter((t) => t.done).length +
            " / " +
            tasks.length +
            " tasks complete"
          : "No tasks yet"),
    ) +
    card(
      "Milestones",
      form(
        "milestone",
        input("title", "Milestone", "text", "", true) +
          input("deadline", "Deadline", "date"),
        "Add milestone",
      ) +
        list(
          ms.map(
            (m) =>
              "<details><summary>" +
              esc(
                m.title +
                  " · " +
                  (m.done ? "completed" : "open") +
                  " · " +
                  (m.deadline || "No deadline"),
              ) +
              "</summary>" +
              form(
                "edit-milestone",
                '<input name="id" type="hidden" value="' +
                  esc(m.id) +
                  '">' +
                  input("title", "Milestone title", "text", m.title, true) +
                  input("deadline", "Deadline", "date", m.deadline) +
                  select(
                    "done",
                    "Status",
                    opt("false", "Open", !m.done) +
                      opt("true", "Completed", m.done),
                  ),
                "Save milestone",
              ) +
              "</details>",
          ),
          "No milestones.",
        ),
    ) +
    card(
      "Tasks",
      form(
        "task",
        input("title", "Task", "text", "", true) +
          select(
            "milestone",
            "Milestone",
            opt("", "None") + ms.map((m) => opt(m.id, m.title)).join(""),
          ) +
          input("deadline", "Deadline", "date"),
        "Add task",
      ) +
        list(
          tasks.map(
            (t) =>
              esc(
                t.title +
                  " · " +
                  (t.deadline || "No deadline") +
                  " · " +
                  (ms.find((m) => m.id === t.milestone)?.title ||
                    "No milestone"),
              ) +
              form(
                "edit-task",
                '<input name="id" type="hidden" value="' +
                  esc(t.id) +
                  '">' +
                  input("title", "Task title", "text", t.title, true) +
                  input("deadline", "Deadline", "date", t.deadline) +
                  select(
                    "milestone",
                    "Milestone",
                    opt("", "None") +
                      ms
                        .map((m) => opt(m.id, m.title, t.milestone === m.id))
                        .join(""),
                  ),
                "Save task",
              ) +
              form(
                "task-status",
                '<input type="hidden" name="id" value="' +
                  esc(t.id) +
                  '"><input type="hidden" name="done" value="' +
                  !t.done +
                  '">',
                t.done ? "Reopen task" : "Complete task",
              ),
          ),
          "No tasks yet.",
        ),
    ) +
    card(
      "Development history",
      form(
        "entry",
        select(
          "kind",
          "Entry type",
          ["note", "experiment", "error", "fix", "decision", "reference"]
            .map((k) => opt(k))
            .join(""),
        ) +
          area("body", "Details or reference URL") +
          select(
            "related",
            "Related error",
            opt("", "None") +
              entries
                .filter((e) => e.kind === "error")
                .map((e) => opt(e.id, e.body.slice(0, 65)))
                .join(""),
          ),
        "Add entry",
      ) +
        list(
          entries
            .slice()
            .reverse()
            .map(
              (e) =>
                esc(dateText(e.at) + " · " + e.kind) +
                " · " +
                (e.kind === "reference"
                  ? '<a target="_blank" rel="noreferrer" href="' +
                    esc(e.body) +
                    '">' +
                    esc(e.body) +
                    "</a>"
                  : esc(e.body)) +
                (e.related
                  ? " · Related: " +
                    esc(entries.find((x) => x.id === e.related)?.body)
                  : ""),
            ),
          "No entries.",
        ),
    ) +
    card(
      "Linked curriculum topics",
      form("link", topicSelect(), "Link topic") +
        list(
          s.project_topic
            .filter((x) => x.project === p.id)
            .map((x) => link(x.topic)),
          "No linked topics.",
        ),
    )
  );
}
function plot(bins) {
  return (
    '<svg viewBox="0 0 240 150" role="img" aria-label="Reliability plot. Horizontal predicted probability, vertical observed pass rate."><path d="M20 8 V130 H228 M20 130 L220 10" stroke="#78978c" fill="none"/>' +
    bins
      .map(
        (b) =>
          '<circle class="chart" cx="' +
          (20 + 200 * b.mean_pred) +
          '" cy="' +
          (130 - 120 * b.empirical_rate) +
          '" r="4"><title>' +
          esc(
            b.count +
              " rows: " +
              fmt(b.mean_pred) +
              " predicted, " +
              fmt(b.empirical_rate) +
              " observed",
          ) +
          "</title></circle>",
      )
      .join("") +
    '<text x="22" y="145">0</text><text x="160" y="145">Predicted → 1</text></svg>'
  );
}
async function lab() {
  const result = await api("run?id=" + encodeURIComponent(runId));
  let out =
    form(
      "lab",
      select(
        "recipe",
        "Experiment type",
        opt("benchmark", "Reproduce frozen synthetic benchmark") +
          opt("development", "Development feature comparison"),
      ) +
        select(
          "regularization",
          "Development L2 penalty",
          [0.5, 2, 10, 25].map((v) => opt(v, v, v === 2)).join(""),
        ),
      "Train experiment",
    ) +
    select(
      "runId",
      "Experiment",
      opt("reference", "Release benchmark", runId === "reference") +
        s.run
          .map((r) => opt(r.id, r.at + " · " + r.status, r.id === runId))
          .join(""),
    ) +
    '<div class="run-actions"><button data-refresh>Refresh</button><button data-report>Export run report</button></div>';
  if (!result.metrics)
    return (
      out +
      card(
        "Run status",
        esc(result.error || s.run.find((r) => r.id === runId)?.status),
      )
    );
  const m = result.manifest;
  const previousIds = [
    "reference",
    ...s.run.filter((r) => r.status === "finished").map((r) => r.id),
  ].filter((k) => k !== runId);
  let comparison = select(
    "compareId",
    "Compare with",
    opt("", "Choose a run") +
      previousIds
        .map((k) =>
          opt(
            k,
            k === "reference"
              ? "Release benchmark"
              : s.run.find((r) => r.id === k).at,
            k === comparisonId,
          ),
        )
        .join(""),
  );
  if (previousIds.includes(comparisonId)) {
    const other = await api("run?id=" + encodeURIComponent(comparisonId));
    const comparable =
      other.manifest.protocol === m.protocol &&
      other.manifest.seed === m.seed &&
      JSON.stringify(other.manifest.data_hashes) ===
        JSON.stringify(m.data_hashes);
    comparison += comparable
      ? "<p>Selected model Brier change (current minus comparison): " +
        fmt(
          result.metrics[m.candidate].brier_score -
            other.metrics[other.manifest.candidate].brier_score,
        ) +
        "</p>"
      : "<p>Different benchmark protocols or data; direct comparison unavailable.</p>";
  }
  const bars = Object.entries(result.metrics)
    .map(
      ([k, v]) =>
        "<li><span>" +
        esc(k) +
        '</span> <meter min="0" max="1" value="' +
        Number(v.roc_auc) +
        '"></meter> ' +
        fmt(v.roc_auc) +
        "</li>",
    )
    .join("");

  return (
    out +
    card("Run comparison", comparison) +
    card("ROC-AUC by model", '<ul class="model-bars">' + bars + "</ul>") +
    card(
      "Model comparison",
      "<p>" +
        esc(result.origin) +
        "</p><p>Selected on development: " +
        esc(m.candidate) +
        (result.development_only
          ? " · Exploratory selection, no promotion."
          : " · Paired Brier gain " +
            fmt(result.paired_brier_gain) +
            " (95% interval " +
            result.ci95.map(fmt).join(", ") +
            ").") +
        '</p><div class="wrap"><table><tr><th>Model</th><th>ROC-AUC</th><th>Average precision</th><th>Brier</th><th>Log-loss</th></tr>' +
        Object.entries(result.metrics)
          .map(
            ([k, v]) =>
              "<tr><td>" +
              esc(k) +
              "</td>" +
              ["roc_auc", "pr_auc", "brier_score", "log_loss"]
                .map((x) => "<td>" + fmt(v[x]) + "</td>")
                .join("") +
              "</tr>",
          )
          .join("") +
        "</table></div>",
    ) +
    card(
      "Calibration",
      plot(result.metrics[m.candidate].reliability_bins) +
        "<p>Points on the diagonal have matching predicted and observed pass rates.</p>",
    ) +
    card(
      "Algorithms",
      "Logistic regression combines weighted features into a log-odds score. Boosted shallow trees learn successive corrections. Platt calibration fits a sigmoid on separate calibration rows. Isotonic calibration fits a monotone mapping.",
    ) +
    "<details><summary>Run manifest, drift, subgroups and timings</summary><pre>" +
    esc(JSON.stringify(result, null, 2)) +
    "</pre></details>"
  );
}
function settings() {
  return (
    card(
      "Data and backups",
      "<p>" +
        esc(s.home) +
        "</p>" +
        form("backup", "", "Create backup") +
        form(
          "restore",
          select("name", "Snapshot", s.backups.map((n) => opt(n)).join("")),
          "Restore snapshot",
        ),
    ) +
    card(
      "Portable workspace",
      "<button data-export>Export JSON backup</button> " +
        "<button data-progress-csv>Export topic progress CSV</button>" +
        form(
          "import",
          input("file", "Workspace JSON", "file", "", true),
          "Preview import",
        ),
    ) +
    card(
      "Academy content",
      "<p>Install a cumulative Academy-only ZIP. Preview checks its integrity and coverage without saving changes. Your learning records remain separate.</p>" +
      form("academy-zip",
        input("package", "Package ID", "text", academyPackage(), true) +
        input("version", "New content version", "number", nextAcademyVersion(), true) +
        '<label>Academy ZIP<input name="file" type="file" accept=".zip,application/zip" required></label>',
        "Preview Academy ZIP") +
      form(
        "academy-sync",
        input("package", "Package ID", "text", academyPackage(), true) +
          input("version", "Version", "number", nextAcademyVersion(), true),
        "Import bundled Academy content",
      ) +
        form(
          "academy",
          input("file", "Academy manifest (mastery-academy/1 JSON)", "file", "", true),
          "Import JSON manifest",
        ) +
        list(
          s.academy.map((a) => esc(a.package + " · v" + a.version)),
          "No packages imported.",
        ),
    )
  );
}
async function render() {
  const seq = ++sequence;
  const [raw, id] = decodeURIComponent(location.hash.slice(1)).split("/");
  page = pages.includes(raw) ? raw : "Dashboard";
  if (id && ["My Learning","Assessments"].includes(page) && s.topic.some((t) => t.id === id))
    topicId = id;
  if (page === "My Projects" && id) projectId = id;
  document.querySelector("nav").innerHTML = pages
    .map(
      (k) =>
        "<a " +
        (page === k ? 'aria-current="page" ' : "") +
        'href="#' +
        encodeURIComponent(k) +
        '">' +
        '<span class="nav-icon" aria-hidden="true">'+navIcons[k]+'</span><span>'+k+'</span>' +
        "</a>",
    )
    .join("");
  let body;
  if (page === "Recommendations") {
    const rec = await api("recommend?budget=" + budget);
    body =
      form(
        "budget",
        input("budget", "Available minutes", "number", budget, true),
        "Update plan",
      ) +
      list(
        rec.map(
          (r) =>
            link(r.topic) + " · " + esc(r.reason) + " · " + r.minutes + " min",
        ),
        "No activity fits this budget.",
      );
  } else if (page === "Dashboard") {
    const [insight,recs] = await Promise.all([api("insights?days=" + insightDays),api("recommend?budget="+budget)]);
    body = dashboard(insight,recs);
  } else if (page === "ML Engineering Lab") body = await lab();
  else if (page === "My Learning") {
    const [mats, labs] = await Promise.all([
      api("materials?topic=" + encodeURIComponent(topicId)),
      api("labs"),
    ]);
    body = learning(mats) + renderLabsCard(labs);
  } else if (page === "Assessments") {
    const quiz = await api("quiz?topic=" + encodeURIComponent(topicId));
    body = '<div class="topic-picker">'+topicSelect()+'</div>'+renderInteractiveQuiz(quiz) + assessment();
  } else if (page === "My Projects") {
    const caps = await api("capstones");
    body = projects() + renderCapstonesCard(caps);
  } else if(page==='Coding Labs') {body='<section class="page-hero"><h2>Hands-on coding laboratories</h2><p>Download starter code and tests, run them locally, then record your results.</p></section>'+renderLabsCard(await api('labs'),true);}
  else if(page==='Capstones') {body='<section class="page-hero"><h2>Build your next capstone</h2><p>Explore the specifications and create an independent project workspace.</p></section>'+renderCapstonesCard(await api('capstones'));}
  else
    body = {
      Dashboard: dashboard,
      Curriculum: catalog,
      "Revision Schedule": revision,
      "Settings and Backups": settings,
    }[page]();
  if (seq !== sequence) return;
  main.dataset.page=page;
  main.innerHTML = '<h1 class="page-title">' + esc(page) + '</h1>' + body;
  if (page === "Curriculum") {const q=document.querySelector('#global-query').value; const search=main.querySelector('input[name=search]'); if(search) search.value=q; filterCatalog(q);}
  if(page==='My Learning') {
    main.querySelectorAll('.lesson-md').forEach(md=>{
      const nodes=Array.from(md.children); let section=null;
      for(const node of nodes) {if(/^H[2-3]$/.test(node.tagName)||!section){section=document.createElement('div');section.className='lesson-section';md.append(section);}section.append(node);}
    });
  }
  // Typeset only after escaped Academy markup is in the DOM; never fetch third-party assets.
  if (window.AcademyRenderer) {
    window.AcademyRenderer.typeset(main).catch((e) => {
      notice.textContent = "Some mathematical notation could not be rendered: " + e.message;
    });
  }
}
async function refresh() {
  s = await api("state");
  await render();
}
// Clear pop-up messages after 6 seconds so they stop covering the page.
let noticeTimer;
new MutationObserver(() => {
  clearTimeout(noticeTimer);
  if (notice.textContent) noticeTimer = setTimeout(() => { notice.textContent = ""; }, 6000);
}).observe(notice, { childList: true });
function error(e) {
  notice.textContent = e.message;
}
window.addEventListener("hashchange", () => render().then(()=>window.scrollTo(0,0)).catch(error));
main.addEventListener("input", (e) => {
  if (e.target.name === "search") filterCatalog(e.target.value);
});
main.addEventListener("change", (e) => {
  if (e.target.name === "topic" && !e.target.closest("form"))
    location.hash = navHref(page === "Assessments" ? "Assessments" : "My Learning", e.target.value);
  if (e.target.name === "insight-days") {
    insightDays = Number(e.target.value);
    render().catch(error);
  }
  if (e.target.name === "compareId") {
    comparisonId = e.target.value;
    render().catch(error);
  }
  if (e.target.name === "runId") {
    runId = e.target.value;
    render().catch(error);
  }
});
main.addEventListener("click", async (e) => {
  try {
    const jump=e.target.closest('[data-question-target]');if(jump){const target=document.getElementById(jump.dataset.questionTarget);target?.focus({preventScroll:true});target?.scrollIntoView({block:'start'});return;}
    if(e.target.closest('[data-quiz-reset]')){lastQuizResult=null;await render();window.scrollTo(0,0);return;}
    const openProject=e.target.closest('[data-open-project]'); if(openProject){e.preventDefault(); const d=main.querySelector('#project-create');if(d){d.open=true;d.scrollIntoView({block:'start'});d.querySelector('input')?.focus();}return;}
    if (e.target.hasAttribute("data-refresh")) await refresh();
    if (e.target.hasAttribute("data-progress-csv")) {
      const response = await fetch("/api/progress-csv");
      if (!response.ok) throw Error("Could not export progress CSV");
      const url = URL.createObjectURL(await response.blob());
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "adaptive-learning-progress.csv";
      anchor.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    if (
      e.target.hasAttribute("data-export") ||
      e.target.hasAttribute("data-report")
    ) {
      const report = e.target.hasAttribute("data-report");
      const a = document.createElement("a"),
        url = URL.createObjectURL(
          new Blob(
            [
              JSON.stringify(
                await api(
                  report ? "run?id=" + encodeURIComponent(runId) : "export",
                ),
              ),
            ],
            { type: "application/json" },
          ),
        );
      a.href = url;
      a.download = report
        ? "experiment-" + runId + ".json"
        : "adaptive-workspace.json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
  } catch (err) {
    error(err);
  }
});
main.addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target,
    button = f.querySelector("button");
  button.disabled = true;
  try {
    let a = f.dataset.action,
      d = Object.fromEntries(new FormData(f));
    if (a === "academy-zip") {
      const selected = new FormData(f);
      async function upload(mode) {
        const body = new FormData();
        for (const [key, value] of selected) body.append(key, value);
        body.set("mode", mode);
        const res = await fetch("/api/academy-zip", {
          method: "POST", headers: {"X-CSRF-Token": s.token}, body
        });
        const result = await res.json();
        if (!res.ok) throw Error(result.error || "Academy upload failed");
        return result;
      }
      const preview = await upload("preview");
      if (!confirm(`Install ${preview.package} v${preview.version}? ${preview.lessons} lessons, ${preview.questions} questions, ${preview.labs} labs, ${preview.capstones} capstones. Existing learning history is retained.`)) return;
      const result = await upload("install");
      notice.textContent = "Academy " + result.status + ": v" + result.version;
      await refresh();
      return;
    }
    if (a === "budget") {
      const n = Number(d.budget);
      if (!Number.isInteger(n) || n < 1 || n > 1440)
        throw Error("Choose 1–1440 minutes");
      budget = n;
      await render();
      return;
    }
    if (["status", "note", "session"].includes(a)) d.topic = topicId;
    if (a === "attempt") d.eligible = d.eligible === "yes";
    if (a === "revision" && d.complete) d.complete = true;
    if (
      ["project", "milestone", "task", "task-status", "entry", "link"].includes(
        a,
      )
    )
      d.project = projectId;
    if (a === "project")
      d.version = s.project.find((x) => x.id === projectId).version;
    if (a === "task-status" || a === "edit-milestone")
      d.done = d.done === "true";
    if (a === "edit-task" || a === "edit-milestone") {
      d.project = projectId;
      d.original = s[a === "edit-task" ? "task" : "milestone"].find(
        (x) => x.id === d.id,
      );
    }
    if (a === "new-project") a = "project";
    if (a === "academy-sync" || a === "lab-progress" || a === "capstone-project") {
      d.version = Number(d.version);
    }
    if (a === "quiz-submit") {
      const answers = {};
      for (const [k, v] of Object.entries(d)) {
        if (k.startsWith("ans__") && String(v).trim() !== "") answers[k.slice(5)] = v;
      }
      d = { topic: d.topic, package: d.package, version: Number(d.version), answers };
      const res = await api("quiz-submit", d, crypto.randomUUID());
      lastQuizResult = res;
      notice.textContent = "Quiz submitted: " + res.auto_score + "/" + res.auto_possible + " objective";
      await refresh();
      window.scrollTo(0,0);
      return;
    }
    if (
      a === "restore" &&
      !confirm(
        "Restore this snapshot? A backup of current records will be saved first.",
      )
    )
      return;
    if (a === "academy" || a === "import") {
      const parsed = JSON.parse(await d.file.text());
      d = a === "academy" ? parsed : { bundle: parsed };
      if (a === "import") {
        const counts = await api("preview", d);
        if (!confirm("Merge validated records? " + JSON.stringify(counts)))
          return;
      }
    }
    const payload = JSON.stringify(d);
    if (f._payload !== payload) {
      f._payload = payload;
      f._key = crypto.randomUUID();
    }
    const result = await api(a, d, f._key);
    if (a === "project") {
      projectId = result;
      location.hash = "My%20Projects/" + result;
    }
    if (a === "lab") runId = result;
    notice.textContent = "Saved";
    await refresh();
  } catch (err) {
    error(err);
  } finally {
    button.disabled = false;
  }
});
document.querySelector('#global-search').addEventListener('submit',e=>{e.preventDefault();if(page==='Curriculum'){const q=document.querySelector('#global-query').value;main.querySelector('input[name=search]').value=q;filterCatalog(q);}else location.hash=navHref('Curriculum');});
const menuToggle=document.querySelector('.menu-toggle');
menuToggle.addEventListener('click',()=>{const open=document.body.classList.toggle('nav-open');menuToggle.setAttribute('aria-expanded',String(open));});
document.querySelector('nav').addEventListener('click',()=>{document.body.classList.remove('nav-open');menuToggle.setAttribute('aria-expanded','false');});
refresh().catch(error);
