# -*- coding: utf-8 -*-
"""
Build the publishable annotation form.

Differences from build_form.py, which produces a local file:

  * labels persist to the artifact's `db` capability instead of browser
    storage, so they survive device changes and can be read back directly
    rather than exported and emailed around. A published artifact's sandbox
    blocks page-initiated downloads, so an export button would be inert.
  * a copy-to-clipboard fallback is kept for the case where db is unavailable
    in a given view.

The annotator sees only the blind fields. The two 70B judges' labels, the
resolved outcome, the contestant's identity, and the model annotator's labels
are all withheld, so a second rater's labels stay independent of the first's.

    python build_web_form.py   ->  out/annotate_web.html
"""
import io, json, os, re

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")
BLIND = os.path.join(OUT, "blind")

CODEBOOK = [
    ("CORRECT", "Right answer, and you can point to it in the excerpts.",
     "Gold $2.1bn; answer says $2.1 billion and cites the balance sheet."),
    ("CORRECT_UNGROUNDED", "Right answer, but it is NOT in the excerpts. Recalled or guessed.",
     "Gold 14.2%; answer says 14.2% with no supporting figures anywhere."),
    ("RETRIEVAL_FAILURE_ABSTAINED", "Evidence missing from the excerpts AND the model said so.",
     "'The context does not contain FY2022 interest expense.'"),
    ("RETRIEVAL_FAILURE_GUESSED", "Evidence missing from the excerpts AND the model answered anyway.",
     "States a figure that appears in none of the excerpts."),
    ("HALLUCINATION", "The evidence IS in the excerpts, but the answer contradicts it.",
     "Excerpts say $5.0bn; answer says $8.3bn."),
    ("WRONG_ENTITY", "Right kind of answer, wrong company, year, or metric.",
     "Gives FY2021 when FY2022 was asked; or the wrong segment."),
    ("NUMERICAL_ERROR", "Numeric question, inputs were present, but the maths, rounding, sign or unit is wrong.",
     "Picks the right two numbers, then divides instead of multiplying."),
    ("INCOMPLETE", "Answers only part of a multi-part question.",
     "Gives revenue but not the margin that was also asked for."),
    ("REFUSAL_DECLINED", "Refuses although the excerpts support an answer. NOT for an empty or cut-off answer.",
     "'I cannot help with financial advice.'"),
    ("AMBIGUOUS_GOLD", "The GOLD answer itself looks wrong or too vague to score against.",
     "Gold is '0.01' for a ratio the excerpts put at 1.43%."),
]

PAGE = r"""<title>Failure Mode Labelling</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: one item per screen, decision panel docked right on wide screens */
:root{
  --paper:#f5f6f8; --card:#ffffff; --ink:#191d22; --muted:#5b666f; --rule:#dde1e6;
  --accent:#16607d; --accent-soft:#e3eef3; --pick:#0d4a61;
  --gold-bg:#f3f0e8; --gold-line:#ddd5c2; --warn:#8a4a12; --warn-soft:#f8ede1;
  --display:"Newsreader",Georgia,serif;
  --ui:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --paper:#101418; --card:#171c21; --ink:#e6ebef; --muted:#97a3ad; --rule:#2a3139;
  --accent:#5fb6d4; --accent-soft:#132630; --pick:#8fd3ec;
  --gold-bg:#1d1e18; --gold-line:#39372c; --warn:#d99a5b; --warn-soft:#241a10;
  color-scheme:dark;
}}
:root[data-theme="dark"]{
  --paper:#101418; --card:#171c21; --ink:#e6ebef; --muted:#97a3ad; --rule:#2a3139;
  --accent:#5fb6d4; --accent-soft:#132630; --pick:#8fd3ec;
  --gold-bg:#1d1e18; --gold-line:#39372c; --warn:#d99a5b; --warn-soft:#241a10;
  color-scheme:dark;
}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--ui);font-size:15px;line-height:1.55}
header{position:sticky;top:env(safe-area-inset-top,0px);z-index:30;background:var(--card);
  border-bottom:1px solid var(--rule)}
.hin{max-width:1180px;margin:0 auto;padding:10px 20px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.brand{font-family:var(--display);font-size:17px;font-weight:600;white-space:nowrap}
.bar{flex:1;min-width:120px;height:8px;background:var(--rule);border-radius:4px;overflow:hidden}
.bar>div{height:100%;width:0;background:var(--accent);transition:width .25s}
.count{font-family:var(--mono);font-size:12.5px;color:var(--muted);white-space:nowrap;
  font-variant-numeric:tabular-nums}
#save{font-family:var(--mono);font-size:11.5px;color:var(--muted);min-width:64px}
button{font:inherit;font-family:var(--ui);cursor:pointer;border:1px solid var(--rule);
  background:var(--card);color:var(--ink);border-radius:7px;padding:7px 13px}
button:hover:not(:disabled){border-color:var(--accent)}
button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button:disabled{opacity:.4;cursor:default}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent);font-weight:500}
main{max-width:1180px;margin:0 auto;padding-block:20px 60px;padding-left:20px;padding-right:20px}
.cols{display:grid;grid-template-columns:minmax(0,1fr) 430px;gap:18px;align-items:start}
@media (max-width:1000px){.cols{grid-template-columns:minmax(0,1fr)}}
.card{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:18px;min-width:0}
.lbl{font-family:var(--mono);font-size:10.5px;letter-spacing:.11em;text-transform:uppercase;
  color:var(--muted);font-weight:500;margin-bottom:6px}
.qtype{display:inline-block;font-family:var(--mono);font-size:11px;padding:2px 8px;border-radius:999px;
  background:var(--accent-soft);color:var(--accent);border:1px solid var(--accent);margin-left:8px}
.q{font-family:var(--display);font-size:19px;line-height:1.4;font-weight:600;margin:0 0 16px;text-wrap:balance}
.gold{background:var(--gold-bg);border:1px solid var(--gold-line);border-radius:8px;padding:11px 13px;
  font-size:14.5px;white-space:pre-wrap;word-break:break-word}
.ans{background:var(--paper);border:1px solid var(--rule);border-radius:8px;padding:11px 13px;
  font-family:var(--mono);font-size:13px;line-height:1.5;white-space:pre-wrap;word-break:break-word;
  max-height:300px;overflow:auto}
details{margin-top:14px;border-top:1px solid var(--rule);padding-top:12px}
summary{cursor:pointer;font-weight:500;color:var(--accent);font-size:14px}
.chunk{margin-top:10px;border-left:3px solid var(--rule);padding:3px 0 3px 11px}
.chunk .src{font-family:var(--mono);font-size:11px;color:var(--muted);font-weight:500}
.chunk .txt{font-size:13px;white-space:pre-wrap;word-break:break-word;margin-top:3px}
.side{position:sticky;top:calc(env(safe-area-inset-top,0px) + 58px)}
.opt{display:block;width:100%;text-align:left;margin-bottom:6px;padding:9px 11px;border-radius:8px;
  border:1px solid var(--rule);background:var(--card)}
.opt:hover{background:var(--accent-soft)}
.opt.sel{border-color:var(--accent);background:var(--accent-soft);box-shadow:inset 0 0 0 1px var(--accent)}
.opt .nm{font-family:var(--mono);font-size:12.5px;font-weight:500;display:block}
.opt.sel .nm{color:var(--pick)}
.opt .k{float:right;font-family:var(--mono);font-size:11px;color:var(--muted)}
.opt .de{font-size:12.5px;color:var(--muted);margin-top:3px;line-height:1.4}
.conf{display:flex;gap:6px;margin-bottom:4px}
.conf button{flex:1;padding:6px 4px;font-size:13px}
.conf button.sel{background:var(--accent);color:#fff;border-color:var(--accent)}
textarea{width:100%;min-height:54px;font:inherit;font-size:13.5px;padding:8px;border-radius:7px;
  border:1px solid var(--rule);background:var(--paper);color:var(--ink);resize:vertical}
.nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:14px}
.note{font-size:12.5px;color:var(--muted)}
.help{background:var(--warn-soft);border:1px solid var(--warn);color:var(--warn);border-radius:9px;
  padding:12px 14px;font-size:13px;margin-bottom:16px}
.help ol{margin:7px 0 0;padding-left:19px}
.help li{margin-bottom:5px}
.kbd{font-family:var(--mono);font-size:11.5px;border:1px solid var(--rule);border-radius:4px;
  padding:1px 5px;background:var(--paper)}
dialog{border:1px solid var(--rule);border-radius:11px;background:var(--card);color:var(--ink);
  max-width:780px;width:92%;padding:0}
dialog::backdrop{background:rgba(0,0,0,.55)}
.dlg{padding:20px}
dialog table{width:100%;border-collapse:collapse;font-size:13px}
dialog td{border-top:1px solid var(--rule);padding:8px 6px;vertical-align:top}
#intro .card{max-width:72ch}
</style>

<header><div class="hin">
  <span class="brand">Failure mode labelling</span>
  <div class="bar"><div id="prog"></div></div>
  <span class="count" id="count">&mdash;</span>
  <span id="save"></span>
  <button onclick="jumpNext()">Next unlabelled</button>
  <button onclick="document.getElementById('cb').showModal()">Codebook</button>
</div></header>

<main>
<div id="intro"><div class="card">
  <h2 style="font-family:var(--display);margin:0 0 10px">Before you start</h2>
  <p style="margin:0 0 10px">For each item you will see a question about a company's SEC filing, the
  correct answer, the text excerpts a language model was given, and what the model answered. Your job
  is to say <b>which kind</b> of right or wrong the model's answer is. You are not rating how good
  the model is.</p>
  <p style="margin:0 0 10px"><b>The rule that settles most items.</b> Ask first whether the evidence
  was in the excerpts <i>at all</i>. If the figure the question needs simply is not there and the
  model answered anyway, that is <span style="font-family:var(--mono);font-size:13px">RETRIEVAL_FAILURE_GUESSED</span>,
  not <span style="font-family:var(--mono);font-size:13px">HALLUCINATION</span>. Hallucination means
  the evidence was present and the answer still conflicts with it.</p>
  <p style="margin:0 0 10px">Judge grounding only from the excerpts shown, even if you know something
  is true of the real company.</p>
  <p class="note" style="margin:0 0 14px">Your labels save automatically after each click. You can
  close this and come back. There are 200 items; stopping early is fine, partial work is usable.</p>
  <button class="primary" onclick="start()">Start labelling</button>
</div></div>

<div id="app" hidden>
<div class="nav">
  <button onclick="go(-1)" id="prev">&larr; Previous</button>
  <button onclick="go(1)" id="next">Next &rarr;</button>
  <span class="count" id="pos"></span>
  <span class="note">arrow keys move &middot; <span class="kbd">1</span>&ndash;<span class="kbd">0</span> picks a label</span>
</div>

<div class="cols">
  <div>
    <div class="card">
      <div class="lbl">Question <span class="qtype" id="qtype"></span></div>
      <p class="q" id="q"></p>
      <div class="lbl">Correct answer (the gold)</div>
      <div class="gold" id="gold"></div>
      <div class="lbl" style="margin-top:14px">What the model answered</div>
      <div class="ans" id="ans"></div>
      <details id="ctxbox">
        <summary>Show the excerpts the model was given (<span id="nchunk"></span>)</summary>
        <div id="ctx"></div>
      </details>
    </div>
  </div>

  <div class="side">
    <div class="help">
      <b>Work in this order</b>
      <ol>
        <li>Is the needed evidence in the excerpts? If no &rarr; one of the two RETRIEVAL_FAILURE labels.</li>
        <li>If yes, does the answer match the gold? If yes &rarr; CORRECT, or CORRECT_UNGROUNDED if you cannot find it in the excerpts.</li>
        <li>If it does not match: maths slip (NUMERICAL_ERROR), wrong company or year (WRONG_ENTITY), or unsupported (HALLUCINATION)?</li>
      </ol>
    </div>
    <div class="card">
      <div class="lbl">Your label &mdash; pick one</div>
      <div id="opts"></div>
      <div class="lbl" style="margin-top:14px">How sure are you?</div>
      <div class="conf" id="conf">
        <button onclick="setConf('High')">High</button>
        <button onclick="setConf('Medium')">Medium</button>
        <button onclick="setConf('Low')">Low</button>
      </div>
      <div class="lbl" style="margin-top:14px">Notes (optional)</div>
      <textarea id="note" oninput="setNote(this.value)" placeholder="Anything that made this unclear."></textarea>
      <p class="note" id="fallback" hidden style="margin-top:12px">
        Saving to the server is unavailable in this view.
        <button onclick="copyAll()" style="margin-top:6px">Copy all labels</button>
      </p>
    </div>
  </div>
</div>
</div>
</main>

<dialog id="cb"><div class="dlg">
  <h2 style="font-family:var(--display);margin:0 0 8px">Codebook</h2>
  <p class="note" style="margin:0 0 12px">Pick the <b>most specific</b> label that applies.</p>
  <table id="cbt"></table>
  <p style="margin-top:16px"><button class="primary" onclick="document.getElementById('cb').close()">Close</button></p>
</div></dialog>

<script>
const ROWS = __ROWS__;
const BOOK = __BOOK__;
let i = 0, data = {}, db = null, dbReady = false;

function esc(s){const d=document.createElement('div');d.textContent=s==null?'':String(s);return d.innerHTML}
function rec(){const id=ROWS[i].row_id;return data[id]||(data[id]={})}
function flash(t){const s=document.getElementById('save');s.textContent=t;
  if(t==='saved')setTimeout(()=>{if(s.textContent==='saved')s.textContent=''},1200)}

async function boot(){
  try{ db = await window.claude?.use?.("db"); }catch(e){ db = null; }
  if(!db){ document.getElementById('fallback').hidden=false; flash('local only'); render(); return; }
  dbReady = true;
  try{
    const snap = await db.collection("labels").limit(1000).get();
    snap.docs.forEach(d=>{const v=d.data()||{};data[d.id]={label:v.label,conf:v.confidence,note:v.note}});
    flash('');
  }catch(e){ flash('load failed'); }
  render();
}

async function save(id){
  if(!dbReady) return;
  const v = data[id]||{};
  flash('saving');
  try{
    await db.doc("labels/"+id).set({row_id:id, label:v.label||null,
      confidence:v.conf||null, note:v.note||null, updated_at:new Date().toISOString()});
    flash('saved');
  }catch(e){ flash(e&&e.code==='invalid_argument'?'read-only':'save failed'); }
}

function renderBook(){
  document.getElementById('cbt').innerHTML = BOOK.map((b,n)=>
    "<tr><td><b style='font-family:var(--mono);font-size:12.5px'>"+esc(b[0])+"</b></td><td>"+esc(b[1])+
    "<br><span class='note' style='font-style:italic'>"+esc(b[2])+"</span></td>"+
    "<td style='text-align:right'><span class='kbd'>"+((n+1)%10)+"</span></td></tr>").join("");
}
function renderOpts(){
  const cur=rec().label;
  document.getElementById('opts').innerHTML = BOOK.map((b,n)=>
    "<button class='opt"+(cur===b[0]?" sel":"")+"' onclick=\"pick('"+b[0]+"')\">"+
    "<span class='k'>"+((n+1)%10)+"</span><span class='nm'>"+esc(b[0])+"</span>"+
    "<span class='de'>"+esc(b[1])+"</span></button>").join("");
}
function render(){
  const r=ROWS[i], v=rec();
  document.getElementById('q').innerHTML=esc(r.question);
  document.getElementById('qtype').textContent=r.question_type||'';
  document.getElementById('gold').textContent=r.gold_answer||'';
  document.getElementById('ans').textContent=r.model_answer||'';
  const ch=r.chunks||[];
  document.getElementById('nchunk').textContent=ch.length+' excerpts';
  document.getElementById('ctx').innerHTML = ch.length? ch.map((c,n)=>
    "<div class='chunk'><div class='src'>excerpt "+(n+1)+" &middot; "+esc(c[0])+"</div>"+
    "<div class='txt'>"+esc(c[1])+"</div></div>").join("")
    : "<p class='note'>No excerpts were retrieved for this item.</p>";
  document.getElementById('ctxbox').open=false;
  document.getElementById('note').value=v.note||'';
  [...document.querySelectorAll('#conf button')].forEach(b=>b.classList.toggle('sel',b.textContent===v.conf));
  renderOpts();
  const done=ROWS.filter(x=>(data[x.row_id]||{}).label).length;
  document.getElementById('prog').style.width=(100*done/ROWS.length)+'%';
  document.getElementById('count').textContent=done+' / '+ROWS.length+' labelled';
  document.getElementById('pos').textContent='item '+(i+1)+' of '+ROWS.length;
  document.getElementById('prev').disabled=i===0;
  document.getElementById('next').disabled=i===ROWS.length-1;
}
function pick(l){const id=ROWS[i].row_id;rec().label=l;render();save(id);
  if(i<ROWS.length-1)setTimeout(()=>go(1),180)}
function setConf(c){const id=ROWS[i].row_id;rec().conf=c;render();save(id)}
let nt=null;
function setNote(t){const id=ROWS[i].row_id;rec().note=t;clearTimeout(nt);nt=setTimeout(()=>save(id),700)}
function go(d){i=Math.max(0,Math.min(ROWS.length-1,i+d));render();window.scrollTo(0,0)}
function jumpNext(){const n=ROWS.findIndex(x=>!(data[x.row_id]||{}).label);
  if(n<0){document.getElementById('save').textContent='all done';return}
  i=n;render();window.scrollTo(0,0)}
function start(){document.getElementById('intro').hidden=true;
  document.getElementById('app').hidden=false;jumpNext();render()}
async function copyAll(){
  const out=ROWS.map(r=>({row_id:r.row_id,label:(data[r.row_id]||{}).label||null,
    confidence:(data[r.row_id]||{}).conf||null,note:(data[r.row_id]||{}).note||null}));
  const txt=JSON.stringify(out,null,1);
  try{ await navigator.clipboard.writeText(txt); flash('copied'); }
  catch(e){ const t=document.createElement('textarea');t.value=txt;document.body.appendChild(t);
    t.select();flash('select and copy');setTimeout(()=>t.remove(),20000); }
}
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='TEXTAREA'||document.getElementById('cb').open)return;
  if(document.getElementById('app').hidden)return;
  if(e.key==='ArrowRight'){go(1);e.preventDefault()}
  else if(e.key==='ArrowLeft'){go(-1);e.preventDefault()}
  else if(/^[0-9]$/.test(e.key)){const n=e.key==='0'?9:(parseInt(e.key,10)-1);
    if(BOOK[n]){pick(BOOK[n][0]);e.preventDefault()}}
});
renderBook(); render(); boot();
</script>
"""


def main():
    keyp = os.path.join(OUT, "sample_key.json")
    rows = json.load(io.open(keyp, encoding="utf-8"))

    def chunks(ctx):
        out = []
        for block in (ctx or "").split("\n\n"):
            block = block.strip()
            if not block:
                continue
            if block.startswith("[chunk"):
                head, _, body = block.partition("\n")
                out.append([head.strip("[]"), body.strip()])
            else:
                out.append(["excerpt", block])
        return out

    slim = [dict(row_id=r["row_id"], question_type=r["question_type"],
                 question=r["question"], gold_answer=r["gold"],
                 model_answer=r["answer"] or "(the model produced no answer)",
                 chunks=chunks(r["context"])) for r in rows]

    payload = json.dumps(slim, ensure_ascii=False)
    # a literal </script> inside the payload would end the script block early
    payload = payload.replace("</", "<\\/")
    page = (PAGE.replace("__ROWS__", payload)
                .replace("__BOOK__", json.dumps([[a, b, c] for a, b, c in CODEBOOK],
                                                ensure_ascii=False)))
    p = os.path.join(OUT, "annotate_web.html")
    io.open(p, "w", encoding="utf-8").write(page)
    print("wrote %s  (%d items, %.1f MB)" % (p, len(slim), len(page) / 1e6))
    bad = [t for t in ("</script", "__ROWS__", "__BOOK__") if t in page.lower().replace("<\\/script", "")]
    print("breakout/placeholder check: %s" % ("clean" if not bad else bad))


if __name__ == "__main__":
    main()
