# -*- coding: utf-8 -*-
"""
Build a self-contained offline annotation form, one HTML file per annotator.

Why not the spreadsheet: a 200-row sheet with 9-kilobyte context cells is
miserable to work through, and an annotator who has to scroll a wrapped cell to
read eight chunks will skim them. This form shows one cell at a time, puts the
label definitions next to the buttons so nobody has to hold ten categories in
their head, and saves after every click.

It is a single file with the data embedded. No install, no server, no network:
double-click and it opens in a browser. Nothing leaves the machine until the
annotator presses Export, which downloads a JSON file they send back.

    python build_form.py          # writes out/annotate_A.html, out/annotate_B.html

Row order per annotator matches build_sample.py's workbook sheets, so the two
instruments are interchangeable and a part-finished spreadsheet can be swapped
for the form without renumbering anything.
"""
import json, io, os, random, html

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")
SEED = 20260103

CODEBOOK = [
    ("CORRECT", "CORRECT", "Right answer, and you can point to it in the chunks.",
     "Gold $2.1bn; answer says $2.1 billion and cites the balance sheet."),
    ("CORRECT_UNGROUNDED", "CORRECT", "Right answer, but it is NOT in the chunks. Recalled or guessed.",
     "Gold 14.2%; answer says 14.2% with no supporting figures anywhere."),
    ("RETRIEVAL_FAILURE_ABSTAINED", "RETRIEVAL_FAILURE",
     "The evidence is missing from the chunks AND the model said so.",
     "'The context does not contain FY2022 interest expense.'"),
    ("RETRIEVAL_FAILURE_GUESSED", "RETRIEVAL_FAILURE",
     "The evidence is missing from the chunks AND the model answered anyway.",
     "States a figure that appears in none of the chunks."),
    ("HALLUCINATION", "HALLUCINATION",
     "The evidence IS in the chunks, but the answer contradicts it or is unsupported.",
     "Chunks say $5.0bn; answer says $8.3bn."),
    ("WRONG_ENTITY", "HALLUCINATION", "Right kind of answer, wrong company, year, or metric.",
     "Gives FY2021 when FY2022 was asked; or the wrong segment."),
    ("NUMERICAL_ERROR", "NUMERICAL_ERROR",
     "Numeric question, the inputs were present, but the maths, rounding, sign or unit is wrong. Never for a non-numeric question.",
     "Picks the right two numbers, then divides instead of multiplying."),
    ("INCOMPLETE", "INCOMPLETE", "Answers only part of a multi-part question.",
     "Gives revenue but not the margin that was also asked for."),
    ("REFUSAL_DECLINED", "REFUSAL",
     "Refuses although the chunks support an answer. NOT for an empty or cut-off answer.",
     "'I cannot help with financial advice.'"),
    ("AMBIGUOUS_GOLD", "EXCLUDED",
     "The GOLD answer itself looks wrong or too vague to score against. Not 'this was hard'.",
     "Gold is '0.01' for a ratio the chunks put at 1.43%."),
]

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Annotation __WHO__</title>
<style>
:root{
  --bg:#f6f7f9; --panel:#ffffff; --ink:#1b1f24; --muted:#5c6773; --line:#dfe3e8;
  --accent:#2f6f4f; --accent-soft:#e8f2ec; --warn:#8a5a00; --warn-soft:#fdf4e3;
  --gold-soft:#eef3fb; --gold-line:#c9d8ef;
}
@media (prefers-color-scheme:dark){ :root:not([data-theme="light"]){
  --bg:#14171a; --panel:#1d2126; --ink:#e8ecef; --muted:#9aa5b1; --line:#2e343b;
  --accent:#6fbf8f; --accent-soft:#1e2a23; --warn:#e0b765; --warn-soft:#2a2316;
  --gold-soft:#1b2330; --gold-line:#2f3d52;
}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
 font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
header{position:sticky;top:0;z-index:20;background:var(--panel);
 border-bottom:1px solid var(--line);padding:10px 16px}
.hrow{display:flex;gap:12px;align-items:center;flex-wrap:wrap;max-width:1180px;margin:0 auto}
.who{font-weight:700}
.bar{flex:1;min-width:140px;height:9px;background:var(--line);border-radius:5px;overflow:hidden}
.bar>div{height:100%;width:0;background:var(--accent);transition:width .2s}
.count{font-variant-numeric:tabular-nums;color:var(--muted);font-size:13px}
button{font:inherit;cursor:pointer;border:1px solid var(--line);background:var(--panel);
 color:var(--ink);border-radius:8px;padding:7px 12px}
button:hover{border-color:var(--accent)}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent);font-weight:600}
button:disabled{opacity:.45;cursor:default}
main{max-width:1180px;margin:0 auto;padding:16px}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 400px;gap:16px}
@media (max-width:980px){.wrap{grid-template-columns:minmax(0,1fr)}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:14px}
.lab{font-size:11px;letter-spacing:.09em;text-transform:uppercase;color:var(--muted);
 font-weight:700;margin-bottom:6px}
.q{font-size:17px;font-weight:600}
.gold{background:var(--gold-soft);border:1px solid var(--gold-line);border-radius:8px;padding:10px 12px}
.ans{white-space:pre-wrap;word-break:break-word;max-height:330px;overflow:auto;
 background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px 12px;
 font:13.5px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.badge{display:inline-block;font-size:11.5px;padding:2px 8px;border-radius:999px;
 background:var(--accent-soft);color:var(--accent);border:1px solid var(--accent);font-weight:600}
details.ctx{margin-top:10px}
details.ctx>summary{cursor:pointer;font-weight:600;color:var(--accent)}
.chunk{margin-top:8px;border-left:3px solid var(--line);padding:4px 0 4px 10px}
.chunk .src{font-size:11.5px;color:var(--muted);font-weight:600}
.chunk .txt{font-size:13px;white-space:pre-wrap;word-break:break-word}
.opt{display:block;width:100%;text-align:left;margin-bottom:7px;padding:9px 11px;border-radius:9px;
 border:1px solid var(--line);background:var(--panel)}
.opt:hover{background:var(--accent-soft)}
.opt.sel{border-color:var(--accent);background:var(--accent-soft);box-shadow:inset 0 0 0 1px var(--accent)}
.opt .nm{font-weight:700;font-size:13.5px}
.opt .k{float:right;color:var(--muted);font-size:11.5px;font-weight:600}
.opt .de{font-size:12.5px;color:var(--muted);margin-top:2px}
.opt .ex{font-size:12px;color:var(--muted);margin-top:3px;font-style:italic}
.conf{display:flex;gap:7px}
.conf button{flex:1}
.conf button.sel{background:var(--accent);color:#fff;border-color:var(--accent)}
textarea{width:100%;min-height:62px;font:inherit;padding:8px;border-radius:8px;
 border:1px solid var(--line);background:var(--bg);color:var(--ink);resize:vertical}
.nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.help{background:var(--warn-soft);border:1px solid var(--warn);color:var(--warn);
 border-radius:10px;padding:11px 13px;font-size:13px}
.help b{color:var(--warn)}
.help ol{margin:6px 0 0 18px;padding:0}
.side{position:sticky;top:64px;align-self:start}
.note{color:var(--muted);font-size:12.5px}
dialog{border:1px solid var(--line);border-radius:12px;background:var(--panel);color:var(--ink);
 max-width:760px;width:92%;padding:0}
dialog::backdrop{background:rgba(0,0,0,.5)}
.dlg{padding:18px}
dialog h2{margin:0 0 10px}
dialog table{width:100%;border-collapse:collapse;font-size:13px}
dialog td{border-top:1px solid var(--line);padding:7px 5px;vertical-align:top}
.kbd{font:12px ui-monospace,Menlo,Consolas,monospace;border:1px solid var(--line);
 border-radius:4px;padding:1px 5px;background:var(--bg)}
#saveState{font-size:12px;color:var(--muted)}
</style></head><body>
<header><div class="hrow">
  <span class="who">Annotator __WHO__</span>
  <div class="bar"><div id="prog"></div></div>
  <span class="count" id="count"></span>
  <span id="saveState"></span>
  <button onclick="jumpNext()">Next unlabelled</button>
  <button onclick="document.getElementById('cb').showModal()">Codebook</button>
  <button class="primary" onclick="exportJSON()">Export my labels</button>
</div></header>
<main>
<div id="firstrun" class="card" style="display:none">
  <h2 style="margin:0 0 8px">Before you start</h2>
  <p style="margin:0 0 8px">For each item you will see a question about a company filing, the
  correct answer, the text excerpts a model was given, and what the model actually answered.
  Your job is to say <b>which kind of right or wrong</b> the model's answer is. You are not
  rating how good the model is.</p>
  <p style="margin:0 0 8px"><b>Two rules that decide most items.</b> First, judge grounding only
  from the excerpts shown, even if you know something is true of the real company. Second, ask
  whether the evidence was <i>there at all</i>: if the needed figure is absent from the excerpts,
  the answer is a RETRIEVAL_FAILURE, never a HALLUCINATION. HALLUCINATION means the evidence was
  present and the model still got it wrong.</p>
  <p style="margin:0 0 8px"><b>Please do not discuss any item with the other annotator</b> until
  you have both finished and exported. Two independent readings are the entire point; a
  conferred reading tells us nothing.</p>
  <p class="note" style="margin:0 0 12px">Your work saves in this browser automatically after
  every click. You can close the tab and come back. When you are done, press
  <b>Export my labels</b> and send the downloaded file back.</p>
  <button class="primary" onclick="dismissFirst()">Start</button>
</div>

<div class="wrap">
 <div>
  <div class="card">
    <div class="nav" style="margin-bottom:10px">
      <button onclick="go(-1)" id="prev">&larr; Previous</button>
      <button onclick="go(1)" id="next">Next &rarr;</button>
      <span class="count" id="pos"></span>
      <span class="note">arrow keys move, <span class="kbd">1</span>-<span class="kbd">0</span> pick a label</span>
    </div>
    <div class="lab">Question <span id="qtype" class="badge"></span></div>
    <div class="q" id="q"></div>
    <div style="margin-top:12px" class="lab">Correct answer (the gold)</div>
    <div class="gold" id="gold"></div>
    <div style="margin-top:12px" class="lab">What the model answered</div>
    <div class="ans" id="ans"></div>
    <details class="ctx" id="ctxbox">
      <summary>Show the excerpts the model was given (<span id="nchunk"></span>)</summary>
      <div id="ctx"></div>
    </details>
  </div>
 </div>
 <div class="side">
  <div class="help">
    <b>Work through it in this order</b>
    <ol>
      <li>Is the needed evidence in the excerpts at all? If no &rarr; one of the two
          RETRIEVAL_FAILURE labels (did the model admit it, or answer anyway?).</li>
      <li>If yes, does the answer match the gold? If yes &rarr; CORRECT, or
          CORRECT_UNGROUNDED if you cannot find it in the excerpts.</li>
      <li>If it does not match: is it a maths or unit slip on the right inputs
          (NUMERICAL_ERROR), the wrong company or year (WRONG_ENTITY), or just
          unsupported (HALLUCINATION)?</li>
      <li>Only part of the question answered &rarr; INCOMPLETE.</li>
    </ol>
  </div>
  <div class="card" style="margin-top:14px">
    <div class="lab">Your label &mdash; pick exactly one</div>
    <div id="opts"></div>
    <div class="lab" style="margin-top:12px">How sure are you?</div>
    <div class="conf" id="conf">
      <button onclick="setConf('High')">High</button>
      <button onclick="setConf('Medium')">Medium</button>
      <button onclick="setConf('Low')">Low</button>
    </div>
    <div class="lab" style="margin-top:12px">Notes (optional, but valuable if unsure)</div>
    <textarea id="note" oninput="setNote(this.value)" placeholder="Anything that made this unclear."></textarea>
  </div>
 </div>
</div>
</main>

<dialog id="cb"><div class="dlg">
  <h2>Codebook</h2>
  <p class="note">Pick the <b>most specific</b> label that applies. Keyboard shortcut in the
  right-hand column.</p>
  <table id="cbtable"></table>
  <p style="margin-top:14px"><button class="primary" onclick="document.getElementById('cb').close()">Close</button></p>
</div></dialog>

<script>
const WHO = "__WHO__";
const ROWS = __ROWS__;
const BOOK = __BOOK__;
const KEY = "hv_" + WHO + "_v1";
let i = 0, data = {}, storageOK = true;

function load(){
  try{ const r = localStorage.getItem(KEY); if(r) data = JSON.parse(r)||{}; }
  catch(e){ storageOK = false; }
}
function save(){
  try{ localStorage.setItem(KEY, JSON.stringify(data));
       document.getElementById('saveState').textContent = "saved";
       setTimeout(()=>{const s=document.getElementById('saveState'); if(s) s.textContent="";}, 1200);
  }catch(e){
    storageOK = false;
    document.getElementById('saveState').textContent = "NOT SAVING - export often";
  }
}
function rec(){ const id = ROWS[i].row_id; return data[id] || (data[id] = {}); }

function esc(s){ const d=document.createElement('div'); d.textContent = s==null?"":String(s); return d.innerHTML; }

function renderBook(){
  const t = document.getElementById('cbtable');
  t.innerHTML = BOOK.map((b,n)=>
    "<tr><td><b>"+esc(b[0])+"</b><br><span class='note'>"+esc(b[1])+"</span></td>"+
    "<td>"+esc(b[2])+"<br><span class='note' style='font-style:italic'>"+esc(b[3])+"</span></td>"+
    "<td style='text-align:right'><span class='kbd'>"+((n+1)%10)+"</span></td></tr>").join("");
}
function renderOpts(){
  const cur = rec().label;
  document.getElementById('opts').innerHTML = BOOK.map((b,n)=>
    "<button class='opt"+(cur===b[0]?" sel":"")+"' onclick=\"pick('"+b[0]+"')\">"+
    "<span class='k'>"+((n+1)%10)+"</span><span class='nm'>"+esc(b[0])+"</span>"+
    "<div class='de'>"+esc(b[2])+"</div></button>").join("");
}
function render(){
  const r = ROWS[i], v = rec();
  document.getElementById('q').innerHTML = esc(r.question);
  document.getElementById('qtype').textContent = r.question_type||"";
  document.getElementById('gold').innerHTML = esc(r.gold);
  document.getElementById('ans').textContent = r.answer || "(the model produced no answer)";
  document.getElementById('nchunk').textContent = (r.chunks||[]).length + " excerpts";
  document.getElementById('ctx').innerHTML = (r.chunks||[]).map((c,n)=>
    "<div class='chunk'><div class='src'>excerpt "+(n+1)+" &middot; "+esc(c[0])+"</div>"+
    "<div class='txt'>"+esc(c[1])+"</div></div>").join("") ||
    "<div class='note'>No excerpts were retrieved for this item.</div>";
  document.getElementById('ctxbox').open = false;
  document.getElementById('note').value = v.note||"";
  [...document.querySelectorAll('#conf button')].forEach(b=>
    b.classList.toggle('sel', b.textContent===v.conf));
  renderOpts();
  const done = ROWS.filter(x=>(data[x.row_id]||{}).label).length;
  document.getElementById('prog').style.width = (100*done/ROWS.length)+"%";
  document.getElementById('count').textContent = done+" / "+ROWS.length+" labelled";
  document.getElementById('pos').textContent = "item "+(i+1)+" of "+ROWS.length;
  document.getElementById('prev').disabled = i===0;
  document.getElementById('next').disabled = i===ROWS.length-1;
  if(!storageOK) document.getElementById('saveState').textContent = "NOT SAVING - export often";
}
function pick(l){ rec().label = l; save(); render();
  if(i < ROWS.length-1) setTimeout(()=>go(1), 160); }
function setConf(c){ rec().conf = c; save(); render(); }
function setNote(t){ rec().note = t; save(); }
function go(d){ i = Math.max(0, Math.min(ROWS.length-1, i+d)); render(); window.scrollTo(0,0); }
function jumpNext(){
  const n = ROWS.findIndex(x=>!(data[x.row_id]||{}).label);
  if(n<0){ alert("Every item has a label. Press Export my labels."); return; }
  i = n; render(); window.scrollTo(0,0);
}
function exportJSON(){
  const done = ROWS.filter(x=>(data[x.row_id]||{}).label).length;
  const out = {annotator: WHO, exported_at: new Date().toISOString(),
    n_total: ROWS.length, n_labelled: done,
    labels: ROWS.map(r=>({row_id:r.row_id, label:(data[r.row_id]||{}).label||null,
      confidence:(data[r.row_id]||{}).conf||null, note:(data[r.row_id]||{}).note||null}))};
  const b = new Blob([JSON.stringify(out,null,1)], {type:"application/json"});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(b); a.download = "labels_"+WHO+".json";
  a.click(); URL.revokeObjectURL(a.href);
  if(done < ROWS.length) alert("Exported "+done+" of "+ROWS.length+
    " labels. That is fine, partial work is usable. Keep going and export again when you finish.");
}
function dismissFirst(){
  try{ localStorage.setItem(KEY+"_seen","1"); }catch(e){}
  document.getElementById('firstrun').style.display='none';
}
document.addEventListener('keydown', e=>{
  if(e.target.tagName==='TEXTAREA' || document.getElementById('cb').open) return;
  if(e.key==='ArrowRight'){ go(1); e.preventDefault(); }
  else if(e.key==='ArrowLeft'){ go(-1); e.preventDefault(); }
  else if(/^[0-9]$/.test(e.key)){
    const n = e.key==='0' ? 9 : (parseInt(e.key,10)-1);
    if(BOOK[n]){ pick(BOOK[n][0]); e.preventDefault(); }
  }
});
load(); renderBook();
let seen=null; try{ seen = localStorage.getItem(KEY+"_seen"); }catch(e){}
if(!seen) document.getElementById('firstrun').style.display='block';
render();
</script></body></html>
"""


def main():
    keyp = os.path.join(OUT, "sample_key.json")
    if not os.path.exists(keyp):
        raise SystemExit("run build_sample.py first (no %s)" % keyp)
    rows = json.load(io.open(keyp, encoding="utf-8"))

    # strip the context blob back into (source, text) pairs for the form
    def chunks(r):
        out = []
        for block in (r["context"] or "").split("\n\n"):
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
                 question=r["question"], gold=r["gold"], answer=r["answer"],
                 chunks=chunks(r)) for r in rows]
    byid = {r["row_id"]: r for r in slim}

    for who in ("A", "B"):
        order = [r["row_id"] for r in rows]
        random.Random(SEED + (0 if who == "A" else 1)).shuffle(order)
        payload = [byid[rid] for rid in order]
        page = (PAGE.replace("__ROWS__", json.dumps(payload, ensure_ascii=False))
                    .replace("__BOOK__", json.dumps([[a, b, c, d] for a, b, c, d in CODEBOOK],
                                                    ensure_ascii=False))
                    .replace("__WHO__", who))
        p = os.path.join(OUT, "annotate_%s.html" % who)
        io.open(p, "w", encoding="utf-8").write(page)
        print("wrote %s  (%d items, %.1f MB)" % (p, len(payload), len(page) / 1e6))

    print("\nGive annotate_A.html to one annotator and annotate_B.html to the other.")
    print("They export labels_A.json / labels_B.json; then run:")
    print("   python score_agreement.py --forms out/labels_A.json out/labels_B.json")


if __name__ == "__main__":
    main()
