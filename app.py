"""
Local demo dashboard for the AIgnition forecaster (React frontend + Flask API).

This is a DEMO frontend, separate from the scored run.sh pipeline. It serves an
interactive React view of the probabilistic forecast, a live budget simulator
(powered by the fitted response curves), and the AI-assisted causal insights.

Frontend stack : React 18 (served via CDN, transpiled in-browser) + Chart.js
Backend stack  : Flask (JSON API over the same forecasting modules)

Run locally:
    pip install -r requirements-app.txt
    python app.py
    # open http://localhost:5000

Auto-generates features.csv / output/predictions.csv from the committed model
if they are missing. No build step, no npm.
"""
import os
import pickle
import subprocess
import sys

import pandas as pd
from flask import Flask, jsonify, request

sys.path.insert(0, "src")
import budget_response as br          # noqa: E402
import insights as ins                # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(ROOT, "pickle", "model.pkl")
FEATURES = os.path.join(ROOT, "features.csv")
PREDS = os.path.join(ROOT, "output", "predictions.csv")

app = Flask(__name__)


def ensure_outputs():
    if not os.path.exists(PREDS) or not os.path.exists(FEATURES):
        subprocess.run(["bash", "run.sh"], cwd=ROOT, check=True)


def load_all():
    ensure_outputs()
    art = pickle.load(open(MODEL, "rb"))
    df = pd.read_csv(FEATURES, parse_dates=["date"])
    pred = pd.read_csv(PREDS)
    return art, df, pred


@app.route("/")
def index():
    return PAGE


@app.route("/api/forecast")
def api_forecast():
    _, _, pred = load_all()
    return jsonify(pred.to_dict(orient="records"))


@app.route("/api/segments")
def api_segments():
    art, _, _ = load_all()
    segs = []
    for name, m in art["segments"].items():
        c = m.get("curve")
        if c and name != "TOTAL":
            segs.append({"segment": name, "marginal_roas": c["marginal_roas"],
                         "avg_roas": c["avg_roas"], "headroom": c["headroom"],
                         "typical_weekly_spend": c["typical_weekly_spend"]})
    segs.sort(key=lambda s: s["marginal_roas"], reverse=True)
    return jsonify(segs)


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    art, _, _ = load_all()
    body = request.get_json(force=True)
    budgets = {k: float(v) for k, v in body.get("budgets", {}).items() if float(v) > 0}
    days = int(body.get("days", 30))
    curves = {k: v["curve"] for k, v in art["segments"].items() if v.get("curve")}
    sim = br.simulate_scenario(curves, budgets, days=days)
    total_b = float(sim.budget.sum())
    total_r = float(sim.exp_revenue.sum())
    return jsonify({
        "rows": sim.to_dict(orient="records"),
        "total_budget": round(total_b),
        "total_revenue": round(total_r),
        "blended_roas": round(total_r / total_b, 2) if total_b else 0,
        "days": days,
    })


@app.route("/api/insights")
def api_insights():
    art, df, pred = load_all()
    ev = ins.build_evidence(pred, art, df)
    use_llm = request.args.get("llm") == "1"
    text = ins.llm_summary(ev) if use_llm else ins.rule_based_summary(ev)
    return jsonify({"text": text, "evidence": ev})


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AIgnition Forecaster — NetElixir</title>
<script crossorigin src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
<script crossorigin src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
<script crossorigin src="https://unpkg.com/htm@3.1.1/dist/htm.umd.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root{--brand:#F47A20;--brand2:#FF9A4D;--tx:#eef2f8;--mut:#9fb0c8;--glass:rgba(255,255,255,.055);--gb:rgba(255,255,255,.12);--ok:#33c08a;--bad:#ff6a6a}
*{box-sizing:border-box}
body{margin:0;color:var(--tx);font:15px/1.55 -apple-system,Segoe UI,Roboto,system-ui,sans-serif;
background:radial-gradient(1100px 560px at 82% -12%,rgba(244,122,32,.20),transparent),radial-gradient(900px 520px at -5% 108%,rgba(70,110,210,.14),transparent),#0a0e1a;min-height:100vh}
.wrap{max-width:1060px;margin:0 auto;padding:22px 22px 60px}
.glass{background:var(--glass);backdrop-filter:blur(14px) saturate(130%);-webkit-backdrop-filter:blur(14px) saturate(130%);border:1px solid var(--gb);border-radius:16px}
.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.muted{color:var(--mut)}.sm{font-size:12px}.xs{font-size:11px}
h1{font-size:19px;font-weight:600;margin:0}
.pill{padding:4px 11px;border-radius:999px;font-size:12px;border:1px solid var(--gb);cursor:pointer;user-select:none}
.pill.on{background:linear-gradient(135deg,var(--brand),var(--brand2));border-color:transparent;color:#16100a;font-weight:600}
.chip{padding:3px 9px;border-radius:999px;font-size:11px}
.chip.ok{background:rgba(51,192,138,.16);color:#7ee6bf}.chip.warn{background:rgba(255,170,60,.16);color:#ffc98a}
.step{flex:1;text-align:center;padding:9px 4px;border-radius:12px;font-size:12px;color:var(--mut)}
.step.on{background:linear-gradient(135deg,rgba(244,122,32,.22),rgba(255,154,77,.12));color:#ffd6ab;border:1px solid rgba(244,122,32,.4)}
.card{padding:15px 17px}
.big{font-size:30px;font-weight:600;letter-spacing:-.5px}
.bar{position:relative;height:11px;border-radius:999px;background:rgba(255,255,255,.07);margin-top:10px}
.bar .span{position:absolute;top:0;bottom:0;border-radius:999px;background:linear-gradient(90deg,rgba(244,122,32,.5),rgba(255,154,77,.85))}
.bar .mk{position:absolute;top:-3px;width:3px;height:17px;border-radius:2px;background:#fff}
.cc{padding:13px 15px;cursor:pointer;transition:transform .12s}
.cc:hover{transform:translateY(-2px)}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{text-align:right;padding:7px 9px;border-bottom:1px solid rgba(255,255,255,.07)}
th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:500}
input{width:108px;background:rgba(0,0,0,.25);border:1px solid var(--gb);color:var(--tx);border-radius:9px;padding:7px 9px;text-align:right;font-size:13px}
button{background:linear-gradient(135deg,var(--brand),var(--brand2));color:#16100a;font-weight:600;border:0;border-radius:11px;padding:9px 16px;font-size:14px;cursor:pointer}
button.ghost{background:transparent;border:1px solid var(--gb);color:var(--tx);font-weight:400}
.lbl{font-size:13px;font-weight:600;margin:22px 0 9px}
pre{white-space:pre-wrap;font:13px/1.6 ui-monospace,Menlo,monospace;margin:0}
a.x{color:var(--brand2);text-decoration:none}
.logo{font-weight:700;letter-spacing:.3px}.logo b{color:var(--brand)}
</style></head><body><div id="root" class="wrap"><div class="muted" style="padding:40px">Loading…</div></div>
<script>
window.addEventListener('error',e=>{var r=document.getElementById('root');if(r&&!r.querySelector('header')){r.innerHTML='<pre style="color:#ff8888;padding:20px">Load error: '+(e.message||e)+'\n\nIf a CDN is blocked (unpkg/jsdelivr), unblock it and refresh.</pre>';}});
</script>
<script>
if(!(window.React&&window.ReactDOM&&window.htm)){document.getElementById('root').innerHTML='<pre style="color:#ff8888;padding:20px">A CDN script (react/htm/chart.js) failed to load. Check your network and refresh.</pre>';}
else{
const {useState,useEffect,useMemo}=React, html=htm.bind(React.createElement);
const fmt=n=>'$'+Math.round(n).toLocaleString();
const k=n=>'$'+(Math.round(n/100)/10).toLocaleString()+'k';

function Bar({p10,p50,p90}){
  const max=p90*1.12||1, a=p10/max*100, b=p90/max*100, m=p50/max*100;
  return html`<div><div class="bar"><div class="span" style=${{left:a+'%',right:(100-b)+'%'}}></div><div class="mk" style=${{left:m+'%'}}></div></div>
    <div class="row xs muted" style=${{justifyContent:'space-between',marginTop:4}}><span>P10 ${k(p10)}</span><span>P50 ${k(p50)}</span><span>P90 ${k(p90)}</span></div></div>`;
}
function confChip(c){return c==='low'?html`<span class="chip warn">wide range · low</span>`:html`<span class="chip ok">${c} confidence</span>`;}

function Hero({fc,H}){
  const t=fc.find(r=>r.level==='total'&&r.metric==='revenue'&&r.horizon_days===H);
  if(!t)return null;
  return html`<div class="glass card">
    <div class="row" style=${{justifyContent:'space-between'}}><span class="sm muted">total revenue · next ${H} days</span>
      <span>${confChip(t.confidence)} ${t.regime==='q4_transition'?html`<span class="chip warn">Q4 regime</span>`:''}</span></div>
    <div class="big" style=${{marginTop:6}}>${fmt(t.p50)}</div>
    <div class="xs muted">80% range ${k(t.p10)} – ${k(t.p90)}</div>
    <${Bar} ...${t}/></div>`;
}

function Channels({fc,segs,H,sel,setSel}){
  const ch=fc.filter(r=>r.level==='channel'&&r.metric==='revenue'&&r.horizon_days===H).sort((a,b)=>b.p50-a.p50);
  return html`<div>
    <div class="lbl">by channel <span class="xs muted" style=${{fontWeight:400}}>· click to drill into campaigns</span></div>
    <div style=${{display:'grid',gridTemplateColumns:'repeat(3,1fr)',gap:10}}>
    ${ch.map(c=>html`<div class="glass cc" key=${c.channel} onClick=${()=>setSel(sel===c.channel?null:c.channel)}>
      <div class="row" style=${{justifyContent:'space-between'}}><span class="sm muted">${c.channel}</span><i class="${sel===c.channel?'':''}"></i></div>
      <div style=${{fontSize:'21px',fontWeight:600}}>${fmt(c.p50)}</div>
      <div class="xs muted">${k(c.p10)}–${k(c.p90)} · ${c.confidence}</div></div>`)}
    </div>
    ${sel&&html`<${Drill} fc=${fc} H=${H} channel=${sel}/>`}
  </div>`;
}

function Drill({fc,H,channel}){
  const types=fc.filter(r=>r.level==='campaign_type'&&r.channel===channel&&r.metric==='revenue'&&r.horizon_days===H).sort((a,b)=>b.p50-a.p50);
  const camps=fc.filter(r=>r.level==='campaign'&&r.channel===channel&&r.metric==='revenue'&&r.horizon_days===H).sort((a,b)=>b.p50-a.p50).slice(0,8);
  const roas=m=>{const r=fc.find(x=>x.level===m.level&&x.channel===m.channel&&x.campaign_type===m.campaign_type&&x.campaign===m.campaign&&x.metric==='roas'&&x.horizon_days===H);return r?r.p50+'×':'—';};
  return html`<div class="glass card" style=${{marginTop:10}}>
    <div class="sm muted" style=${{marginBottom:6}}>${channel} · campaign types</div>
    <table><thead><tr><th>type</th><th>P50</th><th>80% range</th><th>ROAS</th></tr></thead><tbody>
    ${types.map(t=>html`<tr key=${t.campaign_type}><td>${t.campaign_type}</td><td>${fmt(t.p50)}</td><td class="muted">${k(t.p10)}–${k(t.p90)}</td><td>${roas(t)}</td></tr>`)}
    </tbody></table>
    ${camps.length?html`<div class="sm muted" style=${{margin:'12px 0 6px'}}>top campaigns</div>
    <table><thead><tr><th>campaign</th><th>P50</th><th>ROAS</th></tr></thead><tbody>
    ${camps.map(c=>html`<tr key=${c.campaign}><td>${c.campaign}</td><td>${fmt(c.p50)}</td><td>${roas(c)}</td></tr>`)}
    </tbody></table>`:''}</div>`;
}

function Simulator({segs,H}){
  const weeks=H/7;
  const base=useMemo(()=>{const b={};segs.forEach(s=>b[s.segment]=Math.round(s.typical_weekly_spend*weeks));return b;},[segs,H]);
  const [plan,setPlan]=useState({}); const [res,setRes]=useState(null); const [baseRes,setBaseRes]=useState(null);
  useEffect(()=>{setPlan({...base}); if(segs.length) sim(base,setBaseRes);},[base]);
  async function sim(budgets,cb){const r=await(await fetch('/api/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({budgets,days:H})})).json();cb(r);}
  const totalPlan=Object.values(plan).reduce((a,b)=>a+(+b||0),0);
  const delta=(a,b)=>{const d=a-b,pct=b?Math.round(d/b*100):0;return html`<span style=${{color:d>=0?'var(--ok)':'var(--bad)'}}>${d>=0?'+':''}${pct}%</span>`;}
  return html`<div>
    <div class="lbl">budget simulator <span class="xs muted" style=${{fontWeight:400}}>· edit spend, compare your plan vs the current baseline</span></div>
    <div class="glass card">
      <table><thead><tr><th>segment</th><th>marginal ROAS</th><th>headroom</th><th>plan budget</th></tr></thead><tbody>
      ${segs.map(s=>html`<tr key=${s.segment}><td>${s.segment}</td><td>${s.marginal_roas}×</td>
        <td><span class=${'chip '+(s.marginal_roas>=1.5?'ok':'warn')}>${s.headroom}</span></td>
        <td><input type="number" value=${plan[s.segment]||0} onChange=${e=>setPlan({...plan,[s.segment]:+e.target.value})}/></td></tr>`)}
      </tbody></table>
      <div class="row" style=${{marginTop:12}}>
        <button onClick=${()=>sim(plan,setRes)}>Run scenario</button>
        <button class="ghost" onClick=${()=>{setPlan({...base});setRes(null);}}>Reset to baseline</button>
      </div>
      ${(baseRes&&res)&&html`<div style=${{display:'grid',gridTemplateColumns:'1fr 1fr',gap:12,marginTop:14}}>
        <div class="glass" style=${{padding:'12px 14px'}}><div class="xs muted">current baseline</div>
          <div style=${{fontSize:'18px',fontWeight:600}}>${fmt(baseRes.total_revenue)}</div>
          <div class="xs muted">spend ${fmt(baseRes.total_budget)} · ROAS ${baseRes.blended_roas}×</div></div>
        <div class="glass" style=${{padding:'12px 14px',border:'1px solid rgba(244,122,32,.45)'}}><div class="xs muted">your plan</div>
          <div style=${{fontSize:'18px',fontWeight:600}}>${fmt(res.total_revenue)} ${delta(res.total_revenue,baseRes.total_revenue)}</div>
          <div class="xs muted">spend ${fmt(res.total_budget)} · ROAS ${res.blended_roas}× ${delta(res.blended_roas,baseRes.blended_roas)}</div></div>
      </div>`}
    </div></div>`;
}

function Insights(){
  const [txt,setTxt]=useState('Loading insight…');
  useEffect(()=>{(async()=>setTxt((await(await fetch('/api/insights')).json()).text))();},[]);
  return html`<div><div class="lbl">AI causal insight</div>
    <div class="glass card"><div class="row" style=${{marginBottom:10}}>
      <button onClick=${async()=>{setTxt('Generating with OpenAI…');setTxt((await(await fetch('/api/insights?llm=1')).json()).text);}}>Explain with OpenAI</button>
      <span class="xs muted">uses OPENAI_API_KEY · falls back to rule-based offline</span></div>
      <pre>${txt}</pre></div></div>`;
}

function App(){
  const [fc,setFc]=useState([]),[segs,setSegs]=useState([]),[H,setH]=useState(60),[sel,setSel]=useState(null);
  useEffect(()=>{(async()=>{setFc(await(await fetch('/api/forecast')).json());setSegs(await(await fetch('/api/segments')).json());})();},[]);
  const steps=['ingest','forecast','simulate','explain'];
  return html`<div>
    <header class="row" style=${{justifyContent:'space-between',marginBottom:16}}>
      <div><h1 class="logo">NetEl<b>i</b>xir · AIgnition forecaster</h1>
        <div class="xs muted">probabilistic revenue & ROAS · as of 5 Jun 2026</div></div>
      <div class="row sm"><span class="muted">horizon</span>
        ${[30,60,90].map(h=>html`<span key=${h} class=${'pill '+(H===h?'on':'')} onClick=${()=>setH(h)}>${h}d</span>`)}</div>
    </header>
    <div class="row glass" style=${{padding:6,marginBottom:16,gap:6}}>
      ${steps.map((s,i)=>html`<div key=${s} class=${'step '+(i===1?'on':'')}>${i+1} · ${s}</div>`)}</div>
    <${Hero} fc=${fc} H=${H}/>
    <${Channels} fc=${fc} segs=${segs} H=${H} sel=${sel} setSel=${setSel}/>
    <${Simulator} segs=${segs} H=${H}/>
    <${Insights}/>
    <div class="xs muted" style=${{marginTop:24,textAlign:'center'}}>Forecasts are probabilistic ranges, not guarantees · P50 is the central estimate, P10–P90 the 80% band</div>
  </div>`;
}
ReactDOM.createRoot(document.getElementById('root')).render(html`<${App}/>`);
}
</script></body></html>"""


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    print(f"\n  AIgnition dashboard -> http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
