"""Explore held-out hourly CO predictions and their errors.

All timestamps are from the historical test period, not live forecasts.
"""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from forecast import HORIZONS, TARGET, load_data, source_path


def build_payload(root, source):
    metrics = json.loads((root / "metrics.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != metrics["sha256"]:
        raise ValueError("Source fingerprint differs from forecast run")
    frame, _ = load_data(source)
    result = {}
    for h in HORIZONS:
        report = metrics["horizons"][str(h)]
        p = pd.read_csv(root / f"predictions_{h}h.csv", parse_dates=["issue_time", "target_time"])
        if (len(p) != report["test"]["n"] or p.issue_time.duplicated().any()
                or not (p.target_time - p.issue_time).eq(pd.Timedelta(hours=h)).all()
                or not np.isfinite(p[["observed", "predicted"]]).all().all()):
            raise ValueError(f"Invalid saved predictions at {h} hours")
        p = p.sort_values("target_time").copy()
        p["error"] = p.predicted - p.observed
        p["absolute"] = p.error.abs()
        if not np.isclose(p.absolute.mean(), report["test"]["mae"]):
            raise ValueError("Saved predictions disagree with reported MAE")
        expected = frame[TARGET].reindex(p.target_time).to_numpy()
        if not np.allclose(expected, p.observed, equal_nan=False):
            raise ValueError("Saved observations disagree with source")
        p["persistence"] = frame[TARGET].reindex(p.issue_time).to_numpy()
        days = []
        for day, g in p.groupby(p.target_time.dt.floor("D")):
            common = g[g.persistence.notna()]
            days.append({"date": day.strftime("%Y-%m-%d"), "n": len(g),
                         "mae": float(g.absolute.mean()), "bias": float(g.error.mean()),
                         "common_n": len(common),
                         "common_model_mae": float(common.absolute.mean()) if len(common) and h else None,
                         "persistence_mae": float((common.persistence-common.observed).abs().mean()) if len(common) and h else None})
        if h and report.get("persistence_comparison"):
            common = p[p.persistence.notna()]
            matched = report["persistence_comparison"]
            if (len(common) != matched["persistence"]["n"] or
                    not np.isclose(common.absolute.mean(), matched["sensor_model"]["mae"]) or
                    not np.isclose((common.persistence-common.observed).abs().mean(), matched["persistence"]["mae"])):
                raise ValueError("Saved persistence comparison does not reconcile")
        result[str(h)] = {"model": report["selected"], "test": report["test"],
                          "median": report["test_median"], "matched": report.get("persistence_comparison"),
                          "days": days, "rows": [{"t": r.target_time.isoformat(),
                                                  "o": float(r.observed), "p": float(r.predicted)}
                                                 for r in p.itertuples()]}
    return {"data": metrics["data"], "horizons": result}


def figures(payload, root):
    hs = payload["horizons"]
    colors = ["#17659a", "#bb4d27"]
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":11, "figure.facecolor":"white",
                         "axes.facecolor":"white", "axes.spines.top":False, "axes.spines.right":False,
                         "text.color":"#25282b", "axes.labelcolor":"#25282b"}):
        fig, ax = plt.subplots(figsize=(10, 5.2))
        fig.subplots_adjust(left=.15, right=.93, top=.76, bottom=.16)
        fig.text(.08,.94,"HELD-OUT PERIOD  /  FEB–APR 2005",fontsize=10,weight="bold",color="#58626b")
        fig.text(.08,.86,"Forecast error by lead time",fontsize=25,weight="bold")
        y = np.arange(4)
        model = [hs[str(h)]["test"]["mae"] for h in HORIZONS]
        baseline = [hs[str(h)]["median"]["mae"] for h in HORIZONS]
        for i,(a,b) in enumerate(zip(model,baseline)):
            ax.plot([a,b],[i,i],color="#a9afb3",lw=1.6,zorder=1)
            ax.text(a-.025,i-.13,f"{a:.3f}",ha="right",va="center",fontsize=10,color=colors[0])
            ax.text(b+.025,i+.13,f"{b:.3f}",ha="left",va="center",fontsize=10,color="#596168")
        ax.scatter(model,y,s=70,color=colors[0],label="Selected model",zorder=3)
        ax.scatter(baseline,y,s=65,facecolors="white",edgecolors="#596168",linewidth=1.7,label="Training median",zorder=3)
        ax.set_yticks(y,["Same hour","1 hour","6 hours","24 hours"]);ax.invert_yaxis()
        ax.set_xlim(0,max(baseline)*1.19);ax.set_ylim(3.45,-.45)
        ax.set_xlabel("Mean absolute error (mg/m³)");ax.grid(axis="x",color="#e0e3e5")
        ax.set_axisbelow(True);ax.tick_params(axis="y",length=0);ax.spines["left"].set_visible(False)
        ax.legend(loc="lower right",bbox_to_anchor=(1,1.02),frameon=False,ncol=2,fontsize=10)
        fig.text(.08,.045,"Same-hour estimation uses current sensor readings. Longer lead times predict future reference CO.",fontsize=9,color="#58626b")
        fig.savefig(root/"horizon-comparison.png",dpi=160);plt.close(fig)
        fig, axes = plt.subplots(3,1,figsize=(11,7.3),sharex=True)
        fig.subplots_adjust(left=.12,right=.94,top=.81,bottom=.14,hspace=.32)
        deltas=[abs(d["common_model_mae"]-d["persistence_mae"]) for h in (1,6,24) for d in hs[str(h)]["days"] if d["persistence_mae"] is not None]
        limit=max(.25, np.ceil(max(deltas,default=0)*4)/4)
        fig.text(.065,.95,"ERROR ON MATCHED REFERENCE HOURS",fontsize=10,weight="bold",color="#58626b")
        fig.text(.065,.89,"When does the sensor model beat persistence?",fontsize=23,weight="bold")
        fig.text(.065,.85,"Daily difference in mean absolute error (mg/m³) on hours where both methods can be evaluated.",fontsize=10,color="#58626b")
        for ax,h in zip(axes,(1,6,24)):
            d=pd.DataFrame(hs[str(h)]["days"]).set_index("date")
            d.index=pd.to_datetime(d.index)
            d=d.reindex(pd.date_range(d.index.min(),d.index.max(),freq="D"))
            delta=d.common_model_mae-d.persistence_mae
            ax.axhline(0,color="#737b80",lw=.8)
            ax.bar(delta.index,delta,width=.82,color=[colors[0] if x<0 else colors[1] for x in delta.fillna(0)])
            ax.set_ylabel(f"{h}h");ax.set_ylim(-limit,limit);ax.grid(axis="y",color="#e1e4e6");ax.set_axisbelow(True)
            ax.spines["left"].set_visible(False)
        fig.text(.065,.045,"Negative values: sensor model has lower error. Positive values: persistence has lower error. Gaps: no matched hours. Shared vertical scale.",fontsize=9,color="#58626b")
        fig.savefig(root/"daily-persistence.png",dpi=160);plt.close(fig)


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CO forecast inspection</title>
<style>
:root{--ink:#262c30;--muted:#59646c;--line:#c8cfd3;--grid:#e3e7e9;--blue:#17659a;--orange:#bb4d27;--paper:#fff;--pale:#eef2f4}
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:var(--ink);font:14px/1.45 Arial,Helvetica,sans-serif}main{max-width:1280px;margin:0 auto;background:white;min-height:100vh;padding:22px 36px 30px}header{display:flex;justify-content:space-between;gap:20px;align-items:end;border-bottom:2px solid var(--ink);padding:4px 0 16px}h1,h2,p{margin:0}h1{font-size:clamp(24px,3vw,34px);font-weight:700;letter-spacing:-.035em;line-height:1.12}h2{font-size:18px;letter-spacing:-.02em}.sub{color:var(--muted);font-size:12px;margin-top:5px}.meta{font:12px/1.6 ui-monospace,monospace;color:var(--muted);text-align:right;white-space:nowrap}.toolbar{display:flex;gap:18px;align-items:end;flex-wrap:wrap;padding:18px 0;border-bottom:1px solid var(--line)}.toolbar label{display:block;font-size:11px;color:var(--muted);font-weight:600;margin-bottom:5px;text-transform:uppercase;letter-spacing:.03em}button,select{font:inherit;color:inherit;background:white;border:1px solid #aab4ba;padding:8px 10px;cursor:pointer;border-radius:0}button:focus-visible,select:focus-visible,summary:focus-visible{outline:2px solid var(--blue);outline-offset:3px}.horizons{display:flex;gap:0}.horizons button+button{border-left:0}.horizons button[aria-pressed=true]{background:var(--ink);color:white}.week{min-width:150px}.week select{width:100%}.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:12px;margin:10px 0;color:var(--muted)}.legend i{display:inline-block;width:20px;border-top:2px solid var(--ink);vertical-align:middle;margin-right:5px}.legend .pred{border-color:var(--blue);border-top-style:dashed}.sheet{padding:18px 0 12px;border-bottom:1px solid var(--line)}.sheethead{display:flex;justify-content:space-between;gap:10px;align-items:baseline}.sheethead p{font:12px ui-monospace,monospace;color:var(--muted)}.plot{display:block;width:100%;height:355px}.plot text{font:11px ui-monospace,monospace;fill:var(--muted)}.window-stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-top:1px solid var(--line);margin-top:4px}.stat{padding:12px 12px 6px 0}.stat+.stat{border-left:1px solid var(--line);padding-left:16px}.stat b{display:block;font:600 24px/1.15 ui-monospace,monospace;letter-spacing:-.05em}.stat span{color:var(--muted);font-size:11px}.review{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:28px;padding:20px 0;border-bottom:1px solid var(--line)}.review article+article{border-left:1px solid var(--line);padding-left:26px}.review svg{display:block;width:100%;height:190px}.review p{font-size:12px;color:var(--muted);margin:5px 0 12px}.comparison{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:12px}th,td{text-align:right;padding:9px 5px;border-bottom:1px solid var(--grid)}th:first-child,td:first-child{text-align:left}th{font-size:11px;color:var(--muted);font-weight:500}.comparison tr.active{background:var(--pale);font-weight:700}.method{padding:16px 0;color:var(--muted);font-size:12px}.method summary{cursor:pointer;font-weight:700;color:var(--ink)}.method p{margin:10px 0;max-width:90ch}footer{font-size:11px;color:var(--muted);border-top:1px solid var(--line);padding-top:12px}.note{font-size:11px;color:var(--muted);margin-top:8px}
@media(max-width:700px){main{padding:14px 14px 22px}header{display:block;padding-bottom:12px}.meta{text-align:left;white-space:normal;margin-top:8px;font-size:10px}.toolbar{gap:12px;padding:12px 0}.horizons button{font-size:12px;padding:7px 10px}.week{flex:1}.sheethead{display:block}.sheethead p{margin-top:5px}.plot{height:300px}.window-stats{grid-template-columns:repeat(2,minmax(0,1fr))}.stat{padding:10px 8px}.stat+.stat{padding-left:8px;border-left:0}.stat:nth-child(even){border-left:1px solid var(--line)}.stat:nth-child(n+3){border-top:1px solid var(--line)}.stat b{font-size:21px}.review{grid-template-columns:1fr;gap:18px}.review article+article{border-left:0;border-top:1px solid var(--line);padding:16px 0 0}.comparison{font-size:11px}th,td{padding:7px 3px}.review svg{height:170px}}
</style></head><body><main><header><div><h1>Carbon monoxide forecast inspection</h1><p class="sub">Historical hourly measurements from the UCI Air Quality dataset</p></div><div class="meta">TEST PERIOD · FEB–APR 2005<br>CO concentration · mg/m³</div></header>
<section class="toolbar"><div><label>Forecast lead time</label><div class="horizons" aria-label="Forecast lead time"><button data-h="0" aria-pressed="false">Same hour</button><button data-h="1" aria-pressed="true">1h</button><button data-h="6" aria-pressed="false">6h</button><button data-h="24" aria-pressed="false">24h</button></div></div><div class="week"><label for="week">Seven-day window</label><select id="week"></select></div></section>
<section class="sheet"><div class="sheethead"><h2>Observed and predicted concentration</h2><p id="window-label"></p></div><div class="legend"><span><i></i>Reference CO</span><span><i class="pred"></i>Sensor model</span></div><svg id="trace" class="plot" role="img" aria-label="Hourly observed and predicted CO, and signed prediction error"></svg><p class="note">Upper panel: concentration. Lower panel: predicted minus observed. Lines break at missing hours; axes are fixed across all windows and horizons.</p><div id="window-stats" class="window-stats" aria-live="polite"></div></section>
<section class="review"><article><h2>Daily forecast error</h2><p>Mean absolute error for each available target day across the entire test period. The selected week is shaded.</p><svg id="daily" role="img" aria-label="Daily mean absolute prediction error"></svg></article><article><h2>Error by lead time</h2><p>All eligible test hours. Lower MAE is better.</p><table class="comparison"><thead><tr><th>Lead</th><th>Model MAE</th><th>Median MAE</th><th>R²</th></tr></thead><tbody id="comparison"></tbody></table><p id="matched" class="note"></p></article></section>
<section class="method"><details><summary>Data, forecasting method and interpretation</summary><p>The models use sensor and weather readings at issue time, historical lags, trailing means and calendar features. Measured reference CO is not a model input. The model and horizon were evaluated using chronological partitions; validation MAE determined model selection before the held-out test period.</p><p>Persistence uses the reference reading at issue time, when available. Its comparison is restricted to common eligible rows. The same-hour estimate is not a future forecast. Missing observations are not imputed. This historical single-site study is not a live air quality monitor or an official health index.</p></details></section>
<footer>Source: S. De Vito, UCI Air Quality dataset (2004–2005). Historical evaluation only.</footer></main>
<script id="payload" type="application/json">__DATA__</script><script>
"use strict";
const D=JSON.parse(document.getElementById("payload").textContent),el=id=>document.getElementById(id),ns="http://www.w3.org/2000/svg",hour=3600000,day=24*hour;
const all=Object.values(D.horizons).flatMap(h=>h.rows), min=Math.min(...all.map(r=>Date.parse(r.t+"Z"))),max=Math.max(...all.map(r=>Date.parse(r.t+"Z"))),origin=Math.floor(min/day)*day;
const low=Math.min(0,Math.floor(Math.min(...all.map(r=>Math.min(r.o,r.p))))),high=Math.max(low+1,Math.ceil(Math.max(...all.map(r=>Math.max(r.o,r.p))))),err=Math.max(1,Math.ceil(Math.max(...all.map(r=>Math.abs(r.p-r.o))))),dailyMax=Math.max(1,Math.ceil(Math.max(...Object.values(D.horizons).flatMap(h=>h.days.map(d=>d.mae)))));
const date=t=>new Date(t).toISOString().slice(0,10),short=t=>new Intl.DateTimeFormat("en-GB",{day:"numeric",month:"short",timeZone:"UTC"}).format(new Date(t)),fmt=v=>v.toFixed(3);
function svg(tag,a,t){const n=document.createElementNS(ns,tag);Object.entries(a).forEach(([k,v])=>n.setAttribute(k,String(v)));if(t!==undefined)n.textContent=t;return n;}
function node(tag,t){const n=document.createElement(tag);n.textContent=t;return n;}
let h="1",week=0;for(let i=0;origin+i*7*day<=max;i++){const o=node("option",short(origin+i*7*day)+" – "+short(Math.min(max,origin+(i*7+6)*day)));o.value=i;el("week").append(o);}
function line(root,x1,y1,x2,y2,stroke,dash=""){root.append(svg("line",{x1,y1,x2,y2,stroke,"stroke-dasharray":dash}));}
function series(root,rows,X,Y,value,color,dash=""){let path="",last=null;for(const r of rows){const t=Date.parse(r.t+"Z");path+=(last!==null&&t-last===hour?"L":"M")+X(t)+" "+Y(value(r))+" ";last=t;}root.append(svg("path",{d:path,fill:"none",stroke:color,"stroke-width":1.6,"stroke-dasharray":dash,"stroke-linejoin":"round"}));}
function draw(){const g=D.horizons[h],start=origin+week*7*day,end=start+7*day,rows=g.rows.filter(r=>{const t=Date.parse(r.t+"Z");return t>=start&&t<end;});el("window-label").textContent=date(start)+" to "+date(Math.min(max,end-hour))+" · "+g.model.replaceAll("_"," ");const root=el("trace"),w=root.clientWidth,H=root.clientHeight,l=43,r=11,t=20,b=H-25,mid=t+(b-t)*.62,resTop=mid+30,X=v=>l+(v-start)*(w-l-r)/(end-start),Y=v=>t+(high-v)*(mid-t)/(high-low),E=v=>resTop+(err-v)*(b-resTop)/(2*err);root.setAttribute("viewBox","0 0 "+w+" "+H);root.replaceChildren();
for(let i=0;i<=4;i++){const v=low+(high-low)*i/4;line(root,l,Y(v),w-r,Y(v),"#e3e7e9");root.append(svg("text",{x:l-5,y:Y(v)+4,"text-anchor":"end"},v.toFixed(1)));}
for(const v of [-err,0,err]){line(root,l,E(v),w-r,E(v),v===0?"#89949b":"#e3e7e9",v===0?"3 3":"");root.append(svg("text",{x:l-5,y:E(v)+4,"text-anchor":"end"},String(v)));}
for(let i=0;i<=7;i++){const x=X(start+i*day);line(root,x,t,x,mid,"#e3e7e9");line(root,x,resTop,x,b,"#e3e7e9");if(i<7&&(w>600||i%2===0))root.append(svg("text",{x:x+3,y:b+17},date(start+i*day).slice(5)));}
root.append(svg("text",{x:l,y:11},"CO (mg/m³)"),svg("text",{x:l,y:resTop-9},"Signed error (mg/m³)"));
series(root,rows,X,Y,r=>r.o,"#262c30");series(root,rows,X,Y,r=>r.p,"#17659a","5 3");series(root,rows,X,E,r=>r.p-r.o,"#bb4d27");if(!rows.length)root.append(svg("text",{x:w/2,y:mid/2,"text-anchor":"middle"},"No eligible observations"));
const abs=rows.length?rows.reduce((s,r)=>s+Math.abs(r.p-r.o),0)/rows.length:null,bias=rows.length?rows.reduce((s,r)=>s+r.p-r.o,0)/rows.length:null;
el("window-stats").replaceChildren();for(const [label,value] of [["Eligible hours",rows.length+" / 168"],["Window MAE",abs===null?"—":fmt(abs)],["Window mean error",bias===null?"—":fmt(bias)],["Full-test MAE",fmt(g.test.mae)]]){const box=node("div","");box.className="stat";box.append(node("b",String(value)),node("span",label));el("window-stats").append(box);}
drawDaily(g,start,end);el("comparison").replaceChildren();for(const k of ["0","1","6","24"]){const v=D.horizons[k],tr=node("tr","");if(k===h)tr.className="active";for(const value of [k==="0"?"Same hour":k+"h",fmt(v.test.mae),fmt(v.median.mae),fmt(v.test.r2)])tr.append(node("td",value));el("comparison").append(tr);}
const m=g.matched;el("matched").textContent=m?"Matched reference hours ("+m.persistence.n+"): sensor MAE "+fmt(m.sensor_model.mae)+", persistence MAE "+fmt(m.persistence.mae)+" mg/m³.":"Same-hour estimation: persistence comparison does not apply.";}
function drawDaily(g,start,end){const root=el("daily"),w=root.clientWidth,H=root.clientHeight,l=37,r=8,t=10,b=H-25,X=v=>l+(v-origin)*(w-l-r)/(Math.ceil((max-origin)/day)*day+day),Y=v=>b-v*(b-t)/dailyMax;root.setAttribute("viewBox","0 0 "+w+" "+H);root.replaceChildren();root.append(svg("rect",{x:X(start),y:t,width:Math.min(X(end),w-r)-X(start),height:b-t,fill:"#eef2f4"}));for(const v of [0,dailyMax/2,dailyMax]){line(root,l,Y(v),w-r,Y(v),"#e3e7e9");root.append(svg("text",{x:l-4,y:Y(v)+4,"text-anchor":"end","font-size":10,fill:"#59646c"},v.toFixed(1)));}for(const d of g.days){const x=X(Date.parse(d.date+"T00:00:00Z")),bw=Math.max(1,X(origin+day)-l-1);const rect=svg("rect",{x,y:Y(d.mae),width:bw,height:b-Y(d.mae),fill:"#17659a"});rect.append(svg("title",{},d.date+": "+fmt(d.mae)+" mg/m³ ("+d.n+" hours)"));root.append(rect);}for(let i=0;origin+i*14*day<=max;i++)root.append(svg("text",{x:X(origin+i*14*day),y:b+16,"font-size":10,fill:"#59646c"},date(origin+i*14*day).slice(5)));}
for(const b of document.querySelectorAll("[data-h]"))b.addEventListener("click",()=>{h=b.dataset.h;for(const x of document.querySelectorAll("[data-h]"))x.setAttribute("aria-pressed",String(x===b));draw();});el("week").onchange=()=>{week=Number(el("week").value);draw();};window.addEventListener("resize",draw);draw();
</script></body></html>"""


def render(payload):
    return TEMPLATE.replace("__DATA__", json.dumps(payload, allow_nan=False, ensure_ascii=True).replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    payload = build_payload(args.output, args.data or source_path())
    figures(payload, args.output)
    (args.output / "report.html").write_text(render(payload), encoding="utf-8")
    (args.output / "report_metrics.json").write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
