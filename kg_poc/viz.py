"""Interactive HTML view of the graph: entity profiles, bitemporal 'as of' slider, provenance toggle, review queue."""
from __future__ import annotations

import html
import json
from pathlib import Path

from .graph import Graph, is_active

TYPE_COLORS = {"person": "#4f8cff", "organization": "#f59e0b", "location": "#10b981", "product": "#a855f7", "event": "#ef4444",
               "budget": "#14b8a6", "campaign": "#ec4899", "document": "#94a3b8", "role": "#84cc16", "date": "#64748b"}


def build_html(g: Graph, metrics: dict, path: Path, title: str = "GLiNER-Relex knowledge graph") -> None:
    nodes, edges = [], []
    for e in g.live_entities():
        if e["status"] != "active":
            continue
        nodes.append(dict(id=e["id"], label=e["name"], group=e["type"], color=TYPE_COLORS.get(e["type"], "#9ca3af"),
                          profile=e.get("summary", ""), aliases=g.aliases_of(e["id"]), emails=e.get("emails", []),
                          mentions=len(g.mentions_of(e["id"])), kind="entity"))
    for d in g.documents.values():
        nodes.append(dict(id="doc:" + d["id"], label=d["id"], group="document", color="#475569", kind="doc",
                          profile=f"{d['source']} · {d['ts'][:10]} · {d.get('subject') or ''}", aliases=[], emails=[], mentions=0))
    for r in g.rels.values():
        if r["status"] == "retracted":
            continue
        h, t = g.resolve_merged(r["head"]), g.resolve_merged(r["tail"])
        edges.append(dict(id=f"r{r['id']}", from_=h, to=t, label=r["type"], type=r["type"], status=r["status"],
                          vf=r.get("valid_from"), vt=r.get("valid_till"), conf=round(r["confidence"], 2),
                          created=r["created_at"][:10], basis=r.get("valid_from_basis"), ev=r.get("evidence_count", 1),
                          support=r.get("support", ""), kind="rel"))
    seen = set()
    for m in g.mentions.values():
        if m["entity_id"]:
            k = (m["doc_id"], g.resolve_merged(m["entity_id"]))
            if k not in seen:
                seen.add(k)
                edges.append(dict(id=f"m{len(seen)}", from_="doc:" + k[0], to=k[1], label="MENTIONS", kind="mention", status="active"))
    review = []
    for r in g.review:
        if r["status"] == "open":
            review.append(r["kind"] + ": " + (json.dumps(r.get("proposal", {}).get("action")) if "proposal" in r else json.dumps({k: v for k, v in r.items() if k in ("text", "head", "relation", "tail", "reasons")}, default=str)))
    data = json.dumps(dict(nodes=nodes, edges=edges, review=review, metrics={k: v for k, v in metrics.items() if not isinstance(v, (list, dict))}), default=str)
    page = _TEMPLATE.replace("__DATA__", data.replace("</", "<\\/")).replace("__TITLE__", html.escape(title))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


_TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
:root{--bg:#fff;--fg:#111827;--mut:#6b7280;--card:#f3f4f6;--bd:#d1d5db}
@media (prefers-color-scheme:dark){:root{--bg:#0f172a;--fg:#e5e7eb;--mut:#94a3b8;--card:#1e293b;--bd:#334155}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{padding:12px 16px;border-bottom:1px solid var(--bd);display:flex;flex-wrap:wrap;gap:16px;align-items:center}
h1{font-size:16px;margin:0}main{display:grid;grid-template-columns:1fr 340px;height:calc(100vh - 56px)}
@media(max-width:800px){main{grid-template-columns:1fr;grid-template-rows:60vh auto;height:auto}}
#net{border-right:1px solid var(--bd)}aside{padding:12px 16px;overflow:auto}
.card{background:var(--card);border-radius:8px;padding:10px 12px;margin-bottom:12px}
label{color:var(--mut)}input[type=date]{background:var(--card);color:var(--fg);border:1px solid var(--bd);border-radius:6px;padding:2px 6px}
table{width:100%;border-collapse:collapse}td{padding:2px 0;vertical-align:top}td:first-child{color:var(--mut);padding-right:8px}
h2{font-size:13px;margin:0 0 6px;color:var(--mut);text-transform:uppercase;letter-spacing:.04em}
</style></head><body>
<header><h1>__TITLE__</h1>
<label>As of (real-world) <input type="date" id="asof"></label>
<label><input type="checkbox" id="closed" checked> show closed/quarantined</label>
<label><input type="checkbox" id="docs"> show provenance (documents)</label></header>
<main><div id="net"></div><aside>
<div class="card" id="sel"><h2>Selection</h2><div>Click a node or edge.</div></div>
<div class="card"><h2>Metrics</h2><table id="met"></table></div>
<div class="card"><h2>Review queue</h2><div id="rev"></div></div></aside></main>
<script>
const D=__DATA__;
const css=getComputedStyle(document.documentElement);
const nodes=new vis.DataSet(),edges=new vis.DataSet();
const net=new vis.Network(document.getElementById('net'),{nodes,edges},{
 nodes:{shape:'dot',size:16,font:{color:css.getPropertyValue('--fg')}},
 edges:{arrows:'to',font:{size:10,align:'middle',color:css.getPropertyValue('--mut')},smooth:{type:'dynamic'}},
 physics:{solver:'forceAtlas2Based',stabilization:{iterations:150}}});
function visibleEdge(e){
 if(e.kind==='mention')return document.getElementById('docs').checked;
 const asof=document.getElementById('asof').value, showC=document.getElementById('closed').checked;
 if(e.status!=='active')return showC;
 if(asof){ if(e.vf&&e.vf>asof)return false; if(e.vt&&e.vt<=asof)return false; }
 else if(e.vt&&!showC)return false;
 return true;}
function render(){
 const es=D.edges.filter(visibleEdge);
 const used=new Set();es.forEach(e=>{used.add(e.from_);used.add(e.to)});
 const showDocs=document.getElementById('docs').checked;
 nodes.clear();edges.clear();
 nodes.add(D.nodes.filter(n=>n.kind==='entity'||showDocs).map(n=>({id:n.id,label:n.label,color:n.color,
   shape:n.kind==='doc'?'square':'dot',size:n.kind==='doc'?9:(used.has(n.id)?16:10),
   borderWidth:used.has(n.id)||n.kind==='doc'?1:3,title:n.group})));
 edges.add(es.map(e=>({id:e.id,from:e.from_,to:e.to,label:e.kind==='mention'?'':e.label,
   dashes:e.kind==='mention'||e.status!=='active'||!!e.vt,width:e.kind==='mention'?0.5:1+(e.conf||0)*2,
   color:{color:e.status==='quarantined'?'#ef4444':(e.vt?'#94a3b8':(e.kind==='mention'?'#64748b55':'#6b7280'))}})));}
['asof','closed','docs'].forEach(i=>document.getElementById(i).addEventListener('change',render));
render();
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
net.on('click',p=>{const s=document.getElementById('sel');
 if(p.nodes.length){const n=D.nodes.find(x=>x.id===p.nodes[0]);
  s.innerHTML='<h2>'+esc(n.group)+'</h2><b>'+esc(n.label)+'</b><div>'+esc(n.profile)+'</div><table><tr><td>aliases</td><td>'+esc(n.aliases.join(', '))+'</td></tr><tr><td>emails</td><td>'+esc(n.emails.join(', '))+'</td></tr><tr><td>mentions</td><td>'+n.mentions+'</td></tr></table>';}
 else if(p.edges.length){const e=D.edges.find(x=>x.id===p.edges[0]);if(e.kind==='rel')
  s.innerHTML='<h2>Fact</h2><b>'+esc(e.type)+'</b><table><tr><td>status</td><td>'+e.status+'</td></tr><tr><td>valid_from</td><td>'+esc(e.vf)+' ('+esc(e.basis)+')</td></tr><tr><td>valid_till</td><td>'+esc(e.vt)+'</td></tr><tr><td>created_at</td><td>'+e.created+'</td></tr><tr><td>confidence</td><td>'+e.conf+'</td></tr><tr><td>evidence</td><td>'+e.ev+'</td></tr><tr><td>support</td><td>'+esc(e.support)+'</td></tr></table>';}});
document.getElementById('met').innerHTML=Object.entries(D.metrics).map(([k,v])=>'<tr><td>'+esc(k)+'</td><td>'+esc(v)+'</td></tr>').join('');
document.getElementById('rev').innerHTML=D.review.length?D.review.map(r=>'<div>• '+esc(r)+'</div>').join(''):'<span style="color:var(--mut)">empty</span>';
</script></body></html>"""
