"""An offline original-source annotation packet with explicit human attestations."""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

from .records import ANNOTATION_SCHEMA, canonical_hash, file_hash, invalid, source_path
from .workflow import public_manifest


def preview(case, root):
    path = source_path(case, root)
    if file_hash(path) != case["source_sha256"]:
        invalid("Cannot review changed source: " + case["id"])
    if path.suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as document:
            page = document[case["page_index"]]
            # Reviewer previews must not allocate an A0 sheet at unbounded pixel
            # count. Original source bytes remain available in the source packet.
            scale=min(1.5,(4_000_000/max(1,page.rect.width*page.rect.height))**0.5)
            pixels = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            return "data:image/png;base64," + base64.b64encode(pixels.tobytes("png")).decode()
    from PIL import Image, ImageOps
    with Image.open(path) as picture:
        picture = ImageOps.exif_transpose(picture).convert("RGB")
        picture.thumbnail((2000, 2000))
        buffer = io.BytesIO()
        picture.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def build_review(manifest, source_root, destination, *, role="annotation"):
    """No prefilled answer keys or model predictions enter the review packet."""
    if role not in {"annotation", "review"}:
        invalid("Review packet role must be annotation or review")
    public = public_manifest(manifest)
    cached = {}
    cases = []
    for case in public["cases"]:
        identity = (case["source_sha256"], case["page_index"])
        if identity not in cached:
            cached[identity] = preview(case, source_root)
        downloads = []
        for companion in case.get("companions", []):
            path = source_path(companion, source_root)
            if file_hash(path) != companion["source_sha256"]:
                invalid("Cannot review changed companion source")
            downloads.append({"name": path.name, "role": companion["role"],
                              "source_sha256": companion["source_sha256"],
                              "data": "data:application/octet-stream;base64," + base64.b64encode(path.read_bytes()).decode()})
        cases.append({**case, "preview": cached[identity], "companion_downloads": downloads})
    payload = {"schema": ANNOTATION_SCHEMA, "manifest_sha256": canonical_hash(public),
               "role": role, "cases": cases}
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    document = REVIEW_HTML.replace("__ROLE__", role).replace("__PAYLOAD__", serialized)
    destination = Path(destination)
    if destination.exists():
        invalid("Review destination exists; preserve earlier human work")
    destination.write_text(document, encoding="utf-8")
    return {"cases": len(cases), "manifest_sha256": payload["manifest_sha256"],
            "role": role, "status": "pending_human_review", "html_sha256": file_hash(destination)}


REVIEW_HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'nonce-qualification'; connect-src 'none'">
<title>PlanProof independent source __ROLE__</title>
<style>#identity,#question{overflow-wrap:anywhere}</style>
<style>
body{font:16px system-ui;margin:0;background:#f5f7f4;color:#183127}header,main{max-width:1250px;margin:auto;padding:20px}header{background:#e4ece3}input,select,textarea,button{font:inherit;max-width:100%;box-sizing:border-box}button{padding:8px 12px;cursor:pointer}label{display:block;margin:10px 0}input[type=text],input[type=number],textarea{width:100%;padding:7px}textarea{min-height:72px}.grid{display:grid;grid-template-columns: minmax(0,2fr) minmax(260px,1fr);gap:20px}.drawing{position:relative;align-self:start;background:white;touch-action:none}.drawing img{width:100%;display:block}.drawing svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.drawing rect{fill:#e8ab1b33;stroke:#cd8700;stroke-width:2;vector-effect:non-scaling-stroke}#notice{font-weight:600;color:#79451b}small{display:block}fieldset{border:1px solid #b4c6b5}#prior{white-space:pre-wrap;overflow-wrap:anywhere}.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}#progress{margin-left:auto}@media(max-width:800px){.grid{grid-template-columns:1fr}}
</style>
<header><h1>Independent source __ROLE__</h1>
<p>Derive each answer from the original drawing. There are no model answers in this packet. Review is pending until a competent human completes and exports it; a checkbox is a recorded attestation, not proof of identity.</p>
<div class="row"><label>Human identity <input id="actor" type="text" autocomplete="off"></label><label>Competent languages (comma separated codes)<input id="languages" type="text" placeholder="en,de,fi,fr"></label><label>Resume an exported file <input id="resume" type="file" accept="application/json"></label></div>
<fieldset><legend>Human attestations</legend>
<label><input id="human" type="checkbox"> I am a human annotator/reviewer competent in the listed languages.</label>
<label><input id="independent" type="checkbox"> I independently checked the supplied source and derived the answers; I did not use candidate predictions.</label>
<label><input id="notmodel" type="checkbox"> These are my human judgements, not automatically approved generated labels.</label></fieldset>
<div class="row"><button id="previous">Previous</button><button id="next">Next</button><button id="export">Export human work</button><span id="progress"></span></div><p id="notice" role="status">Pending human review. Save exports regularly; the packet does not transmit data.</p></header>
<main><h2 id="question"></h2><p id="identity"></p><div id="companions" class="row"></div><div class="grid"><div>
<div id="drawing" class="drawing"><img id="picture" draggable="false" alt="Original selected source page"><svg id="anchors" viewBox="0 0 1000 1000" preserveAspectRatio="none"></svg></div>
<small>Drag to mark source evidence. Boxes use normalized original displayed-page coordinates, 0–1000. Mark all relevant regions or one enclosing evidence region; explain the counting convention.</small><button id="clear">Clear source regions</button>
</div><section><label>Answerability <select id="answerable"><option value="">Not decided</option><option value="yes">Answerable from supplied source</option><option value="no">Unanswerable / clarification required</option></select></label>
<label>Expected value or text <input id="expected" type="text"></label><label>Answer type <select id="answerType"><option value="numeric">Numeric</option><option value="text">Printed text</option></select></label>
<label>Unit <input id="unit" type="text" placeholder="count, m2, m, text"></label><label>Absolute tolerance <input id="absolute" type="number" min="0" step="any" value="0"></label><label>Relative tolerance (fraction, e.g. 0.02)<input id="relative" type="number" min="0" step="any" value="0"></label>
<label>Missing fact for unanswerable requests <textarea id="missing"></textarea></label><label>Accepted alternative missing-fact wording, one per line <textarea id="acceptedMissing"></textarea></label><label>Accepted alternative text answers, one per line <textarea id="acceptedText"></textarea></label>
<label>Counting convention / evidence / ambiguity notes <textarea id="notes"></textarea></label>
<label><input id="checked" type="checkbox"> I completed this source check.</label>
<p>Reviewers should enter their own answer before comparing with a first annotation. Export annotation and review files separately, then use merge-reviews; disagreements require explicit human adjudication.</p>
</section></div></main>
<script nonce="qualification" id="payload" type="application/json">__PAYLOAD__</script>
<script nonce="qualification">
'use strict';
const packet=JSON.parse(document.getElementById('payload').textContent),byId=id=>document.getElementById(id),records=new Map();
let index=0,start=null,activePointer=null,boxes=[];
const fields=['answerable','expected','answerType','unit','absolute','relative','missing','acceptedMissing','acceptedText','notes','checked'];
function save(){const c=packet.cases[index],r={case_id:c.id,source_sha256:c.source_sha256,page_index:c.page_index,source_anchors:boxes.map(b=>({bbox:b,source_sha256:c.source_sha256,page_index:c.page_index}))};for(const field of fields)r[field]=byId(field).type==='checkbox'?byId(field).checked:byId(field).value;records.set(c.id,r)}
function paint(){const svg=byId('anchors');svg.replaceChildren();for(const b of boxes){const rect=document.createElementNS('http://www.w3.org/2000/svg','rect');for(const [key,value]of Object.entries({x:b[0],y:b[1],width:b[2]-b[0],height:b[3]-b[1]}))rect.setAttribute(key,value);svg.appendChild(rect)}}
function show(){const c=packet.cases[index],r=records.get(c.id)||{};byId('question').textContent=c.question;byId('identity').textContent=`${c.id} · ${c.family} · ${c.language} · ${c.source_path} · page ${c.page_index+1} · SHA256 ${c.source_sha256}`;byId('picture').src=c.preview;byId('companions').replaceChildren();for(const item of c.companion_downloads||[]){const link=document.createElement('a');link.href=item.data;link.download=item.name;link.textContent='Save supplied '+item.role+': '+item.name;link.title='SHA256 '+item.source_sha256;byId('companions').appendChild(link)}boxes=(r.source_anchors||[]).map(a=>a.bbox);for(const field of fields){const e=byId(field);if(e.type==='checkbox')e.checked=!!r[field];else e.value=r[field]??({answerType:c.family==='text'?'text':'numeric',unit:c.unit||'',absolute:0,relative:0}[field]??'')}paint();byId('progress').textContent=`${index+1}/${packet.cases.length}, ${[...records.values()].filter(r=>r.checked).length} checked`;byId('previous').disabled=index===0;byId('next').disabled=index===packet.cases.length-1}
byId('previous').onclick=()=>{save();index--;show()};byId('next').onclick=()=>{save();index++;show()};byId('clear').onclick=()=>{boxes=[];paint();save()};
const drawing=byId('drawing');function point(e){const r=drawing.getBoundingClientRect();return[Math.max(0,Math.min(1000,(e.clientX-r.left)/r.width*1000)),Math.max(0,Math.min(1000,(e.clientY-r.top)/r.height*1000))].map(Math.round)}
function releasePointer(){if(activePointer!==null&&drawing.hasPointerCapture(activePointer))drawing.releasePointerCapture(activePointer);start=null;activePointer=null}
drawing.ondragstart=e=>e.preventDefault();
drawing.onpointerdown=e=>{if(e.button!==0||start)return;e.preventDefault();start=point(e);activePointer=e.pointerId;drawing.setPointerCapture(e.pointerId)};
drawing.onpointerup=e=>{if(!start||e.pointerId!==activePointer)return;e.preventDefault();const end=point(e),b=[Math.min(start[0],end[0]),Math.min(start[1],end[1]),Math.max(start[0],end[0]),Math.max(start[1],end[1])];releasePointer();if(b[2]>b[0]&&b[3]>b[1])boxes.push(b);paint();save()};
drawing.onpointercancel=releasePointer;
byId('resume').onchange=async e=>{try{const data=JSON.parse(await e.target.files[0].text());if(data.manifest_sha256!==packet.manifest_sha256||data.role!==packet.role)throw Error('The file belongs to another manifest or role');const known=new Set(packet.cases.map(c=>c.id));for(const r of data.draft_cases||[]){if(!known.has(r.case_id))throw Error('Unknown case in resume file');records.set(r.case_id,r)}byId('actor').value=data.actor?.actor_id||'';byId('languages').value=(data.actor?.languages||[]).join(',');for(const id of ['human','independent','notmodel'])byId(id).checked=false;show();byId('notice').textContent='Work resumed. Re-check attestations before final export.'}catch(err){byId('notice').textContent=err.message}};
byId('export').onclick=()=>{save();const actor={actor_id:byId('actor').value.trim(),actor_type:byId('human').checked?'human':'unverified',languages:byId('languages').value.split(',').map(v=>v.trim()).filter(Boolean),attested_independent:byId('independent').checked&&byId('notmodel').checked,attested_source_checked:byId('independent').checked,attested_without_predictions:byId('independent').checked};const labels=[];for(const r of records.values()){if(!r.checked)continue;const c=packet.cases.find(c=>c.id===r.case_id),answerable=r.answerable==='yes';if(!r.answerable)continue;const expected=r.answerType==='numeric'?Number(r.expected):r.expected;if(answerable&&r.answerType==='numeric'&&(r.expected.trim()===''||!Number.isFinite(expected))){byId('notice').textContent='Numeric expected values must be finite: '+c.id;return}labels.push({case_id:c.id,answerable,expected:answerable?expected:null,answer_type:r.answerType,unit:r.unit,tolerance:{absolute:Number(r.absolute),relative:Number(r.relative)},missing_fact:r.missing,accepted_missing_facts:r.acceptedMissing.split('\n').map(x=>x.trim()).filter(Boolean),accepted_text:r.acceptedText.split('\n').map(x=>x.trim()).filter(Boolean),source_anchors:r.source_anchors,notes:r.notes,[packet.role]:actor})}const out={schema:'planproof-qualification-human-export-v1',manifest_sha256:packet.manifest_sha256,role:packet.role,actor,cases:labels,draft_cases:[...records.values()],exported_at:new Date().toISOString()},blob=new Blob([JSON.stringify(out,null,2)+'\n'],{type:'application/json'}),link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download=`PlanProof-${packet.role}-${actor.actor_id||'draft'}.json`;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),500);byId('notice').textContent=`Exported ${labels.length} completed cases; final seal still requires independent annotation and review.`};
show();
</script></html>'''


def report(result, destination):
    """An evaluator-only report, never an input to candidate inference."""
    def escape(value):
        return html.escape(str(value))
    checks = "".join("<tr><td>" + escape(name) + "</td><td>" + escape(check["status"]) + "</td><td>" + escape(check.get("reason", "")) + "</td></tr>"
                     for name, check in result.get("checks", {}).items())
    rows = "".join("<tr>" + "".join("<td>" + escape(row.get(key, "")) + "</td>" for key in
                                      ("case_id", "family", "language", "status", "value", "expected", "correct", "wrong_numeric")) + "</tr>"
                   for row in result.get("cases", []))
    body = ("<h1>PlanProof qualification evidence</h1><p>Mode: " + escape(result.get("mode"))
            + ". Qualified free candidate: <strong>" + escape(result.get("qualified", False))
            + "</strong>. Replaces V6: <strong>" + escape(result.get("replaces_v6", False)) + "</strong>.</p>"
            + "<p>Development/reference agreement is not release qualification. Unknown gates remain unmet. Counts and scope are assessed against independently reviewed original-source labels only when that review exists.</p>"
            + "<h2>Acceptance gates</h2><table><tr><th>Gate</th><th>Status</th><th>Reason</th></tr>" + checks + "</table>"
            + "<h2>Metrics and remaining evidence</h2><pre>" + escape(json.dumps({k: v for k, v in result.items() if k not in {"cases", "attempts"}}, indent=2, ensure_ascii=False))
            + "</pre><h2>Every admitted case</h2><table><tr><th>ID</th><th>Family</th><th>Language</th><th>Status</th><th>Value</th><th>Reference</th><th>Correct</th><th>Wrong numeric</th></tr>" + rows + "</table>")
    Path(destination).write_text("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><meta http-equiv='Content-Security-Policy' content=\"default-src 'none';style-src 'unsafe-inline'\"><title>PlanProof qualification evidence</title><style>body{font:16px system-ui;max-width:1250px;margin:24px auto;padding:16px}table{border-collapse:collapse;display:block;overflow:auto}td,th{padding:9px;border-bottom:1px solid #bbb;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>" + body + "</html>", encoding="utf-8")
