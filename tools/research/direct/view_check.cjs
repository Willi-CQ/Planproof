// Run the standalone review offline, inside an ephemeral browser profile.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const root = path.resolve(__dirname, "../../..");
const {chromium} = require(path.join(root, "_planproof_main/frontend/node_modules/playwright"));

async function checkOpening(page, q, viewport = false) {
  const opening = page.locator("#primary .opening-comparison").first();
  assert(await opening.isVisible(), "Opening evidence missing for " + q.id);
  const pair = opening.locator(".comparison-pair").first();
  const frames = pair.locator(".crop-frame");
  assert.equal(await frames.count(), 2, "Two simultaneous views for " + q.id);
  await page.waitForFunction(sheet => {
    const canvases = document.querySelectorAll("#primary .opening-comparison .comparison-pair .crop-frame canvas");
    return canvases.length >= 2 && Array.from(canvases).every(c => c.dataset.sheet === sheet);
  }, q.sheet);
  const report = await pair.evaluate((el, viewport) => {
    const panels = Array.from(el.querySelectorAll(".crop-frame"));
    const frame = panel => {
      const rect = panel.getBoundingClientRect(), canvas = panel.querySelector("canvas"), svg = panel.querySelector("svg");
      const box = svg.viewBox.baseVal;
      const ctx = canvas.getContext("2d");
      const visibleHeight = Math.min(rect.bottom, window.innerHeight)-Math.max(rect.top, 0);
      return {bounds:[box.x,box.y,box.width,box.height], top:rect.top,
        rendered:rect.width > 50 && rect.height > 12 && (!viewport || visibleHeight >= Math.min(50, rect.height*.6)),
        pixel: Array.from(ctx.getImageData(Math.floor(canvas.width/2), Math.floor(canvas.height/2), 1, 1).data)};
    };
    return panels.map(frame);
  }, viewport);
  assert(report.every(r => r.rendered && r.pixel[3]===255), "Original pixels visible without a comparison toggle for " + q.id);
  assert.deepEqual(report[0].bounds, report[1].bounds, "Pixel-aligned comparison for " + q.id);
  assert(Math.abs(report[0].top-report[1].top)<=1,"Both crops start on the same line for "+q.id);
  assert.deepEqual(report[0].pixel, report[1].pixel, "Both panels use the same original raster for " + q.id);
  assert(await opening.evaluate(el => [".evidence",".arithmetic"].every(selector => {
    const after = document.querySelector("#primary "+selector);
    return !after || !!(el.compareDocumentPosition(after) & Node.DOCUMENT_POSITION_FOLLOWING);
  })), "Comparison precedes diagnostics and arithmetic for " + q.id);
  if (!q.boxes) assert.equal(await opening.locator('[data-source="vision"]').count(),0,"Editorial information cannot become a model annotation");
  if(q.editorial) assert(await opening.locator('[data-source="editorial"]').count()>0,"Editorial geometry is visible at entry for "+q.id);
}

async function verify(filename) {
  const cache = path.join(process.env.LOCALAPPDATA,"ms-playwright");
  const installed = fs.readdirSync(cache).filter(p => p.startsWith("chromium_headless_shell-")).sort().reverse();
  const executablePath = installed.map(p => path.join(cache,p,"chrome-headless-shell-win64/chrome-headless-shell.exe")).find(p => fs.existsSync(p));
  const browser = await chromium.launch({headless:true,executablePath});
  try {
    const context = await browser.newContext({offline:true,viewport:{width:1360,height:900},hasTouch:true});
    const page = await context.newPage();
    const errors=[],remote=[];
    page.on("pageerror",e=>errors.push(String(e)));
    page.on("request",r=>{if (/^https?:/.test(r.url()))remote.push(r.url());});
    await page.goto(pathToFileURL(filename).href);
    const sheet = () => page.waitForFunction(()=>document.querySelector("#drawing").complete && document.querySelector("#drawing").naturalWidth>1000);
    await sheet();
    const model = await page.evaluate(()=>{
      const d = JSON.parse(document.querySelector("#dataset").textContent);
      const rows = d.systems[d.primary].rows;
      return {hasSecondary:d.primary==="vision"&&Boolean(d.systems.reader),history:d.reviews.previous,primary:d.primary,review:d.review,comparison:d.independent.Q01?.evidence.length||0,
              qs:d.questions.map(q=>({id:q.id,sheet:q.sheet_id,text:q.question,answer:rows[q.id].response.answer,boxes:rows[q.id].response.evidence?.length||0,engineering:engineeringReview(rows[q.id].response),relation:problemCodes(rows[q.id].response).includes("explicit_relation_needs_two_targets"),
                arithmetic:d.arithmetic?.[q.id]?.steps||[],editorial:d.editorial?.[q.id]?.evidence.length||0,contourRegions:d.contours?.[q.id]?.evidence.filter(m=>m.region_id!=null&&m.method).map(m=>JSON.stringify([m.method,m.region_id]))||[]}))};
    });
    assert.equal(model.qs.length,40);
    const first = model.qs[0];
    assert.equal(await page.locator("#question").textContent(),first.text);
    if (first.answer) assert.equal(await page.locator("#primary .verbatim").textContent(),first.answer);
    if(model.primary==="vision" && model.history && model.comparison) {
      await checkOpening(page, first, true);
      const initial = page.locator("#primary .opening-comparison").first();
      assert(await initial.locator('[data-source="independent"]').count());
      assert(await initial.locator('[data-source="contour"]').count());
      assert(model.qs.find(q=>q.id==="Q11").editorial>0,"Q11 needs a separately attributed comparison");
    }
    assert.equal(await page.locator("#progress").textContent(),"0 / 40 bewertet");
    const shape=key=>page.locator('#overlay g[data-source="'+key+'"]');
    assert.equal(await shape(model.primary).count(),first.boxes);
    if(first.boxes){
      const crop=page.locator("#primary .source-detail").first();
      await page.waitForFunction(()=>document.querySelector("#primary .source-detail canvas")?.dataset.sheet===current().sheet_id);
      const matchesImage=await crop.evaluate(el=>{
        const actual=el.querySelector("canvas"),svg=el.querySelector("svg");
        const bounds=svg.viewBox.baseVal;
        const expected=document.createElement("canvas");expected.width=actual.width;expected.height=actual.height;
        const ctx=expected.getContext("2d");
        ctx.drawImage(document.getElementById("drawing"),bounds.x,bounds.y,bounds.width,bounds.height,0,0,actual.width,actual.height);
        const pixels=actual.getContext("2d").getImageData(0,0,actual.width,actual.height).data;
        const compare=ctx.getImageData(0,0,expected.width,expected.height).data;
        let delta=0,opaque=0;for(let i=0;i<pixels.length;i+=4){delta+=Math.abs(pixels[i]-compare[i]);opaque+=pixels[i+3]===255;}
        return opaque===pixels.length/4 && delta/opaque<.2;
      });
      assert(matchesImage,"Source preview shows corresponding pixels of the full original");
      const toggle=crop.getByRole("checkbox");await toggle.uncheck();
      assert.equal(await crop.locator("svg").isVisible(),false);assert(await crop.locator("canvas").isVisible());
      assert.equal(await shape(model.primary).count(),first.boxes);
      await toggle.check();
    }
    if(!first.boxes)assert.match(await page.locator("#primary .evidence h2").innerText(),/fehlt/);
    if(model.comparison){
      const state=await page.locator("#primary .evidence").getAttribute("data-state");
      assert.equal(await shape("independent").count(),0);
      await page.locator("#independent > button").click();
      assert.equal(await shape("independent").count(),model.comparison);
      for(let i=0;i<model.comparison;i++){
        await page.locator("#independent .src-btn").nth(i).click();
        assert.notEqual(await page.locator("#zoom").textContent(),"100 %");
      }
      assert.equal(await page.locator("#primary .evidence").getAttribute("data-state"),state);
      assert.equal(await shape(model.primary).count(),first.boxes);
      await page.evaluate(()=>{preparePrint();});
      const sheetFigure = page.locator("#printout > figure").filter({has:page.locator("svg > image")});
      assert.equal(await sheetFigure.locator("image").count(),1);
      assert.equal(await sheetFigure.locator('g[data-source="independent"]').count(),model.comparison);
      assert.equal(await sheetFigure.locator('g[data-source="'+model.primary+'"]').count(),first.boxes);
      assert(await page.locator("#printout .opening-comparison .comparison-pair").count());
      const pdf=await page.pdf({preferCSSPageSize:true,printBackground:true});
      assert.equal(pdf.subarray(0,5).toString(),"%PDF-");assert(pdf.length>100000);
      const {getDocument,OPS}=await import(pathToFileURL(path.join(root,"_planproof_main/frontend/node_modules/pdfjs-dist/legacy/build/pdf.mjs")).href);
      const task=getDocument({data:new Uint8Array(pdf)}),doc=await task.promise,firstPage=await doc.getPage(1);
      assert((await firstPage.getOperatorList()).fnArray.includes(OPS.paintImageXObject),"Printed original drawing");
      const printed=[];for(let n=1;n<=doc.numPages;n++)printed.push(...(await (await doc.getPage(n)).getTextContent()).items.map(i=>i.str));
      const text=printed.join(" ");assert(text.includes(first.text));assert(text.includes("Unabhängiger Schriftzugvergleich"));assert(text.includes(model.review));
      if(first.answer)assert(text.includes(first.answer.slice(0,30)));for(let n=1;n<=model.comparison;n++)assert(text.includes("V"+n));
      await task.destroy();
      if(process.env.PLANPROOF_CHECK_PDF)fs.writeFileSync(process.env.PLANPROOF_CHECK_PDF,pdf);
      await page.locator("#independent > button").click();await page.locator("#fit").click();
    }
    assert.deepEqual(await page.evaluate(()=>{
      const s=sheets.get(current().sheet_id),base={coordinates:"image_pixels",source_sha256:s.sha256,width:s.width,height:s.height};
      const ev={id:"test",bbox:[40,50,90,100]},invalid=[{...ev,bbox:[0,0,0,10]},{...ev,bbox:[-1,5,25,10]},{...ev,bbox:[12,2,60,s.height+1]},{...ev,polygon:[[1,1],[2,2],[3,3]],bbox:null}];
      const marks=(r,t)=>evidenceFor("vision",{response:r,transport:t},s).length;
      return [marks({...base,evidence:[ev]}),...invalid.map(e=>marks({...base,evidence:[e]})),marks({...base,evidence:[ev,ev]}),marks({...base,source_sha256:"bad",evidence:[ev]}),marks({...base,height:500,evidence:[ev]}),marks({...base,width:500,height:500,source_sha256:undefined,evidence:[ev]},{full_frame:true,original_sha256:s.sha256,original_width:s.width,original_height:s.height,payload_width:500,payload_height:500})];
    }),[1,0,0,0,0,0,0,0,0]);
    assert.deepEqual(await page.evaluate(()=>{
      const s=sheets.get(current().sheet_id),r={coordinates:"image_pixels",source_sha256:s.sha256,width:s.width,height:s.height,status:"generated",model_disposition:"answered",evidence_state:"model_cited",
        evidence:[{id:"E1",bbox:[10,10,20,20]},{id:"E2",bbox:[30,30,40,40]}],claims:[{id:"C1",text:"fixture",complete:true,evidence_ids:["E2","E1"]}]};
      const marks=evidenceFor("vision",{response:r},s),card=evidenceBlock(r,"vision",marks);
      const states=[card.dataset.state,card.querySelectorAll(".claim .src-btn").length,card.querySelector(".claim .src-btn").dataset.evidence];
      states.push(evidenceBlock({...r,status:"truncated"},"vision",marks).dataset.state);
      states.push(evidenceBlock({...r,claims:[{...r.claims[0],evidence_ids:["absent"]}]},"vision",marks).dataset.state);
      return states;
    }),["cited",2,"E2","partial","partial"]);
    if (model.hasSecondary) {
      await page.locator("#other > summary").click();
      assert.match(await page.locator("#secondary .system").textContent(),/Vercel/);
      await page.locator("#other > summary").click();
    }
    await page.locator("#plus").click();
    assert.equal(await page.locator("#zoom").textContent(),"160 %");
    await page.locator("#fit").click();
    assert.equal(await page.locator("#zoom").textContent(),"100 %");
    await page.locator('[data-grade="partial"]').click();
    await page.locator("#description-grade").selectOption("incomplete");
    await page.locator("#source-grade").selectOption(first.boxes?"wrong_place":"missing");
    if(first.boxes){await page.locator("#primary .region-review summary").click();await page.locator("#primary [data-fault]").first().check();}
    await page.locator("#note").fill("Browserprüfung, nur temporär.");
    await page.reload();await sheet();
    assert.equal(await page.locator("#progress").textContent(),"1 / 40 bewertet");
    assert.equal(await page.locator("#note").inputValue(),"Browserprüfung, nur temporär.");
    assert.equal(await page.locator("#source-grade").inputValue(),first.boxes?"wrong_place":"missing");
    assert.equal(await page.locator("#description-grade").inputValue(),"incomplete");
    if(model.history){
      await page.locator("#run").selectOption("previous");
      assert.equal(await page.locator("#progress").textContent(),"0 / 40 bewertet");
      assert.equal(await page.locator("#primary .evidence").getAttribute("data-state"),"missing");
      await page.locator('[data-grade="wrong"]').click();
      await page.locator("#run").selectOption(model.primary);
      assert.equal(await page.locator('[data-grade="partial"]').getAttribute("aria-pressed"),"true");
      assert.equal(await page.locator("#note").inputValue(),"Browserprüfung, nur temporär.");
    }
    await page.locator("#open").click();
    assert.equal(await page.locator("#question").textContent(),model.qs[1].text);
    await page.locator("#card").evaluate(el=>{
      function emit(type,x){const e=new Event(type,{bubbles:true});const t={clientX:x,clientY:100};Object.defineProperties(e,{touches:{value:type==="touchstart"?[t]:[]},changedTouches:{value:[t]}});el.dispatchEvent(e);}
      emit("touchstart",280);emit("touchend",90);
    });
    assert.equal(await page.locator("#question").textContent(),model.qs[2].text);
    for(let i=0;i<model.qs.length;i++){
      const q=model.qs[i];await page.locator("#sheets").selectOption(q.sheet);
      await page.locator("#jump").selectOption(String(i));await sheet();
      if(model.primary==="vision" && model.history && model.comparison) await checkOpening(page,q);
      assert.equal(await page.locator("#question").textContent(),q.text);
      if(q.answer)assert.equal(await page.locator("#primary .verbatim").textContent(),q.answer);
      assert.equal(await shape(model.primary).count(),q.boxes,"Default regions for "+q.id);
      const previews=page.locator("#primary .source-detail canvas");
      assert.equal(await previews.count(),q.boxes,"Visible source details for "+q.id);
      await page.waitForFunction(id=>Array.from(document.querySelectorAll("#primary .source-detail canvas")).every(c=>c.dataset.sheet===id),q.sheet);
      if(await page.locator("#contours > button").count()){
        const initial=await shape(model.primary).count();
        await page.locator("#contours > button").click();
        assert.equal(await shape("contour").count(),await page.locator("#contours .source-detail").count());
        if(new Set(q.contourRegions).size<q.contourRegions.length)assert.match(await page.locator("#contours .shared-contour").first().innerText(),/gleiche Kontur/);
        assert.equal(await shape(model.primary).count(),initial);
        await page.locator("#contours > button").click();assert.equal(await shape("contour").count(),0);
      }
      assert.deepEqual(await page.locator("#primary .arithmetic li").allTextContents(),q.arithmetic);
      if(q.arithmetic.length){
        await page.evaluate(()=>preparePrint());
        assert.deepEqual(await page.locator("#printout .arithmetic li").allTextContents(),q.arithmetic);
      }
      if(!q.boxes)assert.equal(await page.locator("#primary .evidence").getAttribute("data-state"),"missing");
      assert.equal(await page.locator('#source-grade [value="supports"]').isDisabled(),!q.boxes||q.engineering);
      if(q.relation)assert(await page.locator("#primary .source-issues li").count());
      if(q.engineering){
        assert.match(await page.locator("#primary .engineering").innerText(),/Tragwerksnachweis fehlt/);
        const printed=await page.evaluate(()=>{preparePrint();return $("printout").innerText||$("printout").textContent;});
        assert.match(printed,/Tragwerksnachweis fehlt/);
      }
      const claims=page.locator("#primary .claim .src-btn");
      if(await claims.count()){
        await claims.first().click();assert.equal(await shape(model.primary).count(),q.boxes);
        const target=await claims.first().getAttribute("data-evidence");
        assert.equal(await shape(model.primary).locator('[stroke-width="4"]').count(),1);
        assert(await page.locator('#overlay g[data-evidence="'+target+'"] [stroke-width="4"]').count());
      }
    }
    await page.setViewportSize({width:390,height:844});
    const overflow=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
    assert(overflow<=1,"Mobile layout overflows by "+overflow+"px");
    const received=page.waitForEvent("download");await page.locator("#export").click();
    const saved=JSON.parse(fs.readFileSync(await (await received).path(),"utf8"));
    assert.equal(saved.rows.length,40);assert.equal(saved.rows[0].grade,"partial");
    assert.equal(saved.rows[0].description_grade,"incomplete");
    assert.equal(saved.review_sha256,model.review);assert.equal(saved.rows[0].evidence_grade,first.boxes?"wrong_place":"missing");
    assert.equal(saved.rows[0].wrong_regions.length,first.boxes?1:0);
    const modified=structuredClone(saved);modified.rows[1].grade="correct";
    for(const review of modified.rows)delete review.description_grade;
    const intervention=model.qs.findIndex(q=>q.engineering&&q.boxes);
    if(intervention>=0&&saved.review_sha256!==saved.validation_sha256){
      delete modified.validation_sha256;
      modified.rows[intervention].evidence_grade="supports";
    }
    page.once("dialog",dialog=>dialog.accept());
    await page.locator("#import").setInputFiles({name:"synthetic-import.json",mimeType:"application/json",buffer:Buffer.from(JSON.stringify(modified))});
    await page.waitForFunction(()=>document.querySelector("#progress").textContent==="2 / 40 bewertet");
    assert.equal(await page.locator("#description-grade").inputValue(),"");
    if(intervention>=0&&saved.review_sha256!==saved.validation_sha256){
      await page.locator("#sheets").selectOption(model.qs[intervention].sheet);await page.locator("#jump").selectOption(String(intervention));
      assert.equal(await page.locator("#source-grade").inputValue(),"");assert(await page.locator("#previous-grade").isVisible());
    }
    modified.validation_sha256="a".repeat(64);
    modified.rows[0].answer={...modified.rows[0].answer,answer:"tampered test case"};
    await page.locator("#import").setInputFiles({name:"tampered-outputs.json",mimeType:"application/json",buffer:Buffer.from(JSON.stringify(modified))});
    await page.waitForFunction(()=>document.querySelector("#notice").textContent.includes("unterscheiden sich"));
    modified.review_sha256="mismatched-run";
    await page.locator("#import").setInputFiles({name:"different-run.json",mimeType:"application/json",buffer:Buffer.from(JSON.stringify(modified))});
    await page.waitForFunction(()=>document.querySelector("#notice").textContent.includes("anderen Antwortstand"));
    if(model.primary==="vision" && model.history && model.comparison){
      const resumed=structuredClone(saved);
      resumed.rows.forEach((r,i)=>{r.grade=i<10?"partial":null;});
      page.once("dialog",dialog=>dialog.accept());
      await page.locator("#import").setInputFiles({name:"ten-reviewed.json",mimeType:"application/json",buffer:Buffer.from(JSON.stringify(resumed))});
      await page.waitForFunction(()=>document.querySelector("#progress").textContent==="10 / 40 bewertet");
      await page.locator("#sheets").selectOption(model.qs[9].sheet);
      await page.locator("#jump").selectOption("9");
      await page.locator("#open").click();
      const q=model.qs[10];
      assert.equal(q.id,"Q11");
      assert.equal(await page.locator("#question").innerText(),q.text);
      await checkOpening(page,q,true);
      assert(await page.locator('#source-grade option[value="supports"]').isDisabled());
      await page.reload();await sheet();
      assert.equal(await page.locator("#question").innerText(),q.text);
      assert.equal(await page.locator("#progress").innerText(),"10 / 40 bewertet");
      await checkOpening(page,q,true);
      if(process.env.PLANPROOF_ENTRY_SHOT) await page.screenshot({path:process.env.PLANPROOF_ENTRY_SHOT});
      const small=await page.locator("#primary .comparison-pair .crop-frame").first().boundingBox();
      await page.locator("#primary .opening-comparison").getByRole("button",{name:"Vergrößern"}).first().click();
      const large=await page.locator("#pair-large .crop-frame").first().boundingBox();
      assert(large.width>1.4*small.width,"Mobile enlargement opens a legible detail");
      await page.locator("#pair-dialog").getByRole("button",{name:"Schließen"}).click();
      assert.equal(await page.locator("#pair-dialog").isVisible(),false);
      await page.locator("#prev").click();
      await page.goto(pathToFileURL(filename).href+"#Q11");await sheet();
      assert.equal(await page.locator("#question").innerText(),q.text);
      await checkOpening(page,q,true);
    }
    assert.deepEqual(errors,[]);assert.deepEqual(remote,[]);
    console.log("Offline OK: 8 drawings, all 40 questions/answers, swipe, zoom, grade persistence, JSON export/import, run protection, smartphone layout. "+filename);
  } finally {await browser.close();}
}
verify(path.resolve(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1;});
