// Exercise the offline user view against the archived model run and the original scans.
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");

const root = path.resolve(__dirname, "../../..");
const dependencies = path.join(root, "_planproof_main/frontend/node_modules");
const {chromium} = require(path.join(dependencies, "playwright"));
const {rows} = require(path.join(root, ".brain/free-agent/20261124/vision-evidence.json"));
const reviewed = require(path.join(root, ".brain/free-agent/20261125/visual-review.json")).rows;
const sheets = new Map(require("../sheets.json").map(sheet => [sheet.id, sheet]));
const defaultFile = path.join(root, ".artifacts/direct-review-20261124/PlanProof-Antworten.html");
const displayed = new Map();
// Independent replay of the known malformed recordings for comparison with the Python projection.
for (const row of rows.filter(row => !row.response.evidence.length)) {
  const raw = row.response.raw_model_text;
  const repaired = raw.replace(/(\d)"(?= wide| vs|\)|")/g, '$1\\"');
  const doc = JSON.parse(repaired);
  const sources = doc.sources ?? doc.claims.flatMap(c => c.sources);
  row.response.answer = doc.answer;
  row.response.evidence = sources.map((s,i) => ({id:"E"+(i+1),text:s.label,
    bbox:s.box.map((n,k) => n*row.original_size[k%2]/1000)}));
}

async function checkQuestion(page, row) {
  const sheet = sheets.get(row.sheet_id);
  assert.equal(await page.locator("#question").textContent(), row.question, row.id);
  const q = displayed.get(row.id);
  assert.equal(await page.locator("#answer").textContent(), q.answer, row.id);
  assert.equal(q.model_answer ?? q.answer, row.response.answer, row.id);
  assert.equal(await page.locator("#context").textContent(), row.context?.selection_text || "", row.id);
  assert.equal(await page.locator("#proof h2").first().innerText(),"Begründung am Plan");
  assert.deepEqual(await page.locator("button[data-mode=model]").allTextContents(),
    row.response.evidence.map(m => m.id+m.text),row.id);
  await page.locator("#source-layer").selectOption("model");
  const report = await page.evaluate(async () => {
    const image = document.querySelector("#drawing");
    const overlay = document.querySelector("#overlay");
    await image.decode();
    const src = image.currentSrc;
    const hashes = window.testSourceHashes ??= new Map();
    if (!hashes.has(src)) {
      const raster = await (await fetch(src)).arrayBuffer();
      const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", raster));
      hashes.set(src, Array.from(digest, n => n.toString(16).padStart(2, "0")).join(""));
    }
    const view = overlay.viewBox.baseVal;
    const frame = image.getBoundingClientRect();
    const first = new DOMPoint(0, 0).matrixTransform(overlay.getScreenCTM());
    const last = new DOMPoint(view.width, view.height).matrixTransform(overlay.getScreenCTM());
    const marks = Array.from(overlay.querySelectorAll("rect[data-evidence]"), rect => {
      const {x,y,width,height} = rect.getBBox();
      const style = getComputedStyle(rect);
      return {id:rect.dataset.evidence, bounds:[x,y,x+width,y+height],
        visible:rect.checkVisibility() && style.stroke !== "none" && parseFloat(style.strokeWidth) > 0};
    });
    const otherShapes = overlay.querySelectorAll("rect:not([data-evidence]),path,circle,ellipse,line,polyline,polygon,image,use,foreignObject");
    return {hash:hashes.get(src), size:[image.naturalWidth,image.naturalHeight],
      view:[view.x,view.y,view.width,view.height], marks, otherShapes:otherShapes.length,
      alignment:[first.x-frame.left, first.y-frame.top, last.x-frame.right, last.y-frame.bottom],
      width:frame.width, height:frame.height};
  });
  assert.equal(report.hash, sheet.sha256, `Original raster for ${row.id}`);
  assert.deepEqual(report.size, [sheet.width,sheet.height]);
  assert.deepEqual(report.view, [0,0,sheet.width,sheet.height]);
  assert(report.width > 30 && report.height > 30, `Drawing visible for ${row.id}`);
  assert(report.alignment.every(delta => Math.abs(delta) < 1.25), `Drawing and overlay aligned for ${row.id}`);
  assert.equal(report.otherShapes, 0, `Unexpected drawings in overlay for ${row.id}`);
  const expected = new Map(row.response.evidence.map(mark => [mark.id,mark]));
  assert.deepEqual(report.marks.map(mark => mark.id).sort(), [...expected.keys()].sort(), row.id);
  for (const mark of report.marks) {
    assert(mark.visible, `Visible model mark ${row.id}/${mark.id}`);
    const target = expected.get(mark.id).bbox;
    assert(mark.bounds.every((value,i) => Math.abs(value-target[i]) < .01), `Model coordinates for ${row.id}/${mark.id}`);
  }
  return report.width;
}

async function checkPrint(page, row) {
  const bytes = await page.pdf({preferCSSPageSize:true, printBackground:true});
  const pdfjs = await import(pathToFileURL(path.join(dependencies, "pdfjs-dist/legacy/build/pdf.mjs")).href);
  const task = pdfjs.getDocument({data:new Uint8Array(bytes)});
  try {
    const document = await task.promise;
    const text = [];
    let originalCount = 0;
    for (let i=1; i<=document.numPages; i++) {
      const sheet = await document.getPage(i);
      const words = await sheet.getTextContent();
      text.push(...words.items.map(item => item.str));
      const operators = await sheet.getOperatorList();
      originalCount += operators.fnArray.filter(op => op === pdfjs.OPS.paintImageXObject).length;
    }
    const content = text.join(" ").replace(/\s+/g," ");
    assert(content.includes(row.question) && content.includes(displayed.get(row.id).answer), "Print contains the visible question and answer");
    assert.equal(originalCount, 1, "Print contains one full original drawing");
    assert(content.includes("Begründung am Plan"));
  } finally {
    await task.destroy();
  }
}

async function verify(filename) {
  const cache = path.join(process.env.LOCALAPPDATA, "ms-playwright");
  const executablePath = fs.readdirSync(cache)
    .filter(name => name.startsWith("chromium_headless_shell-")).sort().reverse()
    .map(name => path.join(cache,name,"chrome-headless-shell-win64/chrome-headless-shell.exe"))
    .find(file => fs.existsSync(file));
  for (const sheet of sheets.values()) {
    const original = fs.readFileSync(path.join(root,sheet.path));
    assert.equal(crypto.createHash("sha256").update(original).digest("hex"), sheet.sha256);
  }
  const browser = await chromium.launch({headless:true,executablePath});
  try {
    const context = await browser.newContext({offline:true, viewport:{width:1360,height:900},hasTouch:true});
    const page = await context.newPage();
    const errors = [], remote = [];
    page.on("pageerror", error => errors.push(String(error)));
    context.on("request", req => {if (/^https?:/.test(req.url())) remote.push(req.url());});
    const url = pathToFileURL(filename).href;
    await page.goto(url+"#Q01");
    const payload = await page.locator("#dataset").evaluate(node => {
      const data = JSON.parse(node.textContent);
      return {keys:Object.keys(data).sort(), questions:data.questions};
    });
    assert.deepEqual(payload.keys, ["questions","review","sheets"], "No other data sources in the offline packet");
    for (const q of payload.questions) displayed.set(q.id,q);
    assert.deepEqual(displayed.get("Q02").assessment.primary_ids, ["O1","O2"]);
    assert(displayed.get("Q04").assessment.primary_ids.includes("O1"));
    for (const id of ["Q07","Q11"]) {
      assert.equal(displayed.get(id).assessment.status,"verified");
      assert.deepEqual(displayed.get(id).assessment.primary_ids,["T1"]);
    }
    assert.match(displayed.get("Q15").answer,/No\.?\s*2/);
    for (const id of ["Q17","Q28","Q36"]) assert.equal(displayed.get(id).assessment.status,"partial");
    assert.notEqual(displayed.get("Q28").answer, displayed.get("Q28").model_answer);
    assert.equal(rows.length,40);
    assert.equal(await page.locator("#prev").isDisabled(),true);
    await checkPrint(page,rows[0]);
    for (const [i,row] of rows.entries()) {
      if (i) await page.locator("#next").click();
      const q = displayed.get(row.id);
      const primary = q.assessment?.primary_ids || [];
      if (primary.length) {
        assert.equal(await page.locator("#source-layer").inputValue(), "proof");
        assert.deepEqual(await page.locator("#overlay [data-tool]").evaluateAll(ns => ns.map(n => n.dataset.evidence)), primary);
        const first = page.locator('button[data-mode="proof"]').first();
        await first.click();
        await assertInStage(page,primary[0]);
        await page.locator("#source-layer").selectOption("original");
        assert.equal(await page.locator("#overlay [data-evidence]").count(),0);
      }
      await checkQuestion(page,row);
      if (row.id === "Q07" && q.room_trace?.some(t=>t.recognition?.selected_id)) {
        await page.locator("#source-layer").selectOption("room-review-map");
        assert(await page.locator("#overlay [data-geometry=room_review_map]").count()>0);
        assert.equal(await page.locator("#overlay [data-geometry=room_inventory]").count(),0);
      }
      if (row.id === "Q11") {
        const watch = q.room_trace.find(t => t.label === "Watch Room");
        assert(watch?.marks.some(m => m.kind === "wall"));
        assert(watch?.marks.some(m => ["threshold", "door"].includes(m.kind)));
        assert(watch.status !== "closed", "The ramp and unconfirmed sides cannot pass as a closed room");
        await page.getByRole("button",{name:"Im Plan zeigen",exact:true}).click();
        assert.equal(await page.locator("#source-layer").inputValue(), "room");
        assert.equal(await page.locator("#overlay [data-geometry=area]").count(),0);
        const rec = watch.recognition;
        if (rec) {
          assert.equal(rec.selected_id,null,"The Junction mask across the ramp cannot be a selected room");
          assert(rec.candidates.some(p=>p.source==="junction"));
          assert(await page.locator("#overlay [data-geometry=native_wall]").count()>0);
          assert(await page.locator("#overlay [data-geometry=native_threshold]").count()>0);
          if (rec.opening_checks) {
            const doors = rec.opening_checks.filter(check=>check.status==="confirmed");
            assert.equal(doors.length,3);
            for (const door of doors) {
              const button = page.locator(`button[data-room-stage="${door.id}"]`);
              await button.click();
              assert.equal(await button.getAttribute("aria-pressed"),"true");
              const shapes = page.locator("#overlay [data-geometry]");
              assert.deepEqual(await shapes.evaluateAll(nodes=>nodes.map(node=>node.dataset.evidence)),door.mark_ids);
              assert.equal(await page.locator("#overlay [data-geometry=opening_band]").count(),1);
              assert.equal(await page.locator("#overlay [data-geometry=opening_jamb]").count(),2);
              assert.equal(await page.locator("#overlay [data-geometry=native_threshold]").count(),1);
              await assertInStage(page,door.mark_ids[0]);
            }
            await page.getByText(/^Offene Zuordnungen/).click();
            await page.locator("button[data-opening-status=unresolved]").first().click();
            assert.equal(await page.locator("#overlay [data-geometry=native_threshold]").count(),0);
            assert.equal(await page.locator("#overlay [data-geometry=opening_unresolved]").count(),1);
          }
          await page.getByText("Konturen und Quellen vergleichen",{exact:true}).click();
          await page.getByRole("button",{name:"Junction-Raummaske",exact:true}).click();
          assert.equal(await page.locator("#overlay [data-geometry=room_proposal][data-provisional]").count(),1);
          await page.getByRole("button",{name:"Im Plan zeigen",exact:true}).click();
        } else {
          assert.equal(await page.locator("#overlay [data-geometry]").count(),watch.marks.length);
        }
        assert.equal(await page.locator("#overlay [data-geometry=threshold][data-provisional]").count(),
                     watch.marks.filter(m=>m.kind==="threshold" && m.provisional && !rec?.superseded_doors?.includes(m.id)).length);
        const zoom = await page.locator("#zoom").innerText();
        const openingButton = page.getByRole("button",{name:rec ? "Türen und Lücken" : "Schwellen und Lücken"});
        await openingButton.click();
        assert.equal(await page.locator("#overlay [data-geometry=wall]").count(),0);
        assert.equal(await page.locator("#zoom").innerText(),zoom);
        assert.equal(await openingButton.getAttribute("aria-pressed"),"true");
        if (!rec) {
          const threshold = watch.marks.find(m => m.kind === "threshold" || m.kind === "door");
          await page.getByText("Einzelne Prüfpunkte und Kanten",{exact:true}).click();
          await page.locator(`button[data-mode=room][data-source="${threshold.id}"]`).click();
          await assertInStage(page,threshold.id);
          assert.equal(await page.locator("#overlay [data-selected]").getAttribute("points"),
                       threshold.line.map(p => p.join(",")).join(" "));
        }
        await page.getByRole("button",{name:"Porch",exact:true}).click();
        assert.equal(await page.getByRole("button",{name:"Porch",exact:true}).getAttribute("aria-pressed"),"true");
        const mark = row.response.evidence[2];
        if (q.assessment) await page.getByText("Modellvorschlag und ursprüngliche Fundstellen",{exact:true}).click();
        await page.locator("button[data-mode=model][data-source=E3]").click();
        assert.equal(await page.locator("#overlay [data-selected]").getAttribute("data-evidence"),mark.id);
        await assertInStage(page,"E3");
        await page.getByText("Sichtprüfung am Original",{exact:true}).click();
        await page.locator("button[data-source=A2]").click();
        await assertInStage(page,"A2");
        assert.equal(await page.locator("#overlay [data-review]").count(),reviewed.find(r => r.id === row.id).evidence.length);
        assert((await page.locator("#layer").innerText()).includes("Sichtprüfung"));
        await page.locator("#group").click();
        await checkQuestion(page,row);
        assert.equal(await page.locator("#overlay [data-review]").count(),0);
      }
      if (row.id === "Q25") {
        await page.getByRole("button",{name:"Stelle im Plan auswählen"}).click();
        await page.locator("#stage").press("Enter");
        assert.equal(await page.locator(".user-point").count(),1);
        const pending = page.waitForEvent("download");
        await page.getByRole("button",{name:"Folgefrage mit Auswahl speichern"}).click();
        const stream = await (await pending).createReadStream();
        const chunks = [];
        for await (const chunk of stream) chunks.push(chunk);
        const next = JSON.parse(Buffer.concat(chunks).toString());
        assert.equal(next.context.sheet_sha256,sheets.get(row.sheet_id).sha256);
        assert.deepEqual(next.context.original_size,row.original_size);
        assert.equal(next.question,row.question);
        assert(next.context.selection_point_px.every((p,i)=>p>=0 && p<row.original_size[i]));
      }
    }
    assert.equal(await page.locator("#next").isDisabled(),true);
    assert(rows.every(row => row.response.evidence.length));
    assert.equal(rows.reduce((n,row) => n+row.response.evidence.length,0),77);
    await page.setViewportSize({width:390,height:844});
    await page.goto(url+"#Q10");
    await page.locator("#fit").click();
    const fitted = await checkQuestion(page,rows[9]);
    await page.locator("#plus").click();
    const enlarged = await checkQuestion(page,rows[9]);
    assert(enlarged > fitted*1.15, "Mobile zoom enlarges the original with its marks");
    await page.locator("#fit").click();
    assert(Math.abs(await checkQuestion(page,rows[9])-fitted)<2, "Reset fits the whole drawing again");
    await page.locator("#next").click();
    await checkQuestion(page,rows[10]);
    await page.reload();
    await checkQuestion(page,rows[10]);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth+1), "Mobile view fits the viewport");
    await checkPrint(page,rows[10]);
    await page.locator("#jump").selectOption("Q12");
    await checkQuestion(page,rows[11]);
    await page.locator("#prev").click();
    await checkQuestion(page,rows[10]);
    await page.goto(url+"?ansicht=raum#Q11");
    assert.equal(await page.locator("#source-layer").inputValue(),"room");
    assert(await page.locator("#overlay :is([data-geometry=wall],[data-geometry=scan_wall],[data-geometry=native_wall])").count()>0);
    const firstDoor = page.locator("button[data-opening-status=confirmed]").first();
    if (await firstDoor.count()) {
      await firstDoor.click();
      assert.equal(await page.locator("#overlay [data-geometry=opening_jamb]").count(),2);
      assert.match(await page.locator(".opening-review output").innerText(),/belegt/);
    }
    if (await page.locator('#source-layer option[value="rooms"]').count()) {
      await page.locator('#source-layer').selectOption("rooms");
      assert(await page.locator('#overlay [data-geometry=room_inventory]').count()>0);
      await page.getByText("Raumkarte des gesamten Blatts",{exact:true}).click();
      const room = page.locator('button[data-mode="rooms"]').first();
      await room.click();
      assert.equal(await room.getAttribute("aria-pressed"),"true");
    }
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth+1), "Mobile room controls fit the viewport");
    const standalone = path.join(path.dirname(filename), "PlanProof-Raumprobe.html");
    if (fs.existsSync(standalone)) {
      await page.setViewportSize({width:1360,height:900});
      await page.goto(pathToFileURL(standalone).href);
      assert.equal(await page.locator("#source-layer").inputValue(),"room");
      assert.equal(await page.locator("#overlay :is([data-geometry=area],[data-geometry=room_proposal])").count(),1);
      assert.equal(await page.locator("button[data-mode=model]").count(),0);
      await page.getByRole("button",{name:"Stelle im Plan auswählen"}).click();
      await page.locator("#stage").press("Enter");
      const pending = page.waitForEvent("download");
      await page.getByRole("button",{name:"Folgefrage mit Auswahl speichern"}).click();
      const point = JSON.parse(fs.readFileSync(await (await pending).path(),"utf8"));
      assert.equal(point.context.sheet_sha256,sheets.get("S02").sha256);
      assert.deepEqual(point.context.original_size,[sheets.get("S02").width,sheets.get("S02").height]);
    }
    assert.deepEqual(errors,[]);
    assert.deepEqual(remote,[]);
    console.log("40 answers, 8 original scans, 77 model sources, room overlays, focus, desktop/mobile navigation and print verified offline.");
  } finally {
    await browser.close();
  }
}

async function assertInStage(page,id) {
  const rect = await page.locator(`#overlay [data-evidence="${id}"]`).boundingBox();
  const stage = await page.locator("#stage").boundingBox();
  assert(rect.x >= stage.x && rect.y >= stage.y && rect.x+rect.width <= stage.x+stage.width &&
    rect.y+rect.height <= stage.y+stage.height, `Focused mark ${id} visible in plan viewport`);
}

verify(path.resolve(process.argv[2] || defaultFile)).catch(error => {console.error(error); process.exitCode = 1;});
