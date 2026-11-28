// Produce the deployed reader's full-frame transport representation for oversize JPEGs.
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const root = path.resolve(__dirname, "../../..");
const { chromium } = require(path.join(root, "_planproof_main/frontend/node_modules/playwright"));
const sheets = require("../sheets.json");
const folder = path.join(root, ".artifacts/direct-review-20261124/reader-transport");
const limit = 4_000_000;

async function main() {
  fs.mkdirSync(folder, { recursive: true });
  const executablePath = path.join(process.env.LOCALAPPDATA, "ms-playwright", "chromium_headless_shell-1234",
    "chrome-headless-shell-win64", "chrome-headless-shell.exe");
  const browser = await chromium.launch({ headless: true, executablePath });
  try {
    const page = await browser.newPage({ offline: true });
    await page.setContent('<input id="image" type="file">');
    const entries = {};
    for (const sheet of sheets) {
      const original = path.join(root,sheet.path);
      const bytes = fs.readFileSync(original);
      if (crypto.createHash("sha256").update(bytes).digest("hex") !== sheet.sha256) throw Error(sheet.id);
      if (bytes.length <= limit) {
        entries[sheet.id] = {path:sheet.path, mime:"image/jpeg", width:sheet.width, height:sheet.height};
        continue;
      }
      await page.locator("#image").setInputFiles(original);
      const result = await page.locator("#image").evaluate(async input => {
        const file = input.files[0];
        const original = await createImageBitmap(file, {imageOrientation:"none"});
        const factor = Math.min(1,3600 / Math.max(original.width,original.height));
        const initial = document.createElement("canvas");
        initial.width = Math.round(original.width * factor);
        initial.height = Math.round(original.height * factor);
        original.close();
        const bitmap = await createImageBitmap(file, {imageOrientation:"none",resizeWidth:initial.width,
          resizeHeight:initial.height,resizeQuality:"high"});
        const ctx=initial.getContext("2d");
        ctx.fillStyle="white"; ctx.fillRect(0,0,initial.width,initial.height);
        ctx.drawImage(bitmap,0,0,initial.width,initial.height); bitmap.close();
        let canvas=initial;
        while(true) {
          for(const [type,quality] of [["image/png",undefined],["image/jpeg",.94],["image/jpeg",.84],["image/jpeg",.72]]) {
            const blob=await new Promise(resolve=>canvas.toBlob(resolve,type,quality));
            if(blob && blob.size<=4_000_000) {
              const data=await new Promise(resolve=>{const reader=new FileReader();
                reader.onload=()=>resolve(reader.result.split(",")[1]); reader.readAsDataURL(blob);});
              return {width:canvas.width,height:canvas.height,mime:blob.type,data};
            }
          }
          const edge=Math.floor(Math.max(canvas.width,canvas.height)*.75);
          if(edge<512) throw Error("Cannot fit image");
          const factor=edge/Math.max(canvas.width,canvas.height);
          const smaller=document.createElement("canvas");
          smaller.width=Math.round(canvas.width*factor); smaller.height=Math.round(canvas.height*factor);
          smaller.getContext("2d").drawImage(canvas,0,0,smaller.width,smaller.height);
          canvas=smaller;
        }
      });
      const dest=path.join(folder,sheet.id+(result.mime==="image/png"?".png":".jpg"));
      fs.writeFileSync(dest,Buffer.from(result.data,"base64"));
      entries[sheet.id]={path:path.relative(root,dest).split(path.sep).join("/"),mime:result.mime,width:result.width,height:result.height};
    }
    fs.writeFileSync(path.join(folder,"transport.json"),JSON.stringify(entries,null,2));
    console.log(Object.keys(entries).length+" transport frames ready");
  } finally { await browser.close(); }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
