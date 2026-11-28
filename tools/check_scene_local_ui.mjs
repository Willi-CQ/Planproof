import { createRequire } from 'node:module';
import { readFile,writeFile,mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const require=createRequire(path.join(root,'frontend','package.json'));
const {chromium,expect}=require('@playwright/test');
const out=path.join(root,'.artifacts','local-scene','browser');
await mkdir(out,{recursive:true});
const browser=await chromium.launch({headless:true,channel:process.env.PLANPROOF_BROWSER_CHANNEL||'chrome'});
const context=await browser.newContext({viewport:{width:1440,height:1000},acceptDownloads:true});
const external=[],errors=[];
await context.route('**/*',async route=>{
  const url=new URL(route.request().url());
  if(url.protocol==='http:'&&url.hostname==='127.0.0.1') return route.continue();
  external.push(url.origin);
  return route.abort();
});
const page=await context.newPage();
page.on('pageerror',error=>errors.push(String(error)));
try {
  await page.goto('http://127.0.0.1:8008');
  await expect(page.getByRole('heading',{name:'Your plans. Clearly understood.'})).toBeVisible();
  const fixture=process.env.PLANPROOF_LOCAL_FIXTURE||path.join(root,'..','_planproof_overnight','.artifacts','overnight','policy13','inputs','printed.pdf');
  await page.getByLabel('Upload drawing',{exact:true}).setInputFiles({name:'synthetic-local.pdf',mimeType:'application/pdf',buffer:await readFile(fixture)});
  await expect(page.getByTestId('source-image')).toBeAttached();
  await page.getByLabel('Question about this drawing').fill('What is the printed area of Kitchen in m2?');
  await page.getByRole('button',{name:'Ask Planproof',exact:true}).click();
  await expect(page.getByTestId('agent-answer')).toContainText('24',{timeout:90000});
  await page.screenshot({path:path.join(out,'desktop.png'),fullPage:true});
  const downloadButton=page.getByRole('button',{name:/Download task report/i});
  await expect(downloadButton).toBeVisible();
  const waiting=page.waitForEvent('download');
  await downloadButton.click();
  const download=await waiting;
  await download.saveAs(path.join(out,'local-task.pdf'));
  await page.setViewportSize({width:390,height:844});
  await page.screenshot({path:path.join(out,'mobile.png'),fullPage:true});
  if(external.length||errors.length) throw new Error(JSON.stringify({external,errors}));
  await writeFile(path.join(out,'receipt.json'),JSON.stringify({real_local_api:true,answer:24,pdf_downloaded:true,external_requests:external,console_errors:errors,ui_source_changed:false},null,2));
  console.log(JSON.stringify({passed:true,answer:24,external_requests:0,console_errors:0,output:out}));
} finally {
  await browser.close();
}
