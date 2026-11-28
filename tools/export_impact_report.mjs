// Offline browser validation and presentation export. No model/provider requests.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const output = path.resolve(process.argv[2]);
const modulePath = process.env.PLANPROOF_PLAYWRIGHT_MODULE
  || path.resolve('frontend/node_modules/@playwright/test/index.mjs');
const {chromium} = await import(pathToFileURL(modulePath).href);
const browser = await chromium.launch({headless: true,
  ...(process.env.PLANPROOF_CHROMIUM_PATH ? {executablePath: process.env.PLANPROOF_CHROMIUM_PATH} : {})});
try {
  const page = await browser.newPage({viewport: {width: 1280, height: 900}, deviceScaleFactor: 1});
  const errors = [], requests = [];
  page.on('pageerror', error => errors.push(String(error)));
  await page.route('**/*', route => {requests.push(route.request().url());return route.abort();});
  await page.setContent(await fs.readFile(path.join(output, 'Planproof-Impact.html'), 'utf8'));
  const metrics = JSON.parse(await fs.readFile(path.join(output, 'metrics.json'), 'utf8'));
  if (await page.locator('.case-button').count() !== metrics.cases.length) throw new Error('Missing cases');
  if (await page.locator('.case-button.gain').count() !== metrics.gains.length) throw new Error('Incorrect gain markers');
  for (const item of metrics.cases) {
    await page.locator(`[data-case="${item.case}"]`).click();
    if (!(await page.locator('#case-detail').textContent()).includes(`CASE ${item.case} /`)) throw new Error('Case selection failed');
  }
  await page.locator('#time-view').selectOption('both');
  if (!(await page.locator('#time-description').textContent()).includes(`${metrics.both_answered.cases} pairs`)) throw new Error('Conditional timing filter failed');
  await page.locator('#time-view').selectOption('all');
  await page.locator(`[data-case="${metrics.gains[0] || 1}"]`).click();
  await page.screenshot({path: path.join(output, 'dashboard-desktop.png'), fullPage: true});
  await page.setViewportSize({width: 390, height: 844});
  if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)) throw new Error('Mobile overflow');
  await page.screenshot({path: path.join(output, 'dashboard-mobile.png'), fullPage: true});
  await page.close();
  const slide = await browser.newPage({viewport: {width: 1600, height: 900}, deviceScaleFactor: 2});
  slide.on('pageerror', error => errors.push(String(error)));
  await slide.route('**/*', route => {requests.push(route.request().url());return route.abort();});
  await slide.setContent(await fs.readFile(path.join(output, 'Planproof-Impact-Slide.html'), 'utf8'));
  await slide.evaluate(() => document.fonts.ready);
  const bounds = await slide.evaluate(() => {
    const main = document.querySelector('main').getBoundingClientRect();
    return {width: document.documentElement.scrollWidth, height: main.bottom};
  });
  if (bounds.width > 1600 || bounds.height > 900) throw new Error('Slide exceeds page bounds: '+JSON.stringify(bounds));
  await slide.screenshot({path: path.join(output, 'Planproof-Impact-Slide.png')});
  await slide.pdf({path: path.join(output, 'Planproof-Impact-Slide.pdf'), printBackground: true, preferCSSPageSize: true});
  const pdf = await fs.readFile(path.join(output, 'Planproof-Impact-Slide.pdf'));
  const pages = (pdf.toString('latin1').match(/\/Type\s*\/Page\b/g) || []).length;
  if (pages !== 1 || errors.length || requests.length) throw new Error(JSON.stringify({pages, errors, requests}));
  const linePath=path.join(output,'Planproof-Line-Graphs.html');
  const linesExist=await fs.access(linePath).then(()=>true,()=>false);
  if(linesExist){
    const lines=await browser.newPage({viewport:{width:1280,height:900}});
    lines.on('pageerror',error=>errors.push(String(error)));
    await lines.route('**/*',route=>{requests.push(route.request().url());return route.abort();});
    await lines.setContent(await fs.readFile(linePath,'utf8'));
    if(await lines.locator('[role="tab"]').count()!==2)throw new Error('Expected only accuracy and efficiency tabs');
    for(const key of ['correct','time']){
      await lines.locator(`[data-view="${key}"]`).click();
      await lines.locator('#graph').evaluate(img=>img.decode());
      if(await lines.locator(`[data-view="${key}"]`).getAttribute('aria-selected')!=='true')throw new Error('Line graph tab failed');
      for(const ext of ['png','pdf','svg'])await fs.access(path.join(output,await lines.locator('#'+ext).getAttribute('href')));
    }
    await lines.locator('[data-view="correct"]').click();
    await lines.screenshot({path:path.join(output,'line-view-desktop.png'),fullPage:true});
    await lines.setViewportSize({width:390,height:844});
    if(await lines.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw new Error('Line view mobile overflow');
    await lines.close();
  }
  if(errors.length||requests.length)throw new Error(JSON.stringify({errors,requests}));
  const receipt = {cases: metrics.cases.length, allCasesSelectable: true, conditionalTimingChecked: true, lineTabsChecked:linesExist?2:0,
    mobileWidth:390, mobileOverflow:false, slideBounds:bounds, pdfPages:pages, errors, externalRequests:requests};
  await fs.writeFile(path.join(output, 'browser-verification.json'), JSON.stringify(receipt, null, 2));
  console.log(JSON.stringify(receipt));
} finally { await browser.close(); }
