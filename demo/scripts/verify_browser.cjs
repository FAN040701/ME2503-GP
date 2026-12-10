const {chromium}=require(process.env.PLAYWRIGHT_PATH || 'playwright');
const fs=require('fs'),path=require('path');
(async()=>{
 const root=path.resolve(__dirname,'..'),errors=[],external=[];
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--enable-unsafe-swiftshader']});
 const context=await browser.newContext({viewport:{width:1920,height:1080},deviceScaleFactor:1});
 await context.route('**/*',route=>{const u=route.request().url();if(!u.startsWith('http://127.0.0.1:8765')&&!u.startsWith('data:')){external.push(u);return route.abort()}return route.continue()});
 const page=await context.newPage();page.on('pageerror',e=>errors.push(String(e)));
 await page.goto('http://127.0.0.1:8765');await page.waitForFunction(()=>window.demo?.ready);
 const checks=[];
 for(const mode of ['A','B','C','D1','D2']){
  await page.evaluate(async mode=>{await demo.setMode(mode);if(mode==='B'){demo.state.sigma=2;await demo.infer()}if(mode==='D1'){demo.state.selector='cges';demo.state.k=4;demo.controls();await demo.infer()}if(mode==='D2'){await demo.loadCase('case_occl_recover_obj24');demo.controls()}},mode);
  await page.waitForTimeout(300);await page.screenshot({path:path.join(root,'qa',`mode_${mode}.png`)});
  checks.push(await page.evaluate(()=>({mode:demo.state.mode,scrollHeight:document.documentElement.scrollHeight,viewport:innerHeight,pred:demo.lastResult.prediction,visibleError:!document.getElementById('error').hidden})));
 }
 await page.keyboard.press('1');await page.waitForFunction(()=>demo.state.mode==='A'&&demo.lastResult.mode==='A');await page.keyboard.press('Space');await page.waitForTimeout(400);checks.push({keyboard:'Space rotation',changed:await page.evaluate(()=>demo.state.angles.some(v=>v!==0))});
 for(const [key,mode] of [['2','B'],['3','C'],['4','D1']]){await page.keyboard.press(key);await page.waitForFunction(mode=>demo.state.mode===mode&&demo.lastResult.mode===mode,mode);checks.push({key,mode})}
 await page.keyboard.press('Space');await page.waitForTimeout(300);checks.push({keyboard:'CGES step',k:await page.evaluate(()=>demo.state.k)});
 await page.keyboard.press('r');await page.locator('#videos').click();checks.push({videosDialog:await page.locator('#video-dialog').isVisible()});await page.keyboard.press('Escape');
 fs.writeFileSync(path.join(root,'qa/browser_checks.json'),JSON.stringify({errors,external,checks,offlineMethod:'All non-local requests blocked by browser routing'},null,2));
 console.log(JSON.stringify({errors,external,checks},null,2));await browser.close();if(errors.length||external.length)process.exit(1);
})().catch(e=>{console.error(e);process.exit(1)});
