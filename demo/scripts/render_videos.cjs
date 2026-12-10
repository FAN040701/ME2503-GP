/* Deterministic frame recording of the actual local UI, encoded as H.264.
   PLAYWRIGHT_PATH, CHROME_PATH and FFMPEG may select installed tools.
   node render_videos.cjs [compression|cges|inspector|detective|all]
   DETECTIVE_HTML may point to an unmodified, locally saved copy of the existing
   team's webpage; otherwise the published URL is recorded. */
const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright');
const fs=require('fs'),path=require('path'),{spawn}=require('child_process'),{once}=require('events');
const root=path.resolve(__dirname,'..'),out=path.join(root,'videos');fs.mkdirSync(out,{recursive:true});
const jobs={compression:{name:'demo3a_compression_64x',seconds:16,fps:30},cges:{name:'demo3b_cges_disambiguation',seconds:16,fps:30},inspector:{name:'demo2_tless_inspector_backup',seconds:75,fps:30},detective:{name:'demo1_geometry_detective_backup',seconds:35,fps:60}};
async function record(kind){
 const cfg=jobs[kind],width=kind==='detective'?1920:1600,height=kind==='detective'?1080:900;
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--enable-unsafe-swiftshader']});
 const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
 const errors=[];page.on('pageerror',e=>errors.push(String(e)));
 if(kind==='detective'){
  await page.goto(process.env.DETECTIVE_HTML?'file:///'+process.env.DETECTIVE_HTML.replaceAll('\\','/')+'?stage=1':'https://li-wenzhan.github.io/geometry-detective-3dv/?stage=1');
  await page.addStyleTag({content:'body{zoom:1.18}.stage main{max-width:1580px;padding-top:28px}.stage .scene-block canvas{height:470px}.stage .candidate{min-height:90px}.stage .candidate-title{font-size:22px}.stage .distance{font-size:18px}.stage .explanation p{font-size:20px}'});
  await page.waitForFunction(()=>document.querySelector('#remaining').textContent.length>0);
 }else{
  await page.goto('http://127.0.0.1:8765');await page.waitForFunction(()=>window.demo?.ready);
  if(kind!=='inspector'){
   await page.addStyleTag({content:'header,footer,.intro>button,.controls,.instance,.case-control,.view-hint{display:none!important}main{padding:34px 40px}.intro{margin-bottom:26px}.intro h1{font-size:39px}.intro p{font-size:18px}.view-container,body[data-mode=D1] .view-container{height:610px!important}.workspace{grid-template-columns:1.65fr 1fr;gap:24px}.takeaway{margin-top:18px;min-height:70px}.takeaway strong{font-size:20px}aside{gap:16px}.metric strong{font-size:42px}.metric span{font-size:16px}.card{padding:20px}.context{font-size:17px!important;line-height:1.5}.section-label{font-size:13px}.prediction-line strong{font-size:36px}.cad-id{font-size:16px}.view-footer{bottom:20px}.legend{font-size:15px}'});
  } else {
   await page.addStyleTag({content:'footer{display:none}header{height:68px}main{padding-top:16px}.intro{margin-bottom:15px}.intro h1{font-size:31px}.view-container{height:440px}body[data-mode=D1] .view-container{height:355px}.context{font-size:13px!important}.instance img{width:70px;height:70px}.metric strong{font-size:30px}.card{padding:10px 15px}.case-control{padding:4px 12px}.controls{padding:12px 16px}.prediction-line strong{font-size:30px}footer{font-size:11px}.takeaway strong{font-size:16px}'});
  }
  await page.evaluate(async kind=>{
   if(kind==='cges')await demo.setMode('D1');else await demo.setMode('A');
   window.recordAsset=await (await fetch('/api/case/'+demo.state.case_id)).json();
   window.recordBase=demo.lastResult;window.filmPhase=-1;
   window.recordCamera=demo.viewer.camera.position.clone().sub(demo.viewer.controls.target);
  },kind);
 }
 const target=path.join(out,cfg.name+'.mp4');
 const enc=spawn(process.env.FFMPEG||'ffmpeg',['-y','-hide_banner','-loglevel','error','-f','image2pipe','-vcodec','mjpeg','-framerate',String(cfg.fps),'-i','pipe:0','-an','-vf','scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart','-r',String(cfg.fps),target],{stdio:['pipe','ignore','pipe'],windowsHide:true});
 let encErr='';enc.stderr.on('data',c=>encErr+=c);let phase=-1;
 const steps=kind==='inspector'?await page.evaluate(()=>demo.scenes):[];
 for(let f=0;f<cfg.seconds*cfg.fps;f++){
  const t=f/cfg.fps;
  if(kind==='inspector'){
   let i=steps.findLastIndex(x=>x.t<=t);if(i!==phase){await page.evaluate(step=>demo.applyStep(step),steps[i]);phase=i;await page.evaluate(()=>window.recordCamera=demo.viewer.camera.position.clone().sub(demo.viewer.controls.target));console.log(kind,t,steps[i]);}
   await page.evaluate(({t,base})=>{const v=demo.viewer,r=recordCamera;const a=.13*Math.sin((t-base)*.65);v.camera.position.set(r.x*Math.cos(a)-r.z*Math.sin(a),r.y,r.x*Math.sin(a)+r.z*Math.cos(a)).add(v.controls.target);v.controls.update();v.frame()}, {t,base:steps[phase].t});
  } else if(kind==='detective'){
   await page.evaluate(t=>{if(t<10){state.strategy='shared';state.budget=8;state.override=null;}else if(t<20){state.strategy='minimum';state.budget=2;state.override=null;}else{if(window.filmPhase!==2)document.getElementById('remove-back').click();}window.filmPhase=t<10?0:t<20?1:2;state.yaw=-.62+.28*Math.sin(t*.24);state.pitch=.22+.05*Math.sin(t*.3);update();},t);
  } else if(kind==='compression'){
   await page.evaluate(t=>{
    const a=recordAsset,r=recordBase,v=demo.viewer;
    const n=t<4?0:t<7.5?1:t<11.5?2:3;
    v.clear();const clean=a.cc_full.map(i=>a.raw[i]);
    if(n===0){v.points(a.raw,0x94a3b8,4,.75);v.points(a.raw.filter((_,i)=>a.outliers[i]),0xdc4c3e,5,.9)}
    if(n===1){v.points(clean,0x94a3b8,4,.75);v.points(a.raw.filter((_,i)=>a.outliers[i]),0xdc4c3e,5,Math.max(0,1-(t-4)/2))}
    if(n===2){v.points(clean,0x94a3b8,3.5,Math.max(0,.5*(1-(t-7.5)/4)));v.points(r.points,0x0d9488,9)}
    if(n===3){v.points(r.points,0x0d9488,9);v.lines(r.edges.map(([i,j])=>[r.points[i],r.points[j]]),0x0d9488,.16);v.normals(r.points,r.normals)}
    const rawBytes=a.raw.length*3*4;const bytes=n<2?rawBytes:n===2?Math.round(rawBytes+(384-rawBytes)*(t-7.5)/4):384;
    document.getElementById('prediction-caption').textContent='64-ANCHOR CLASSIFIER · SEED 42';
    document.getElementById('heading').textContent=['A depth view contains redundant geometry.','First, clean the observed surface.','Keep 64 spatially distributed anchors.','Encode the relations between points.'][n];
    document.getElementById('subtitle').textContent=['Actual PrimeSense depth · single view · Obj 25','SOR + connected-component filtering','Farthest-point coverage on the clean surface','12-NN PCA normals · 16-NN graph · 9 invariant features'][n];
    document.getElementById('view-label1').textContent=n===0?`${a.raw.length.toLocaleString()} observed points`:n===1?`${clean.length.toLocaleString()} clean points`:'64 observed anchors';
    document.getElementById('readout').innerHTML=`<div class="metric-grid"><div class="card metric"><strong>${n<2?a.raw.length.toLocaleString():'64'}</strong><span>${n<2?'Raw point budget':'Classifier input points'}</span></div><div class="card metric"><strong>${bytes.toLocaleString()} B</strong><span>Coordinate payload ${n<2?'· FP32':n===3?'· FP16':'· transitioning'}</span></div></div>`;
    document.getElementById('context').innerHTML='<div class="card context"><b>64× coordinate compression</b><br>24,576 B FP32 → 384 B FP16<br><br><b>76.99% macro accuracy</b><br>Three-seed T-LESS benchmark<br><br><b>60 / 60 rotated labels preserved</b><br>Verified on the three demo cases.<br><br>Inference runs in FP32; the payload comparison counts stored coordinates.</div>';
    document.getElementById('takeaway').innerHTML='<span>TSG-3D</span><strong>Coverage + physical geometry + learned recognition</strong>';
    const rr=recordCamera,angle=2*Math.PI*t/16;v.camera.position.set(rr.x*Math.cos(angle)-rr.z*Math.sin(angle),rr.y,rr.x*Math.sin(angle)+rr.z*Math.cos(angle)).add(v.controls.target);v.controls.update();v.frame();
   },t);
  }else{
   const p=t<4.5?0:t<7.5?1:t<8.9?2:t<10.3?3:t<11.7?4:5;
   if(p!==phase){await page.evaluate(async p=>{demo.state.selector=p===0?'coverage':p===1?'grad':'cges';demo.state.k=p===0?64:p===1?8:p-1;demo.controls();await demo.infer();window.recordCamera=demo.viewer.camera.position.clone().sub(demo.viewer.controls.target);},p);phase=p;console.log(kind,t,p)}
   await page.evaluate(({t,p})=>{const d=demo.lastResult;document.getElementById('heading').textContent=p===0?'64 coverage points still admit sister CADs.':p===1?'Saliency follows the recognition objective.':p<5?'Select complementary exclusion witnesses.':'Four points make the geometric case.';document.getElementById('subtitle').textContent=p<2?'Obj 01 and Obj 02 · exact triangle distances · tolerance 5 mm':'Actual candidate counts: 30 → 6 → 1 · two points already suffice here';document.getElementById('takeaway').innerHTML='<span>DUAL SUFFICIENCY</span><strong>Geometric exclusion and learned recognition have different sampling needs.</strong>';const v=demo.viewer,rr=recordCamera,angle=.22*Math.sin(t*.45);v.camera.position.set(rr.x*Math.cos(angle)-rr.z*Math.sin(angle),rr.y,rr.x*Math.sin(angle)+rr.z*Math.cos(angle)).add(v.controls.target);v.controls.update();v.frame();},{t,p});
  }
  const frame=await page.screenshot({type:'jpeg',quality:91});
  if(!enc.stdin.write(frame))await once(enc.stdin,'drain');
  if(f===0||f===cfg.seconds*cfg.fps-1)await page.screenshot({path:path.join(out,cfg.name+(f===0?'_first':'_last')+'.png')});
  if(f%(cfg.fps*5)===0)console.log(`${kind}: ${t}/${cfg.seconds}s`);
 }
 enc.stdin.end();const code=await new Promise(resolve=>enc.on('close',resolve));await browser.close();
 if(code||errors.length)throw Error(JSON.stringify({code,encErr,errors}));
 fs.writeFileSync(path.join(root,'qa',cfg.name+'.json'),JSON.stringify({width,height,fps:cfg.fps,seconds:cfg.seconds,frames:cfg.seconds*cfg.fps,source:'Rendered actual UI frames; PyTorch inference at each interactive step',bytes:fs.statSync(target).size},null,2));console.log('DONE',target);
}
(async()=>{const arg=process.argv[2]||'all';for(const k of arg==='all'?['compression','cges','inspector','detective']:[arg])await record(k)})().catch(e=>{console.error(e);process.exit(1)});
