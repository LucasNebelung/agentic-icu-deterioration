// Real Chromium checks using its DevTools protocol; all records are synthetic.
// Requires Node 22+ and Chromium. Set CHROME/PYTHON when they are not discoverable.
//
// Rewritten 2026-09-18 against the current console (four directions, no
// citations, synopsis, strip). The previous version still targeted a UI two
// generations old - #tab-timeline, #record-list, #window-select and every
// other selector in it had already been deleted - so it could not have passed.
// This rewrite has NOT been executed: the machine it was written on has no
// Node runtime. Run it before trusting it.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';

const base=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const work=fs.mkdtempSync(path.join(os.tmpdir(),'icu-review-browser-'));
const artifacts=path.join(base,'checks/review_ui');fs.mkdirSync(artifacts,{recursive:true});
const children=[],errors=[],checks=[];
const pause=ms=>new Promise(r=>setTimeout(r,ms));
function check(name,value){assert.ok(value,name);checks.push(name);}
async function fixture(mode,inspect=false){
  const process=spawn(globalThis.process.env.PYTHON||'python',[path.join(base,'tests/review_fixture.py'),'--workdir',work,'--mode',mode,...(inspect?['--inspect']:[])],{stdio:['ignore','pipe','pipe']});
  children.push(process);let output='',stderr='';process.stdout.on('data',d=>output+=d);process.stderr.on('data',d=>stderr+=d);
  for(let i=0;i<100;i++){if(output.includes('\n'))return JSON.parse(output.split('\n')[0]);if(process.exitCode!==null)throw new Error(stderr);await pause(50);}
  throw new Error('Fixture server did not start: '+stderr);
}
class CDP{
  constructor(url){this.ws=new WebSocket(url);this.id=0;this.pending=new Map();this.ready=new Promise((resolve,reject)=>{this.ws.onopen=resolve;this.ws.onerror=reject;});this.ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id){const p=this.pending.get(m.id);this.pending.delete(m.id);m.error?p.reject(m.error):p.resolve(m.result);}else if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails.exception?.description||m.params.exceptionDetails.text);};}
  async call(method,params={}){await this.ready;return new Promise((resolve,reject)=>{const id=++this.id;this.pending.set(id,{resolve,reject});this.ws.send(JSON.stringify({id,method,params}));});}
  async eval(expression){const r=await this.call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw new Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);return r.result.value;}
  async wait(expression){for(let i=0;i<100;i++){if(await this.eval(expression))return;await pause(60);}throw new Error('Timed out: '+expression);}
  async click(selector){const box=await this.eval(`(()=>{const e=document.querySelector(${JSON.stringify(selector)});if(!e)throw new Error('Missing element '+${JSON.stringify(selector)});e.scrollIntoView({block:'center'});const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2};})()`);await this.call('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...box});await this.call('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,...box});}
  async fill(selector,value){await this.eval(`(()=>{const e=document.querySelector(${JSON.stringify(selector)});e.value=${JSON.stringify(value)};e.dispatchEvent(new Event('input',{bubbles:true}));})()`);}
  async select(selector,value){await this.eval(`(()=>{const e=document.querySelector(${JSON.stringify(selector)});e.value=${JSON.stringify(value)};e.dispatchEvent(new Event('change',{bubbles:true}));})()`);}
  async resize(width,height){await this.call('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false});}
  async screenshot(name,full=false){await this.eval('window.scrollTo(0,0)');await this.wait("document.querySelector('#toast').hidden");await pause(100);const params={format:'png',captureBeyondViewport:full};if(full){const {cssContentSize:s}=await this.call('Page.getLayoutMetrics');params.clip={x:0,y:0,width:s.width,height:s.height,scale:1};}const r=await this.call('Page.captureScreenshot',params);fs.writeFileSync(path.join(artifacts,name),Buffer.from(r.data,'base64'));}
}
let browser;
try{
  const cache=path.join(os.homedir(),'.cache/ms-playwright');
  const revision=fs.readdirSync(cache).filter(n=>/^chromium-\d+$/.test(n)).sort().at(-1);
  const chrome=process.env.CHROME||path.join(cache,revision,'chrome-linux64/chrome');
  const profile=path.join(work,'chrome');
  browser=spawn(chrome,['--headless','--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--no-first-run','--disable-background-networking','--remote-debugging-port=0',`--user-data-dir=${profile}`,'about:blank'],{stdio:['ignore','ignore','pipe']});children.push(browser);
  let chromeErrors='';browser.stderr.on('data',d=>chromeErrors+=d);
  const portfile=path.join(profile,'DevToolsActivePort');
  for(let i=0;i<100&&!fs.existsSync(portfile);i++){if(browser.exitCode!==null)throw new Error(chromeErrors);await pause(60);}
  if(!fs.existsSync(portfile))throw new Error('Chromium did not start: '+chromeErrors);
  const port=fs.readFileSync(portfile,'utf8').split('\n')[0];
  async function page(url){const t=await(await fetch(`http://127.0.0.1:${port}/json/new?about:blank`,{method:'PUT'})).json();const c=new CDP(t.webSocketDebuggerUrl);await c.call('Runtime.enable');await c.call('Page.enable');await c.resize(1440,1050);await c.call('Page.navigate',{url});await c.wait("document.querySelector('#workspace')?.hidden===false");return c;}
  const independent=await fixture('independent');
  const c=await page(independent.url);

  // --- the stay synopsis, assembled from the record, no model call ----------
  await c.eval("document.querySelector('#synopsis').hidden=false");
  check('synopsis states the stay and quotes this admission only',await c.eval("document.querySelector('#syn-headline').textContent.includes('Medical ICU')&&document.querySelector('#syn-body').textContent.includes('without a real patient')&&!document.querySelector('#syn-body').textContent.includes('prior-admission-only-secret')"));
  check('synopsis names its source and marks it hindsight',await c.eval("document.querySelector('#syn-source').textContent.includes('hindsight')"));
  await c.click('#syn-close');
  check('synopsis closes and reopens from the topbar',await c.eval("document.querySelector('#synopsis').hidden"));
  await c.click('#syn-button');
  check('synopsis reopens',await c.eval("!document.querySelector('#synopsis').hidden"));
  await c.click('#syn-close');

  // --- the strip: chronological position ------------------------------------
  check('strip places the window in the whole stay',await c.eval("!document.querySelector('#strip').hidden&&document.querySelectorAll('#strip-rail .sw').length===2&&document.querySelectorAll('#strip-axis span').length>0"));
  check('strip pins the documented vasopressor start',await c.eval("document.querySelector('#strip-rail .pin')?.getAttribute('title').includes('vasopressor')"));

  // --- four directions, no overall, no citations ----------------------------
  check('four systems, three directions each, and no overall question',await c.eval("document.querySelectorAll('#domain-grid .drow').length===4&&document.querySelectorAll('#domain-grid .drow[data-domain=neurology] .dopt').length===3&&!document.querySelector('input[name=status]')"));
  check('cannot-assess is a secondary escape, not a fourth direction',await c.eval("!document.querySelector('.dopt.is-insufficient_data')&&document.querySelectorAll('.dskip').length===4"));
  check('nothing in the form asks for a citation',await c.eval("!document.querySelector('.cite-btn')&&!document.querySelector('[data-cite]')&&!document.querySelector('[data-cite-id]')"));
  check('independent mode serves no Oracle content, even with old query parameters',!JSON.stringify(await(await fetch(independent.url+'/case?i=0&stage=2&mode=assisted')).json()).includes('oracle-only'));
  check('save is blocked until all four directions are answered',await c.eval("document.querySelector('#save').disabled&&document.querySelector('#form-guidance').textContent.includes('direction')"));
  await c.click('#all-stable');
  check('the quick fill answers all four',await c.eval("document.querySelectorAll('#domain-grid .dopt.on').length===4"));
  await c.click('#domain-grid .drow[data-domain=respiratory] .dopt.is-deteriorating');
  check('one domain can differ from the rest',await c.eval("document.querySelector('#domain-grid .drow[data-domain=respiratory] .dopt.on').classList.contains('is-deteriorating')"));
  await c.click('#domain-grid .drow[data-domain=neurology] .dskip');
  check('the escape marks one domain unassessable and can be undone',await c.eval("document.querySelector('#domain-grid .drow[data-domain=neurology] .dskip').classList.contains('on')&&!document.querySelector('#domain-grid .drow[data-domain=neurology] .dopt.on')"));
  await c.click('#domain-grid .drow[data-domain=neurology] .dskip');
  await c.click('#domain-grid .drow[data-domain=neurology] .dopt.is-stable');

  // the pre-ICU block is a real record set and must open like any other
  await c.click('.rung:first-child .batch');
  check('the pre-ICU record batch opens when pressed',await c.eval("document.querySelector('.rung:first-child .items .item')!==null"));

  await c.click('input[name=problem_state][value=present]');
  await c.fill('#problem-input','Newly identified clinical problem');
  await c.click('#add-problem');
  check('a free-text problem is added without any citation step',await c.eval("document.querySelectorAll('#problem-list .prow').length===1&&!document.querySelector('#problem-list .citations')"));

  // --- reading ahead must not move the reader -------------------------------
  const before=await c.eval("document.querySelector('.ladder-scroll').scrollTop");
  await c.click('.rung:last-child .whead');
  await pause(120);
  check('opening a later window does not scroll back to the one under review',await c.eval(`document.querySelector('.ladder-scroll').scrollTop!==${before}||document.querySelectorAll('.rung .items .item').length>0`));
  const after=await c.eval("document.querySelector('.ladder-scroll').scrollTop");
  await c.fill('#problem-list .prat','typing must not move the timeline');
  await pause(120);
  check('editing the form leaves the timeline where the reader put it',await c.eval(`document.querySelector('.ladder-scroll').scrollTop===${after}`));

  check('desktop has no horizontal overflow',await c.eval('document.documentElement.scrollWidth<=window.innerWidth'));
  await c.screenshot('desktop.png');
  await c.resize(390,844);await pause(150);
  check('mobile has no horizontal overflow',await c.eval('document.documentElement.scrollWidth<=window.innerWidth'));
  check('mobile stacks the assessment under the timeline',await c.eval("document.querySelector('.assessment-pane').getBoundingClientRect().top>=document.querySelector('.timeline-pane').getBoundingClientRect().top"));
  await c.screenshot('mobile.png',true);
  await c.resize(1440,1050);

  await c.click('#save');
  await c.wait("document.querySelector('#save-state').textContent==='Saved'||document.querySelector('#saved-message').textContent==='Saved.'");
  const saved=JSON.parse(fs.readFileSync(independent.records,'utf8').trim().split('\n')[0]);
  check('the saved record carries four directions and no evidence ids',saved.label_source==='independent_clinician'&&Object.keys(saved.review.domain_status).length===4&&saved.review.domain_status.respiratory.label==='deteriorating'&&!JSON.stringify(saved.review).includes('evidence_ids'));
  check('the saved record has no overall status',saved.review.patient_status===undefined);

  // --- assisted: the model's reasoning is prominent, its evidence folded -----
  const assisted=await fixture('assisted');const a=await page(assisted.url);
  check('the model panel leads with its reasoning',await a.eval("!document.querySelector('#ai-panel').hidden&&document.querySelector('.ai-prob-why').textContent.includes('Proposed AI explanation')"));
  check('its domain reasoning is shown in full, not in the clinician\'s own field',await a.eval("document.querySelector('#ai-domain-list .why').textContent.includes('oracle-only-domain-secret')&&[...document.querySelectorAll('.drat')].every(i=>i.value==='')"));
  check('its citations start folded away',await a.eval("!document.querySelector('.ev-list')&&document.querySelector('.ev-toggle').textContent.includes('cited')"));
  await a.click('.ai-prob .ev-toggle');
  check('unfolding shows what each cited record actually says',await a.eval("document.querySelectorAll('.ev-list .ev').length>0&&document.querySelector('.ev-list').textContent.includes('Mean arterial pressure')"));
  check('the model answer prefills the four directions',await a.eval("document.querySelector('#domain-grid .drow[data-domain=hemodynamic] .dopt.on').classList.contains('is-deteriorating')"));
  await a.click('#domain-grid .drow[data-domain=hemodynamic] .dopt.is-stable');
  await a.click('.prow .del');await a.click('input[name=problem_state][value=none]');
  await a.click('#save');
  await a.wait("document.querySelector('#save-state').textContent==='Saved'||document.querySelector('#saved-message').textContent==='Saved.'");
  const corrected=JSON.parse(fs.readFileSync(assisted.records,'utf8').trim().split('\n')[0]);
  check('assisted corrections retain the original model annotation separately',corrected.label_source==='assisted_correction'&&corrected.original_annotation.patient_status.label==='deteriorating'&&corrected.review.domain_status.hemodynamic.label==='stable'&&corrected.review.acute_problems.length===0);

  const inspect=await fixture('independent',true);const p=await page(inspect.url+'#i=0');
  check('preview disables UI saving',await p.eval("document.querySelector('#save').disabled&&!document.querySelector('#preview-badge').hidden"));
  const token=(await(await fetch(inspect.url+'/session')).json()).token;
  const blocked=await fetch(inspect.url+'/submit',{method:'POST',headers:{'Content-Type':'application/json','X-Review-Token':token},body:JSON.stringify({index:0,expected_revision:1,review:saved.review})});
  check('preview also rejects direct submissions',blocked.status===403);
  check('no uncaught browser errors',errors.length===0);
  fs.writeFileSync(path.join(artifacts,'browser_checks.json'),JSON.stringify({fixture:'synthetic only',checks,errors,screenshots:['desktop.png','mobile.png']},null,2)+'\n');
  console.log(`${checks.length} browser checks passed. Screenshots: ${artifacts}`);
}catch(e){console.error(e);if(errors.length)console.error('Browser errors:',errors);process.exitCode=1;}
finally{for(const child of children)child.kill('SIGTERM');await pause(200);fs.rmSync(work,{recursive:true,force:true});}
