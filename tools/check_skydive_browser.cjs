// Run only on a dedicated --operator automation console. This resets and ends test worlds.
const {chromium} = require('playwright-core');
const assert = require('node:assert/strict');
const {mkdirSync} = require('node:fs');
const {join} = require('node:path');
const [url, dir, spectator] = process.argv.slice(2);
const local = /^http:\/\/127\.0\.0\.1:\d+\/[\w-]+\/$/;
assert(local.test(url));
if (spectator) {
  assert(local.test(spectator));
  assert.notEqual(new URL(spectator).origin, new URL(url).origin);
}
mkdirSync(dir, {recursive:true});
const get = async () => (await fetch(url+'state')).json();

async function checkSpectator(browser, errors, label) {
  const stage = await browser.newPage({viewport:{width:1280,height:720}});
  stage.on('pageerror', e => errors.push(e.message));
  stage.on('request', req => {
    assert.equal(req.method(),'GET');
    assert(req.url().startsWith(spectator) || req.url().startsWith('blob:'+new URL(spectator).origin+'/'));
  });
  await stage.goto(spectator);
  await stage.waitForFunction(() =>
    document.querySelector('#status').textContent === 'READY' &&
    document.querySelector('#film').naturalWidth === 1280 &&
    document.querySelector('#film').naturalHeight === 720);
  assert.equal(await stage.locator('html').getAttribute('lang'),'en');
  assert.equal(await stage.locator('#controller').textContent(),label);
  assert.equal(await stage.locator('.caption span').textContent(),'Front three-quarter view');
  assert(await stage.locator('#message').isHidden());
  assert.equal(await stage.locator('#command').count(),0);
  await stage.screenshot({path:join(dir,'spectator.png')});
  for (const label of ['Show overlay','Hide overlay']) {
    await stage.keyboard.press('h');
    assert.equal(await stage.locator('#hud').getAttribute('aria-label'),label);
  }
  return stage;
}

async function check(browser) {
  const initial = await get();
  assert.equal(initial.operator, 'automation');
  assert.equal(initial.history.length, 0);
  assert.equal(initial.controller, 'sonic');
  assert.equal(initial.capabilities.right_wrist, true);
  const label = 'AgiBot A3 / HUA-5P / SONIC';
  assert(label);
  const errors = [], posts = [], frames = new Set();
  const stage = spectator && await checkSpectator(browser, errors, label);
  const p = await browser.newPage({viewport:{width:1440, height:900}, locale:'en-US'});
  p.on('pageerror', e => errors.push(e.message));
  p.on('request', req => {
    assert(req.url().startsWith(url), 'Unexpected external resource');
    if (req.url() === url+'command') posts.push(req.postDataJSON());
  });
  p.on('response', async res => {
    if (res.url() === url+'state' && res.ok()) {
      const s = await res.json().catch(() => null);
      if (s?.frame_id) frames.add(s.frame_id);
    }
  });
  const wait = (fn,arg) => p.waitForFunction(fn,arg,{timeout:30000});
  const status = value => wait(v => document.querySelector('#status').textContent === v, value);
  const photo = name => p.screenshot({path:join(dir,name+'.png')});
  const focus = () => wait(() => document.activeElement.id === 'command');
  const field = p.locator('#command');
  const keys = p.keyboard;
  const delay = n => p.waitForTimeout(n);
  await p.goto(url);
  await status('READY');
  await focus();
  assert.equal(await p.locator('#controller').textContent(),label);
  assert.equal(await p.locator('#tcpLabel').textContent(),'Measured TCP');
  assert.equal(await p.locator('#hands').isVisible(),true);
  assert.equal(await p.locator('[data-hand="R"]').isEnabled(),true);
  assert.equal(await p.locator('#views img').count(),3);
  assert(await p.evaluate(() => [...document.querySelectorAll('#views img')].every(
    i => i.naturalWidth === 640 && i.naturalHeight === 480)));
  assert(await p.evaluate(() => document.body.scrollHeight <= innerHeight && document.body.scrollWidth <= innerWidth));
  const s = await get();
  assert.deepEqual(s.observation.cameras.map(c => c.name),['head','left_wrist','side']);
  assert.equal(s.ms,1800);
  assert.equal(s.state_version,1);
  assert(!/["](qpos|ctrl|score|audit|verification|contacts|goal_id|segmentation|depth)["]:/.test(JSON.stringify(s)));
  for (const path of ['frame','verification.json','replay.mp4','public/trace.json','scene.json','rgb/3?1']) {
    assert.equal((await fetch(url+path)).status,404);
  }
  await photo('initial');
  await p.click('#guide');
  const guide = await p.locator('#contents').innerText();
  assert.match(guide,/LC \/ LO/);
  assert.match(guide,/PARTIAL/);
  assert.equal(guide.includes('R x y z'),true);
  assert.match(guide,/same action/);
  await p.click('#closeDialog');
  await p.click('#pose');
  const snapshot = await p.locator('#contents').innerText();
  assert.match(snapshot,/Left jaw/);
  assert.equal(snapshot.includes('HUA-5P Tracking'),true);
  {
    const parts = await p.locator('#contents pre').allTextContents();
    assert.equal(parts.length,5);
    for (const pose of parts) assert.match(pose,/^Reference .+\nMeasured .+/);
    for (const name of ['pelvis','left wrist','right wrist','left ankle','right ankle']) {
      assert(snapshot.includes(name));
    }
  }
  await p.click('#closeDialog');
  await focus();
  const submit = async (text, expected='READY', fire=null) => {
    const start = Date.now(), n = posts.length, before=await get();
    if (!fire) {
      await field.fill(text);
      await keys.press('Enter');
    } else await fire();
    for(let i=0;i<100 && posts.length===n;i++) await delay(20);
    assert.equal(posts.length,n+1,text);
    const id = posts.at(-1).id;
    let q;
    for(let i=0;i<350;i++) {
      q = await get();
      if (q.status==='ERROR' || (q.history.at(-1)?.id===id && q.status!=='EXECUTING')) break;
      await delay(80);
    }
    const row = q.history.at(-1);
    console.log(text,q.status,q.state_version,q.ms,row?.detail,row?.delta,row?.error,Date.now()-start+'ms');
    if (typeof expected === 'function') expected = expected(row);
    assert.equal(q.status,expected);
    await status(expected);
    await wait(n => Number(document.querySelector('#count').textContent) === n,q.history.length);
    assert.equal(q.frame_ms,q.ms);
    const executed = expected==='READY' ? text.split('|').length : Number(expected==='PARTIAL');
    assert.equal(q.state_version,before.state_version+executed);
    assert.equal(posts.length,n+1);
    assert.equal(row.id,id);
    if (expected==='REJECTED') assert.equal(q.ms,before.ms);
    return q;
  };
  const control = async name => {
    const old = (await get()).session;
    await p.click('#'+name);
    await p.click('#confirmAction');
    if (name==='reset') {
      await wait(() => !document.querySelector('#count').textContent);
      await status('READY');
      assert.notEqual((await get()).session,old);
    } else await status('CLOSED');
  };
  if (!initial.capabilities.sequences) {
    assert(await p.locator('#singleCommand').isVisible());
    assert(await p.locator('#sequenceLabel').isHidden());
    await field.fill('F2 | T5');
    await keys.press('Enter');
    await wait(() => document.querySelector('#detail').textContent.includes('Sequences are disabled'));
    assert.equal(posts.length,0);
    assert.equal((await get()).state_version,1);
    await submit('ABORT single command test','FINISHED');
    await control('end');
    if (stage) await stage.close();
    assert.deepEqual(errors,[]);
    console.log('PASS',s.controller,'single command mode');
    return;
  }
  assert(await p.locator('#sequenceLabel').isVisible());
  assert(await p.locator('#singleCommand').isHidden());
  {
    // Test the console's error reporting when a tracker misses a target.
    const tracking = (tolerance, reason) => row => {
      const [miss, angle = 0] = row.error.split(' · ').map(parseFloat);
      assert(Number.isFinite(miss) && Number.isFinite(angle));
      if (miss <= tolerance && angle <= 3) return 'READY';
      assert.equal(row.detail, reason);
      return 'PARTIAL';
    };
    const walk = await submit('F50', tracking(30, 'Base off target'));
    assert(walk.readings.base[0] - s.readings.base[0] > 30);
    await submit('T-15', tracking(3, 'Turn off target'));
    await submit('L 2 0 0', tracking(5, 'Wrist off target'));
    await submit('R 0 0 2 0 5 0', tracking(5, 'Wrist off target'));
    await p.click('[data-hand="R"]');
    await p.click('[data-mode="jog"]');
    assert(await p.locator('[data-key="c"]').isDisabled());
    await photo('right');
    await p.click('[data-mode="command"]');
    await submit('RC','REJECTED');
    await p.click('[data-hand="L"]');
    await submit('S5');
    await submit('S0');
    const grip = async text => {
      // Signed widths can differ with the CPU backend. Never require a stuck jaw.
      await field.fill(text);
      const n = (await get()).history.length;
      await keys.press('Enter');
      await wait(n => Number(document.querySelector('#count').textContent)>n, n);
      await wait(() => ['READY','PARTIAL'].includes(document.querySelector('#status').textContent));
      const state = await get();
      const w = state.readings.left.width_mm;
      console.log(text, state.status, w, 'mm');
      assert.equal(state.status,w<0 || (text==='LO' && w<1) ? 'PARTIAL' : 'READY');
      return state;
    };
    await grip('LC');
    const open = await grip('LO');
    assert.equal(open.readings.left.grip,0);
    await photo('jaw');
    await submit('ABORT empty jaw test','FINISHED');
  }
  if (stage) {
    await stage.bringToFront();
    await stage.waitForFunction(() => document.querySelector('#status').textContent === 'FINISHED' &&
      Number(document.querySelector('#film').dataset.frame) > 1);
    await stage.close();
    await p.bringToFront();
  }
  await control('end');
  assert.deepEqual(errors,[]);
  assert(frames.size>8);
  console.log('PASS',s.controller,posts.length,'submissions',frames.size,'observed frames');
}

(async () => {
  const browser = await chromium.launch({channel:'chrome', headless:true});
  try {await check(browser)} finally {await browser.close()}
})().catch(e => {console.error(e); process.exitCode=1});
