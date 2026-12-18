// Measure browser inputs on fresh A3 worlds. The test resets and closes this console.
const {chromium} = require('playwright-core');
const assert = require('node:assert/strict');
const {writeFileSync} = require('node:fs');
const [url, output] = process.argv.slice(2);
assert(/^http:\/\/127\.0\.0\.1:\d+\/[\w-]+\/$/.test(url));
const get = async () => (await fetch(url+'state')).json();

async function measure(browser) {
  const initial = await get();
  assert.equal(initial.operator,'automation');
  assert.equal(initial.controller,'sonic');
  assert.equal(initial.history.length,0);
  const p = await browser.newPage({viewport:{width:1440, height:900}});
  const keys = p.keyboard, times = [], samples = [];
  p.on('request', r => {
    if (r.url() === url+'command') times.push(performance.now());
  });
  await p.goto(url);
  const ready = count => p.waitForFunction(n =>
    document.querySelector('#status').textContent === 'READY' &&
    Number(document.querySelector('#count').textContent) === n, count);
  let reference;
  for (let cycle=0; cycle<6; cycle++) {
    for (let i=0; i<3; i++) {
      const mode = ['line','type','jog'][(i+cycle)%3];
      await ready(0);
      assert.equal((await get()).ms,1800);
      if (mode === 'jog') {
        await p.click('[data-mode="jog"]');
        await keys.press('1');
      } else {
        await p.focus('#command');
      }
      const start = performance.now();
      if (mode === 'jog') {
        await keys.press('i');
      } else {
        if (mode === 'line') await keys.insertText('L 0.5 0 0');
        else await keys.type('L 0.5 0 0');
        await keys.press('Enter');
      }
      await ready(1);
      const displayed = performance.now();
      const s = await get();
      assert.equal(s.state_version,2);
      if (reference) assert.deepEqual(reference,s.action);
      else reference = s.action;
      assert.equal(times.length,1);
      samples.push({session:s.session, cycle, mode, inputMs:times.pop()-start,
        toDisplayMs:displayed-start, executionMs:s.history[0].elapsed_s*1000});
      await p.click(cycle===5 && i===2 ? '#end' : '#reset');
      await p.click('#confirmAction');
    }
  }
  await p.waitForFunction(() => document.querySelector('#status').textContent === 'CLOSED');
  writeFileSync(output,JSON.stringify(samples,null,2),{flag:'wx'});
  console.log('Saved',samples.length,'trials to',output);
}

(async () => {
  const browser = await chromium.launch({channel:'chrome', headless:true});
  try {await measure(browser)} finally {await browser.close()}
})().catch(e => {console.error(e); process.exitCode=1});
