import assert from 'node:assert/strict'
import { once } from 'node:events'
import { runInNewContext } from 'node:vm'
import { setImmediate as tick } from 'node:timers/promises'
import { start } from './server.mjs'

const app = await start(process.argv[2])
try {
  const get = path => fetch(app.url + path)
  const page = await (await get('/')).text()
  assert.match(page, /Present value of fees/)
  const values = await Promise.all([-100,100,0,100].map(async bp =>
    (await get('/value?rev=4&bp='+bp)).json()))
  assert.ok(values.every(item => item.rev === 4))
  assert.ok(Math.abs(values[0].pv - 136.60702183058592) < 1e-6)
  assert.ok(Math.abs(values[1].pv - 310.68988267466659) < 1e-6)
  assert.ok(values[0].pv < values[2].pv && values[2].pv < values[1].pv)
  assert.equal(values[1].pv, values[3].pv)
  for (const args of ['rev=1&bp=101','rev=1&bp=-101','rev=x&bp=2','rev=1&bp=0&bp=2','bp=1'])
    assert.equal((await get('/value?'+args)).status, 400)

  // A completed report must not make its internal cached coordinates queryable.
  for (const extra of ['cell=fee', 'precs=fee', 'succs=fee', 'overwrite=1', 'report=other']) {
    assert.equal((await get('/value?rev=5&bp=0&' + extra)).status, 400)
    assert.equal((await get('/' + extra.split('=')[0])).status, 400)
  }
  assert.deepEqual(await (await get('/value?rev=6&bp=0')).json(), {rev:6, pv:values[2].pv})

  // Exercise the actual browser script with a tiny in-memory DOM and reordered replies.
  const nodes = {}, jobs = [], el = id => nodes[id] ??= {style:{},setAttribute(){}}
  el('growth').value = '100'
  runInNewContext(page.split('<script>')[1].split('</script>')[0], {
    document:{getElementById:el}, clearTimeout(){}, setTimeout(fn){void fn()},
    fetch:() => new Promise(resolve => jobs.push(resolve))
  })
  async function finish(rev,pv) {
    jobs[rev]({ok:true,json:async()=>({rev,pv})})
    await tick()
  }
  await finish(0,values[0].pv)
  el('growth').oninput()
  await finish(2,values[1].pv)
  await finish(1,values[0].pv)
  assert.equal(el('total').textContent, '310.69')
  assert.equal(el('base').textContent, '136.61')
  assert.match(el('diff').textContent, /174\.08/)
  el('growth').oninput()
  jobs[3]({ok:false})
  await tick()
  assert.equal(el('status').textContent, 'Native projection unavailable')
  const exited = once(app.worker,'exit')
  app.worker.kill()
  await exited
  assert.equal((await get('/value?rev=5&bp=0')).status, 503)
  console.log('Dashboard smoke checks passed')
} finally { app.close() }
