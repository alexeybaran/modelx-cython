import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { createInterface } from 'node:readline'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const html = readFileSync(new URL('index.html', import.meta.url))

export async function start(binary, port = 0) {
  const worker = spawn(resolve(binary), [], { stdio: ['pipe', 'pipe', 'inherit'] })
  let sequence = 0, unavailable = false
  const pending = new Map()
  function failed() {
    unavailable = true
    for (const {res} of pending.values()) res.writeHead(503).end()
    pending.clear()
    worker.kill()
  }
  worker.on('exit', failed).on('error', failed)
  worker.stdin.on('error', failed)
  createInterface({input: worker.stdout}).on('line', line => {
    const [kind, id, value] = line.split(' ')
    const job = pending.get(Number(id))
    if (kind !== 'show' || !job || !Number.isFinite(Number(value))) return failed()
    pending.delete(Number(id))
    job.res.writeHead(200, {'Content-Type':'application/json'}).end(
      JSON.stringify({rev: job.rev, pv: Number(value)}))
  })
  const server = createServer((req, res) => {
    res.setHeader('Cache-Control', 'no-store')
    if (req.method !== 'GET') return res.writeHead(405).end()
    if (req.url === '/') return res.writeHead(200, {'Content-Type':'text/html; charset=utf-8'}).end(html)
    const match = /^\/value\?rev=(\d{1,10})&bp=(-?\d{1,3})$/.exec(req.url)
    if (!match || Math.abs(Number(match[2])) > 100) return res.writeHead(400).end()
    if (unavailable || pending.size >= 32) return res.writeHead(503).end()
    // Tabs may submit the same UI revision. Only the server issues native job IDs.
    const id = ++sequence
    pending.set(id, {rev: Number(match[1]), res})
    worker.stdin.write(`${id} ${id} ${Number(match[2])/10000}\n`)
  })
  server.listen(port, '127.0.0.1')
  try { await once(server, 'listening') } catch (e) { failed(); throw e }
  return {url: 'http://127.0.0.1:' + server.address().port, worker,
    close() { failed(); server.close() }}
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const app = await start(process.argv[2], 8080)
  console.log(app.url)
  for (const signal of ['SIGINT','SIGTERM']) process.once(signal, app.close)
}
