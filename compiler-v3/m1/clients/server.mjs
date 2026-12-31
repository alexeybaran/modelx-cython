import { execFile } from 'node:child_process'
import { once } from 'node:events'
import { readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { resolve } from 'node:path'
import { promisify } from 'node:util'
import { pathToFileURL } from 'node:url'

const files = new Map([
  ['/', ['index.html', 'text/html; charset=utf-8']],
  ['/app.js', ['app.js', 'text/javascript; charset=utf-8']],
  ['/style.css', ['style.css', 'text/css; charset=utf-8']],
].map(([route, [file, type]]) => [route, [readFileSync(new URL(file, import.meta.url)), type]]))
const workerOptions = { encoding: 'utf8', maxBuffer: 4 * 1024 * 1024, windowsHide: true }
const pageSize = 100

function json(response, code, data) {
  response.writeHead(code, { 'Content-Type': 'application/json' }).end(JSON.stringify(data))
}

async function parameters(request, books, names) {
  const size = Number(request.headers['content-length'])
  if (request.headers['content-type'] !== 'application/json' ||
      !Number.isInteger(size) || size < 1 || size > 8192) throw Error('Invalid body')
  const chunks = []
  for await (const chunk of request) chunks.push(chunk)
  const body = JSON.parse(Buffer.concat(chunks).toString('utf8'))
  const { revision, book, reports, offset } = body
  if (Object.keys(body).length !== 4 ||
      !Number.isSafeInteger(revision) || revision < 1 ||
      !books.has(book) || !Array.isArray(reports) || !reports.length ||
      reports.length !== new Set(reports).size || reports.some(name => !names.has(name)) ||
      !Number.isSafeInteger(offset) || offset < 0) throw Error('Invalid request')
  return { revision, book, reports, offset }
}

export async function start(binary, bookPaths, port = 0) {
  binary = resolve(binary)
  const books = new Map(bookPaths.map(([name, path]) => [name, resolve(path)]))
  if (!books.size || books.size !== bookPaths.length || books.has('')) throw Error('Invalid book names')
  const catalog = await promisify(execFile)(binary, ['describe'], workerOptions)
  const { reports } = JSON.parse(catalog.stdout)
  const names = new Set(reports.map(report => report.name))
  const active = new Set()
  let sequence = 0
  let origin

  const server = createServer(async (request, response) => {
    response.setHeader('Cache-Control', 'no-store')
    response.setHeader('X-Content-Type-Options', 'nosniff')
    response.setHeader('Content-Security-Policy', "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; form-action 'none'")
    if (request.headers.host !== new URL(origin).host ||
        (request.headers.origin && request.headers.origin !== origin)) {
      return json(response, 403, { error: 'Loopback origin required' })
    }

    if (request.method === 'GET' && files.has(request.url)) {
      const [data, type] = files.get(request.url)
      return response.writeHead(200, { 'Content-Type': type }).end(data)
    }
    if (request.method === 'GET' && request.url === '/api/reports') {
      return json(response, 200, { books: [...books.keys()], reports, pageSize })
    }
    if (request.method !== 'POST' || request.url !== '/api/run') return response.writeHead(404).end()

    let job
    try {
      job = await parameters(request, books, names)
    } catch {
      if (!response.destroyed) json(response, 400, { error: 'Invalid report request' })
      return
    }
    if (response.destroyed) return
    if (active.size >= 4) return json(response, 503, { error: 'All report workers are busy' })
    const jobId = ++sequence
    const args = ['page', books.get(job.book), String(job.offset), String(pageSize), ...job.reports]
    let abandoned = false
    const child = execFile(binary, args, workerOptions, (error, stdout) => {
      if (abandoned || response.destroyed) return
      if (!error) {
        try {
          const result = JSON.parse(stdout)
          return json(response, 200, { revision: job.revision, book: job.book, result })
        } catch {
          // Treat invalid or incomplete worker output as a failed run.
        }
      }
      return json(response, 502, { error: 'Native report failed' })
    })
    active.add(child)
    console.error(`worker ${jobId} started`)
    child.once('close', (code, signal) => {
      active.delete(child)
      if (abandoned) {
        const outcome = signal ? `terminated (${signal})` : `exited (${code}), result discarded`
        console.error(`worker ${jobId} ${outcome}`)
      }
    })
    response.once('close', () => {
      if (response.writableFinished) return
      abandoned = true
      child.kill()
    })
  })
  server.listen(port, '127.0.0.1')
  await once(server, 'listening')
  origin = `http://127.0.0.1:${server.address().port}`
  return {
    url: origin,
    close() {
      for (const child of active) child.kill()
      server.close()
      server.closeAllConnections()
    },
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [binary, ...args] = process.argv.slice(2)
  if (!binary || !args.length || args.length % 2) {
    console.error('Usage: node server.mjs RESULTS_CLI NAME BOOK [NAME BOOK ...]')
    process.exitCode = 2
  } else {
    const pairs = []
    for (let i = 0; i < args.length; i += 2) pairs.push(args.slice(i, i + 2))
    const app = await start(binary, pairs)
    console.log(app.url)
    for (const signal of ['SIGINT', 'SIGTERM']) process.once(signal, app.close)
  }
}
