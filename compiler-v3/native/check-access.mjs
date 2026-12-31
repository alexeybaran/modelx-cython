import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { closeSync, mkdtempSync, openSync, rmdirSync, unlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { resolve } from 'node:path'
import { start } from './web/server.mjs'

assert.equal(process.argv.length, 3, 'Usage: node native/check-access.mjs BUILD_DIR')
const build = resolve(process.argv[2])
const executable = process.platform === 'win32' ? '.exe' : ''
const cliInput = '1 0 1\n100 1\n'
const privateRequests = {
  cell: 'fee',
  precs: 'fee',
  preds: 'fee',
  precedents: 'fee',
  succs: 'fee',
  overwrite: '42',
  report: 'undeclared',
}

function forecast(args, input) {
  // Invalid arguments can cause the CLI to exit before a pipe writer runs.
  const dir = mkdtempSync(resolve(tmpdir(), 'mx-access-'))
  const path = resolve(dir, 'request')
  writeFileSync(path, input)
  const fd = openSync(path, 'r')
  try {
    const result = spawnSync(resolve(build, 'forecast' + executable), args, {
      stdio: [fd, 'pipe', 'pipe'], encoding: 'utf8', timeout: 5000,
    })
    assert.ifError(result.error)
    assert.equal(result.signal, null)
    return result
  } finally {
    closeSync(fd)
    unlinkSync(path)
    rmdirSync(dir)
  }
}

function cliReport() {
  const result = forecast([], cliInput)
  assert.equal(result.status, 0, result.stderr)
  const rows = result.stdout.trimEnd().split('\n')
  assert.equal(rows.length, 1)
  assert.ok(Math.abs(Number(rows[0]) - 1 / 1.002) < 1e-6, result.stdout)
  return result.stdout
}

function rejectCli(args, input) {
  const result = forecast(args, input)
  const request = JSON.stringify({ args, input })
  assert.notEqual(result.status, 0, request)
  assert.equal(result.stdout, '', request)
}

const cliBefore = cliReport()
for (const name of Object.keys(privateRequests)) {
  rejectCli([name], cliInput)
  rejectCli([], cliInput + name + '\n')
}
for (const input of [
  'x 0 1\n100 1\n',
  '1 x 1\n100 1\n',
  '1 0 2\n100 1\n',
  '1 0 1\n100 x\n',
  '1 0 1\n100 121\n',
]) {
  rejectCli([], input)
}
assert.equal(cliReport(), cliBefore)

const app = await start(resolve(build, 'dashboard' + executable))
try {
  const get = path => fetch(app.url + path, { signal: AbortSignal.timeout(5000) })

  async function httpReport(rev) {
    const response = await get(`/value?rev=${rev}&bp=100`)
    assert.equal(response.status, 200)
    const result = await response.json()
    assert.deepEqual(Object.keys(result).sort(), ['pv', 'rev'])
    assert.equal(result.rev, rev)
    assert.ok(Math.abs(result.pv - 310.68988267466659) < 1e-6)
    return result.pv
  }

  async function rejectHttp(path) {
    const response = await get(path)
    assert.equal(response.status, 400, path)
    assert.equal(await response.text(), '', path)
  }

  // Warm the report on the same worker before sending forbidden requests.
  const httpBefore = await httpReport(1)
  for (const [name, value] of Object.entries(privateRequests)) {
    await rejectHttp(`/value?rev=2&bp=100&${name}=${value}`)
    await rejectHttp(`/${name}`)
  }
  for (const query of ['rev=x&bp=100', 'rev=2&bp=bad', 'rev=2&bp=101',
    'rev=2&bp=100&bp=0', 'bp=100']) {
    await rejectHttp('/value?' + query)
  }
  assert.equal(await httpReport(3), httpBefore)
} finally {
  app.close()
}

console.log('Native access smoke checks passed')
