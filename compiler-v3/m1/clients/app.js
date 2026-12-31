const byId = id => document.getElementById(id)
const book = byId('book')
const reports = byId('reports')
const result = byId('result')
const status = byId('status')
const runButton = byId('run')
const cancelButton = byId('cancel')
const previous = byId('previous')
const next = byId('next')
const paging = byId('paging')
let revision = 0
let controller
let offset = 0
let pageSize
let shownIdentity

function element(tag, value) {
  const node = document.createElement(tag)
  if (value !== undefined) node.textContent = value
  return node
}

function selectedReports() {
  return [...reports.querySelectorAll('input:checked')].map(input => input.value)
}

function clear(message) {
  revision += 1
  controller?.abort()
  controller = undefined
  cancelButton.disabled = true
  result.replaceChildren()
  delete result.dataset.revision
  shownIdentity = undefined
  paging.hidden = true
  status.textContent = message
}

function show(payload) {
  const sections = document.createDocumentFragment()
  const details = element('details')
  const metadata = element('dl')
  for (const [label, value] of Object.entries(payload.identity)) {
    metadata.append(element('dt', label), element('dd', value))
  }
  details.append(element('summary', 'Result identity'), metadata)
  sections.append(details)

  let moreRows = false
  for (const table of payload.reports) {
    const { name, fields } = table.schema
    const section = element('section')
    const panel = element('div')
    panel.className = 'table-panel'
    panel.tabIndex = 0
    panel.setAttribute('role', 'region')
    panel.setAttribute('aria-label', `${name} rows`)
    const grid = element('table')
    grid.setAttribute('aria-label', name)
    const heading = grid.createTHead().insertRow()
    for (const { name: field, unit, type, key } of fields) {
      const column = element('th', field)
      column.scope = 'col'
      column.append(element('small', [type, unit, key ? 'key' : ''].filter(Boolean).join(' · ')))
      heading.append(column)
    }

    const body = grid.createTBody()
    const shown = table.columns[0]?.length ?? 0
    const total = BigInt(table.rowCount)
    const start = BigInt(table.offset)
    const end = start + BigInt(shown)
    for (let i = 0; i < shown; i += 1) {
      const row = body.insertRow()
      for (const column of table.columns) row.insertCell().textContent = String(column[i])
    }
    const caption = shown ? `Rows ${start + 1n}–${end} of ${total}` : `0 rows shown of ${total}`
    panel.append(grid)
    section.append(element('h2', name), element('p', caption), panel)
    sections.append(section)
    moreRows ||= end < total
  }
  result.replaceChildren(sections)
  previous.disabled = offset === 0
  next.disabled = !moreRows
  paging.hidden = previous.disabled && next.disabled
}

async function run(firstRow = 0, expectedIdentity) {
  clear('Running reports…')
  const current = revision
  const selection = { revision: current, book: book.value, reports: selectedReports(), offset: firstRow }
  const aborter = new AbortController()
  controller = aborter
  cancelButton.disabled = false
  try {
    const response = await fetch('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(selection),
      signal: aborter.signal,
    })
    if (current !== revision) return
    const data = await response.json()
    if (current !== revision) return
    if (!response.ok) throw Error(data.error)
    if (data.revision !== current || data.book !== selection.book ||
        data.result.reports.length !== selection.reports.length ||
        data.result.reports.some((report, i) => report.schema.name !== selection.reports[i])) {
      throw Error('Response does not match selection')
    }
    if (expectedIdentity && Object.entries(expectedIdentity).some(([key, value]) =>
      data.result.identity[key] !== value)) {
      throw Error('Book or model changed. Run reports again.')
    }
    offset = firstRow
    show(data.result)
    shownIdentity = data.result.identity
    result.dataset.revision = String(current)
    status.textContent = 'Reports ready'
  } catch (error) {
    if (current === revision) status.textContent = error.message
  } finally {
    if (current === revision) {
      controller = undefined
      cancelButton.disabled = true
    }
  }
}

async function load() {
  try {
    const response = await fetch('/api/reports')
    if (!response.ok) throw Error('Report catalog unavailable')
    const data = await response.json()
    for (const name of data.books) book.add(new Option(name, name))
    for (const [i, { name }] of data.reports.entries()) {
      const label = element('label')
      const input = element('input')
      input.type = 'checkbox'
      input.value = name
      input.checked = i === 0
      label.append(input, document.createTextNode(name))
      reports.append(label)
    }
    pageSize = data.pageSize
    book.disabled = reports.disabled = false
    runButton.disabled = !selectedReports().length
    status.textContent = 'Ready'
  } catch (error) {
    status.textContent = error.message
  }
}

byId('request').addEventListener('submit', event => {
  event.preventDefault()
  if (selectedReports().length) run()
})
byId('request').addEventListener('change', () => {
  runButton.disabled = !selectedReports().length
  clear('Ready')
})
cancelButton.onclick = () => clear('Canceled')
previous.onclick = () => run(offset - pageSize, shownIdentity)
next.onclick = () => run(offset + pageSize, shownIdentity)
load()
