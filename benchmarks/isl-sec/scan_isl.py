"""Use the pinned benchmark's fund-date search with an ISL-generated tick."""
from pathlib import Path
from textwrap import dedent, indent

from fund_scan import bound_override, scan_source
from schedule import resolve_schedule
from modelx_cython._isl_prefix import lower_prefixes
from modelx_cython.prepared_loops import _validate


def _share_tick(source):
    """Factor one ISL iteration out of project for the benchmark's early exit."""
    head = 'cdef void project('
    begin = '    for _mx_loop_c0 in range(0, _mx_loop_N, 1):\n'
    end = '        report_boundary(s, _mx_loop_c0, horizon, out)\n'
    call = '                interior(&self.book, nd, &state, tick)'
    if any(source.count(marker) != 1 for marker in (head, begin, end, call)):
        raise ValueError('Expected a single zero-delay ISL clock for the fund scan')
    before, project = source.split(head)
    init, block = project.split(begin)
    tick, after = block.split(end)
    if not tick.strip() or any(line and not line.startswith('        ') for line in tick.splitlines()):
        raise ValueError('Unexpected control flow in the ISL scan')
    helper = ('cdef inline void interior(Book *b, i64 nd, State *s, i64 _mx_loop_c0) noexcept nogil:\n'
              '    cdef i64 t\n' + indent(dedent(tick), '    ') + '\n')
    return (before + helper + head + init + begin +
            '        interior(b, nd, s, _mx_loop_c0)\n' + end + after)


def stage(name, work, settings):
    """Write both Cython sources before the regular extension build."""
    work = Path(work).resolve()
    plan, spec = resolve_schedule(name, work, settings)
    if plan.get('scheduler') != 'isl' or plan.get('mode', 'fixed') != 'fixed':
        raise ValueError(f'{name} needs a fixed ISL projection for the fund search')
    plan['isl_prefixes'] = list(lower_prefixes(plan))
    _validate(plan, spec)
    cells = list(spec['bound_cells'].values())
    if len(cells) != 1:
        raise ValueError(f'{name} requires one bound policy Cell')
    package = name + '_nomx_cy'
    native = work / package / '_mx_prepared_loop.pyx'
    code = bound_override(native.read_text(), cells[0])
    scan = _share_tick(scan_source(name, plan, spec, package, cells))
    native.write_text(code)
    native.with_name('_mx_prepared_scan.pyx').write_text(scan)
