"""Functional checks for the generated CPU library, CLI and unchanged hosts."""

import ctypes as ct
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from m1.cpp import _program, emit
from m1.cpu_build import DLL_SUFFIX, EXE_SUFFIX, WINDOWS, build_library
from m1.cy_binding import _open_library
from m1.fixture import make
from m1.planner import prepare
from m1.test_semantics import BASE, DERIVED, ORDER, Expected, expected_cell


_NATIVE = Path(__file__).resolve().parents[1] / 'native'
_FLAGS = ('-O2', '-Wall', '-Wextra', '-Werror', '-ffp-contract=off')
_ISOLATED = {'PATH': ''} if WINDOWS else {'PATH': '/nonexistent'}
if WINDOWS:
    _ISOLATED['SystemRoot'] = os.environ['SystemRoot']
_STATS = ct.c_uint32 * 4
_C_CLIENT = """
#include "mx_cell.h"
#include <assert.h>
#include <math.h>

int main(void) {
    double value = -42;
    uint32_t counts[4] = {0};
    assert(mx_cell_v1("Derived", 7, 100, 2, 0, "audit", 2, &value, counts) == MX_OK);
    assert(value == 102 && counts[0] == 1);
    assert(mx_cell_v1("Derived", 7, 100, 2, 0, "fee", 1, &value, counts) == MX_OK);
    assert(value == 2);
    assert(mx_cell_v1("Derived", 7, 100, 2, 0, "pv", 0, &value, counts) == MX_OK);
    assert(fabs(value - (2 / 1.002 + 2 / (1.002 * 1.002))) < 1e-12);
    const double before = value;
    const uint32_t methods = counts[0];
    assert(mx_cell_v1("Derived", 7, 100, 2, 0, "fee", 0, &value, counts) == MX_INPUT);
    assert(value == before && counts[0] == methods);
    assert(mx_cell_v1("Derived", 7, 100, 2, 0, "pv", 0, &value, counts) == MX_OK);
    assert(value == before);
}
"""

_BATCH_CLIENT = """
#include "mx_batch.h"
#include <assert.h>
#include <math.h>

static void denied(mx_batch_request_v1 q, mx_batch_result_v1 out, int status) {
    const mx_batch_result_v1 before = out;
    assert(mx_report_batch_v1(&q, &out) == status);
    assert(out.revision == before.revision);
    for (uint32_t i = 0; before.values && i < 4; ++i) assert(before.values[i] == -42);
}

int main(void) {
    mx_batch_row_v1 rows[] = {
        {"Derived", 7, 100, 2}, {"Base", 7, 100, 2},
        {"Derived", 7, 100, 2}, {"Base", 0, 100, 0}
    };
    double values[] = {-42, -42, -42, -42};
    mx_batch_request_v1 q = {sizeof(q), 4, 2, "fee_pv", 0, rows};
    mx_batch_result_v1 out = {sizeof(out), 4, values, 1};
    assert(mx_report_batch_v1(&q, &out) == MX_BATCH_OK);
    const double derived = 2 / 1.002 + 2 / (1.002 * 1.002);
    assert(out.revision == 2 && fabs(values[0] - derived) < 1e-12);
    assert(fabs(values[1] - derived / 2) < 1e-12 && values[2] == values[0] && values[3] == 0);
    for (uint32_t i = 0; i < 4; ++i) values[i] = -42;
    q.revision = 3;
    q.report = "fee";
    denied(q, out, MX_BATCH_INPUT);
    q.report = "fee_pv";
    q.bytes = 1;
    denied(q, out, MX_BATCH_ABI);
    q.bytes = sizeof(q);
    out.capacity = 3;
    denied(q, out, MX_BATCH_CAPACITY);
    out.capacity = 4;
    rows[2].opening = 101;
    denied(q, out, MX_BATCH_INPUT);
    rows[2].opening = 100;
    rows[2].months = 3;
    denied(q, out, MX_BATCH_INPUT);
    rows[2].months = 2;
    rows[1].key = -1;
    denied(q, out, MX_BATCH_INPUT);
    rows[1].key = 7;
    rows[0].opening = rows[2].opening = 1e308;
    q.growth = 2;
    rows[3].receiver = "Missing";
    denied(q, out, MX_BATCH_INPUT);
    rows[3].receiver = "Base";
    denied(q, out, MX_BATCH_NUMERIC);
    rows[0].opening = rows[2].opening = 100;
    q.growth = 0;
    assert(mx_report_batch_v1(&q, &out) == MX_BATCH_OK);
    assert(out.revision == 3 && fabs(values[0] - derived) < 1e-12);
}
"""


def _plan(contract, variant='F0', **options):
    model = make(variant)
    try:
        return prepare(model, contract, **options)
    finally:
        model.close()


def _run(*args, **options):
    result = subprocess.run(args, capture_output=True, text=True, timeout=60, **options)
    if result.returncode:
        raise AssertionError(f'{args!r}: {result.returncode}\n{result.stdout}{result.stderr}')
    return result.stdout


def _client(source, library, name):
    folder = source.parent
    output = folder / (name + EXE_SUFFIX)
    cpp = source.suffix == '.cpp'
    if WINDOWS:
        standard = ['/std:c++17', '/EHsc'] if cpp else ['/std:c11']
        _run('cl.exe', '/nologo', *standard, '/O2', '/fp:strict', '/MT', '/W4', '/WX',
             source, library.with_suffix('.lib'), f'/Fe:{output}', cwd=folder)
    else:
        compiler = ['g++', '-std=c++17'] if cpp else ['gcc', '-std=c11']
        _run(*compiler, *_FLAGS, source, f'-L{folder}', '-lmxfixture', '-Wl,-rpath,$ORIGIN',
             '-lm', '-o', output)
    return output


def _call(symbol, *args):
    value = ct.c_double(-42)
    counts = _STATS(29, 30, 31, 32)
    return symbol(*args, ct.byref(value), counts), value.value, tuple(counts)


class CppChecks(Expected):
    def setUp(self):
        output = os.environ.get('MX_M1_CPP_TEST_OUT')
        if output:
            Path(output).mkdir(parents=True, exist_ok=True)
            self.output = Path(tempfile.mkdtemp(prefix=f'{self._testMethodName}-', dir=output))
        else:
            temporary = tempfile.TemporaryDirectory()
            self.addCleanup(temporary.cleanup)
            if WINDOWS:
                self.addCleanup(gc.collect)
            self.output = Path(temporary.name)

    def _manifest(self, source, plan, symbol):
        manifest = json.loads(source.with_name('manifest.json').read_text(encoding='utf-8'))
        for key in ('identity', 'contract', 'schedule', 'profile'):
            self.assertEqual(manifest[key], plan[key])
        self.assertEqual(manifest['exports'], [symbol])
        self.assertEqual(manifest['source_sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
        return manifest

    def _build_library(self, plan, folder, symbol, **options):
        source = emit(plan, folder, **options)
        library = folder / ('libmxfixture' + DLL_SUFFIX)
        build_library(source, library)
        if WINDOWS:
            exports = _run('dumpbin.exe', '/nologo', '/exports', library)
            symbols = re.findall(r'^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(\S+)', exports, re.M)
            dependencies = _run('dumpbin.exe', '/nologo', '/dependents', library).lower()
            self.assertNotRegex(dependencies, r'python\w*\.dll|(?:nv)?cuda\w*\.dll')
        else:
            symbols = [line.split()[-1] for line in _run('nm', '-D', '--defined-only', library).splitlines()]
            self.assertNotIn('libpython', _run('ldd', library))
        self.assertEqual(symbols, [symbol])
        self._manifest(source, plan, symbol)
        return library

    def _library(self, plan, folder, *, binding=False):
        operation = 'cell' if plan['contract'] == 'recursive' else 'report'
        symbol = f'mx_{operation}_v1'
        library = self._build_library(plan, folder, symbol, binding=binding)
        function = _open_library(library)[symbol]
        function.restype = ct.c_int
        args = (ct.c_char_p, ct.c_int64, ct.c_double, ct.c_uint32, ct.c_double, ct.c_char_p)
        if operation == 'cell':
            args += (ct.c_int32,)
        function.argtypes = (*args, ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint32))
        return library, function

    def test_recursive_library_and_cli(self):
        for profile in (False, True):
            with self.subTest(profile=profile):
                plan = _plan('recursive', profile=profile, native=True)
                folder = self.output / str(profile)
                library, cell = self._library(plan, folder)

                def query(receiver, key, name, month=-1):
                    status, value, counts = _call(cell, receiver.encode(), key, 100, 2, 0,
                                                  name.encode(), month)
                    self.assertEqual(status, 0)
                    self.assertGreater(counts[0], 0)
                    return value

                self.assertEqual(_call(cell, b'Derived', 7, 100, 2, 0, b'overwrite', 1),
                                 (2, -42, (29, 30, 31, 32)))
                self.assert_all_cells(query)
                self.assertEqual(_call(cell, b'Derived', 7, 100, 2, 0, b'overwrite', 1),
                                 (2, -42, (29, 30, 31, 32)))
                self.assert_amount(query(*DERIVED, 'fee', 1), expected_cell(DERIVED, 'fee', 1))
                for receiver, key, name, month in (
                    (b'Missing', 7, b'pv', 0), (b'Derived', -1, b'pv', 0),
                    (b'Derived', 7, b'fee', 0), (b'Derived', 7, b'fee', 3),
                    (b'Derived', 7, b'rate', 0), (b'Derived', 7, b'precs', 0),
                ):
                    self.assertEqual(_call(cell, receiver, key, 100, 2, 0, name, month),
                                     (2, -42, (29, 30, 31, 32)))
                    self.assert_amount(query(*DERIVED, 'pv', 0), expected_cell(DERIVED, 'pv', 0))

                client = folder / 'client.c'
                client.write_text(_C_CLIENT, encoding='utf-8')
                _run(_client(client, library, 'client'), env=_ISOLATED)
                cli = _client(folder / 'cpp_cell_cli.cpp', library, 'cell')
                fee = ('Derived', '7', '100', '2', '0', 'fee', '1')
                for _ in range(2):
                    denied = subprocess.run([cli, *fee, '--overwrite=3'], capture_output=True, timeout=5)
                    self.assertNotEqual(denied.returncode, 0)
                    self.assertEqual(denied.stdout, b'')
                    self.assert_amount(float(_run(cli, *fee, env=_ISOLATED)),
                                       expected_cell(DERIVED, 'fee', 1))
                for name, month in (('pv', 0), ('fee', 1), ('audit', 2)):
                    args = (*DERIVED[:1], '7', '100', '2', '0.01', name, str(month))
                    self.assert_amount(float(_run(cli, *args, env=_ISOLATED)),
                                       expected_cell(DERIVED, name, month, growth=Fraction(1, 100)))
                for name, month in (('overwrite', 0), ('precs', 0), ('fee', 0)):
                    invalid = subprocess.run(
                        [cli, 'Derived', '7', '100', '2', '0', name, str(month)],
                        capture_output=True, text=True, timeout=5,
                    )
                    self.assertNotEqual(invalid.returncode, 0)
                    self.assertEqual(invalid.stdout, '')
                self.assertTrue(library.is_file())

    def test_fixed_report_with_unchanged_hosts(self):
        for profile in (False, True):
            with self.subTest(profile=profile):
                plan = _plan('report', profile=profile, native=True)
                folder = self.output / str(profile)
                source = emit(plan, folder, receiver=BASE[0])
                self.assertEqual(self._manifest(source, plan, 'mx_project_v1')['receivers'],
                                 [BASE[0]])
                hosts = folder / 'native'
                shutil.copytree(_NATIVE, hosts)
                shutil.copyfile(source, hosts / 'mx.cpp')
                build = folder / 'build'
                command = ('powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                           '-File', hosts / 'check.ps1') if WINDOWS else ('bash', hosts / 'check.sh')
                self.assertIn('Native smoke checks passed', _run(*command, build))
                events = (build / 'events').read_text(encoding='utf-8').splitlines()
                actual = [f'{float(line.split()[2]):.2f}' for line in events[:2]]
                self.assertEqual(actual, ['136.61', '310.69'])

    def test_report_binding_schedules_and_access(self):
        for profile in (False, True):
            for schedule in ('ordinary', 'forward', 'reverse'):
                with self.subTest(profile=profile, schedule=schedule):
                    plan = _plan('report', profile=profile, schedule=schedule, native=True)
                    _, report = self._library(plan, self.output / f'{profile}-{schedule}', binding=True)
                    self.assertEqual(_call(report, b'Derived', 7, 100, 2, 0, b'overwrite'),
                                     (2, -42, (29, 30, 31, 32)))
                    for order in (ORDER, ORDER[::-1], [*ORDER, DERIVED]):
                        for receiver, key in order:
                            status, value, counts = _call(report, receiver.encode(), key, 100, 2,
                                                          0, b'fee_pv')
                            self.assertEqual(status, 0)
                            self.assert_amount(value, expected_cell((receiver, key), 'pv', 0))
                            self.assertEqual(counts[1:3], (0, 0) if schedule == 'ordinary' else (2, 2))
                            self.assertEqual(counts[3], 3 if schedule == 'reverse' else 0)
                    for denied in (b'fee', b'audit', b'pv', b'precs', b'succs', b'overwrite'):
                        self.assertEqual(_call(report, b'Derived', 7, 100, 2, 0, denied),
                                         (2, -42, (29, 30, 31, 32)))
                        status, value, _ = _call(report, b'Derived', 7, 100, 2, 0, b'fee_pv')
                        self.assertEqual(status, 0)
                        self.assert_amount(value, expected_cell(DERIVED, 'pv', 0))
                    status, value, counts = _call(report, b'Derived', 7, 100, 0, 0, b'fee_pv')
                    self.assertEqual((status, value, counts[1:3]), (0, 0, (0, 0)))
                    self.assertEqual(_call(report, b'Derived', 7, 1e308, 2, 2, b'fee_pv'),
                                     (4, -42, (29, 30, 31, 32)))

    def test_inactive_producer_and_inactive_root_read(self):
        from m1.runtime import bind
        model = make()
        try:
            model.Derived.balance.formula = "lambda t: opening / H if t == 0 else balance(t - 1) * (1 + g)"
            model.Derived.fee.formula = "lambda t: pv(t) if t == 0 else balance(t) * rate()"
            model.Derived.H = 0
            self.assertEqual(model.Derived[7].pv(0), 0)
            for schedule in ("forward", "reverse"):
                plan = prepare(model, "report", native=True, schedule=schedule)
                host = bind(plan, {DERIVED: (100, 0)})
                self.assertEqual(host.report("fee_pv", [DERIVED]), (0,))
                _, call = self._library(plan, self.output / schedule, binding=True)
                self.assertEqual(_call(call, b"Derived", 7, 100, 0, 0, b"fee_pv")[:2], (0, 0))
                self.assert_amount(_call(call, b"Derived", 7, 100, 2, 0, b"fee_pv")[1],
                                   expected_cell(DERIVED, "pv", 0) / 2)
        finally:
            model.close()

    def test_unfinished_schedule_read_preserves_outputs(self):
        model = make()
        try:
            plan = prepare(model, 'report', native=True)
            model.spec['report']['forward'].reverse()
            with self.assertRaisesRegex(ValueError, 'unsupported fixed graph placement'):
                prepare(model, 'report', native=True)
        finally:
            model.close()

        def unfinished(number, cells, domains, report, schedule, counted, region):
            # Inject after plan verification and keep the native readiness checks active.
            broken = dict(region, order=list(reversed(region['order'])), dense=False)
            return _program(number, cells, domains, report, schedule, counted, broken)

        with patch('m1.cpp._program', new=unfinished):
            _, report = self._library(plan, self.output, binding=True)
        self.assertEqual(_call(report, b'Derived', 7, 100, 2, 0, b'fee_pv'),
                         (2, -42, (29, 30, 31, 32)))

    def test_uncounted_batch_cannot_mask_division_faults(self):
        model = make()
        self.addCleanup(model.close)
        model.Derived.fee.formula = 'lambda t: balance(t) + 1.0 / (1.0 / (t - t))'
        for schedule in ('forward', 'reverse'):
            plan = prepare(model, 'report', schedule=schedule, native=True)
            folder = self.output / schedule
            library = self._build_library(plan, folder, 'mx_report_batch_v1', batch=True)
            client = folder / 'fault.c'
            client.write_text(r'''
#include "mx_batch.h"
#include <assert.h>
int main(void) {
    double values[] = {-42, -42};
    mx_batch_row_v1 rows[] = {{"Base", 0, 100, 2}, {"Derived", 7, 100, 2}};
    mx_batch_request_v1 q = {sizeof(q), 2, 2, "fee_pv", 0, rows};
    mx_batch_result_v1 out = {sizeof(out), 2, values, 1};
    assert(mx_report_batch_v1(&q, &out) == MX_BATCH_NUMERIC);
    assert(values[0] == -42 && values[1] == -42 && out.revision == 1);
    rows[1].months = 0;
    assert(mx_report_batch_v1(&q, &out) == MX_BATCH_OK && values[1] == 0);
}''', encoding='utf-8')
            _run(_client(client, library, 'fault'), env=_ISOLATED)

    def test_native_named_batch(self):
        for profile in (False, True):
            with self.subTest(profile=profile):
                folder = self.output / str(profile)
                plan = _plan('report', 'F1', profile=profile, native=True)
                library = self._build_library(plan, folder, 'mx_report_batch_v1', batch=True)
                client = folder / 'batch.c'
                client.write_text(_BATCH_CLIENT, encoding='utf-8')
                _run(_client(client, library, 'batch'), env=_ISOLATED)
                callback = _plan('report', 'F2', profile=profile)
                with self.assertRaisesRegex(ValueError, 'reachable Python callback'):
                    emit(callback, folder / 'invalid', batch=True)
                self.assertFalse((folder / 'invalid').exists())

    def test_callback_packaging_boundary(self):
        for profile in (False, True):
            for variant, contract in (('F1', 'recursive'), ('F2', 'recursive'), ('F2', 'report')):
                with self.subTest(profile=profile, variant=variant, contract=contract):
                    plan = _plan(contract, variant, profile=profile)
                    with self.assertRaisesRegex(ValueError, 'reachable Python callback'):
                        emit(plan, self.output / 'invalid')
                    self.assertFalse((self.output / 'invalid').exists())
            plan = _plan('report', 'F1', profile=profile, native=True)
            _, report = self._library(plan, self.output / str(profile), binding=True)
            status, value, _ = _call(report, b'Derived', 7, 100, 2, 0, b'fee_pv')
            self.assertEqual(status, 0)
            self.assert_amount(value, expected_cell(DERIVED, 'pv', 0))
