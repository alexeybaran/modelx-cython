"""Run the frozen CUDA fixture matrix and retain local execution receipts."""

from contextlib import contextmanager
import ctypes as ct
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread

from .cpp import emit as emit_cpp
from .cpu_build import DLL_SUFFIX, build_library
from .cuda_build import CLIENT, LIBRARY, WINDOWS, build, emit as emit_cuda
from .fixture import make
from .planner import prepare
from .test_semantics import Expected, MONTHS, VARIANTS, expected_cell

CHECK = Expected()
ROOTS = (("pv", 0), ("fee", 1), ("audit", 2))
BASE = ("Base", 0)
DERIVED = ("Derived", 7)
SENTINEL = -987.0
SUCCESS, INPUT, CAPACITY, NUMERIC, DEPTH, UNFINISHED, DRIVER, DISABLED, CANCELLED = range(9)


class Row(ct.Structure):
    _fields_ = [("receiver", ct.c_char_p), ("key", ct.c_int64), ("opening", ct.c_double),
                ("horizon", ct.c_uint32), ("growth", ct.c_double)]


class Control(ct.Structure):
    _fields_ = [("workspace", ct.c_uint64), ("depth", ct.c_uint32), ("mode", ct.c_uint32)]


class Evidence(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in
                "workspace retained uploaded downloaded vram_before vram_during vram_after".split()] + [
        (name, ct.c_uint32) for name in
        ("launches syncs continuations cache_hits completed device_writes depth root_depth "
         "handoff_writes handoff_reads reverse_writes consumed").split()
    ]


class Coordinate(ct.Structure):
    _fields_ = [("receiver", ct.c_char_p), ("key", ct.c_int64), ("cell", ct.c_char_p),
                ("month", ct.c_int32), ("depth", ct.c_uint32)]


def configure(lib, name, args, result=ct.c_int):
    function = getattr(lib, name)
    function.argtypes = args
    function.restype = result
    return function


class Artifact:
    def __init__(self, folder, contract):
        self.folder = folder
        self.report = contract == "report"
        library = folder / LIBRARY
        self.lib = ct.CDLL(str(library))
        self.open = configure(self.lib, "mx_cuda_open_v1", [ct.c_uint, ct.POINTER(ct.c_void_p)])
        self.close = configure(self.lib, "mx_cuda_close_v1", [ct.c_void_p], None)
        self.cancel = configure(self.lib, "mx_cuda_cancel_v1", [ct.c_void_p], None)
        self.metrics = configure(self.lib, "mx_cuda_evidence_v1", [ct.c_void_p, ct.POINTER(Evidence)])
        signature = [ct.c_void_p, ct.POINTER(Row), ct.c_size_t, ct.c_char_p]
        if not self.report:
            signature += [ct.c_int32]
            self.coordinate = configure(self.lib, "mx_cuda_completed_v1",
                                        [ct.c_void_p, ct.c_size_t, ct.POINTER(Coordinate)])
        signature += [ct.POINTER(Control), ct.POINTER(ct.c_double)]
        symbol = "mx_cuda_report_v1" if self.report else "mx_cuda_cells_v1"
        self.request = configure(self.lib, symbol, signature)
        if WINDOWS:
            symbols = subprocess.check_output(["dumpbin", "/exports", library], text=True)
            fields = (line.split() for line in symbols.splitlines())
            public = {row[3] for row in fields if len(row) >= 4 and row[0].isdigit() and len(row[2]) == 8}
            dependencies = subprocess.check_output(["dumpbin", "/dependents", library], text=True).lower()
            assert "python" not in dependencies and "nvrtc" not in dependencies
        else:
            symbols = subprocess.check_output(["nm", "-D", "--defined-only", library], text=True)
            public = {line.split()[-1] for line in symbols.splitlines() if " mx_cuda_" in line}
            dependencies = subprocess.check_output(["ldd", library], text=True)
            assert "libcuda.so.1" in dependencies and "not found" not in dependencies
            assert "libpython" not in dependencies and "libnvrtc" not in dependencies
        required = {symbol, "mx_cuda_open_v1", "mx_cuda_close_v1", "mx_cuda_cancel_v1",
                    "mx_cuda_evidence_v1"}
        assert public == (required if self.report else required | {"mx_cuda_completed_v1"}), public

    @contextmanager
    def session(self, placement):
        session = ct.c_void_p()
        assert self.open(placement, ct.byref(session)) == SUCCESS
        try:
            yield session
        finally:
            self.close(session)

    def call(self, session, root, month=-1, *, keys=(DERIVED,), growth=0, horizon=2,
             opening=100, status=SUCCESS, control=None):
        rows = (Row * len(keys))(*(Row(receiver.encode(), key, opening, horizon, growth)
                                  for receiver, key in keys))
        output = (ct.c_double * len(rows))(*[SENTINEL] * len(rows))
        args = [session, rows, len(rows), root.encode()]
        if not self.report:
            args.append(month)
        args += [ct.byref(control) if control is not None else None, output]
        result = self.request(*args)
        assert result == status, (self.folder, root, result, status)
        if status:
            assert tuple(output) == (SENTINEL,) * len(rows)
        return tuple(output)

    def evidence(self, session):
        ev = Evidence()
        assert self.metrics(session, ct.byref(ev)) == SUCCESS
        return {name: getattr(ev, name) for name, _ in Evidence._fields_}

    def coordinates(self, session, count):
        result = []
        for i in range(count):
            coordinate = Coordinate()
            assert self.coordinate(session, i, ct.byref(coordinate)) == SUCCESS
            result.append((coordinate.receiver.decode(), coordinate.key, coordinate.cell.decode(),
                           coordinate.month, coordinate.depth))
        return result

    def cli(self, placement, root, month=-1, *, horizon=2, status=SUCCESS, extra=()):
        args = [self.folder / CLIENT, "--evidence", *extra, placement, root]
        if not self.report:
            args.append(str(month))
        args += ["Derived", "7", "100", str(horizon), "0"]
        result = subprocess.run(args, cwd=self.folder, capture_output=True, text=True)
        assert result.returncode == status, (args, result.stderr)
        if status:
            assert not result.stdout and result.stderr
            return None, None
        value, counters, *lines = result.stdout.splitlines()
        evidence = {k: int(v) for k, v in (part.split("=") for part in counters.split())}
        evidence["coordinates"] = lines
        return float(value), evidence


def cpu_control(plan, folder):
    native = emit_cpp(plan, folder)
    library = folder / f"libcpu{DLL_SUFFIX}"
    build_library(native, library)
    call = configure(ct.CDLL(str(library)), "mx_cell_v1",
                     [ct.c_char_p, ct.c_int64, ct.c_double, ct.c_uint32, ct.c_double,
                      ct.c_char_p, ct.c_int32, ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint32)])

    def get(receiver, key, root, month, growth=0, horizon=2):
        value = ct.c_double()
        counts = (ct.c_uint32 * 4)()
        status = call(receiver.encode(), key, 100, horizon, growth,
                      root.encode(), month, ct.byref(value), counts)
        assert status == 0
        return value.value

    return get


def verify_recursive(artifact, model, cpu, receipts):
    for placement, label in enumerate(("device", "host", "stack")):
        for root, month in ROOTS:
            oracle = expected_cell(DERIVED, root, month)
            live = model.Derived[7].cells[root](month)
            CHECK.assert_amount(live, oracle)
            CHECK.assert_amount(cpu(*DERIVED, root, month), oracle)
            with artifact.session(placement) as session:
                if root == "fee":
                    artifact.call(session, "overwrite", month, status=INPUT)
                value, = artifact.call(session, root, month)
                CHECK.assert_amount(value, oracle)
                ev = artifact.evidence(session)
                assert ev["launches"] == ev["syncs"] > 0 and ev["consumed"] == 1, ev
                assert ev["completed"] == ev["device_writes"] > 0
                actual = artifact.coordinates(session, ev["completed"])
                assert len(set(actual)) == len(actual)
                assert (*DERIVED, root, month, 1) in actual
                if root == "pv":
                    expected = {("rate", -1), ("balance", 0), ("balance", 1), ("balance", 2),
                                ("fee", 1), ("fee", 2), ("pv", 0), ("pv", 1), ("pv", 2)}
                    assert {(cell, t) for _, _, cell, t, _ in actual} == expected, actual
                    assert ev["depth"] == (1 if placement == 1 else 4), ev
                assert ev["continuations"] == (ev["device_writes"] if placement == 1 else 0)
                if placement != 1:
                    assert ev["launches"] == 1, ev
                receipts.append(dict(path=label, client="ABI", root=root, month=month,
                                     value=value, coordinates=actual, **ev))
            if root == "fee":
                artifact.cli(label, root, month, status=INPUT, extra=("--overwrite=3",))
            value, ev = artifact.cli(label, root, month)
            CHECK.assert_amount(value, oracle)
            assert ev["launches"] == ev["syncs"] > 0 and ev["consumed"] == 1
            assert len(ev["coordinates"]) == ev["writes"]
            assert ev["depth"] == max(coordinate[-1] for coordinate in actual)
            assert ev["coordinates"] == [" ".join(map(str, coordinate)) for coordinate in actual]
            receipts.append(dict(path=label, client="CLI", root=root, month=month, value=value, **ev))
        with artifact.session(placement) as session:
            for i, keys in enumerate(((DERIVED, BASE, DERIVED), (BASE, DERIVED, BASE))):
                values = artifact.call(session, "pv", 0, keys=keys)
                for key, value in zip(keys, values):
                    CHECK.assert_amount(value, expected_cell(key, "pv", 0))
                if i == 0:
                    ev = artifact.evidence(session)
                    assert ev["completed"] == 18 and ev["consumed"] == 3
                    assert ev["launches"] == (9 if placement == 1 else 1), ev
            ev = artifact.evidence(session)
            assert ev["cache_hits"] == ev["consumed"] == 3 and ev["launches"] == 0, ev
            CHECK.assert_amount(artifact.call(session, "fee", 1)[0], 2)
            assert artifact.evidence(session)["cache_hits"] == 1
            CHECK.assert_amount(artifact.call(session, "audit", 2)[0], 102)
            assert artifact.evidence(session)["launches"] == 1
            changed = artifact.call(session, "pv", 0, growth=.01)[0]
            CHECK.assert_amount(changed, expected_cell(DERIVED, "pv", 0, growth=Fraction(1, 100)))
            for root, months in [("rate", [-1]), *MONTHS.items()]:
                for month in months:
                    for key in (BASE, DERIVED):
                        value, = artifact.call(session, root, month, keys=(key,))
                        CHECK.assert_amount(value, cpu(*key, root, month))
                        CHECK.assert_amount(value, getattr(model, key[0])[key[1]].cells[root](
                            *(() if month < 0 else (month,))))
            negatives = [
                dict(root="overwrite", month=1, status=INPUT),
                dict(keys=(("Derived", -1),), status=INPUT),
                dict(keys=(("Missing", 7),), status=INPUT),
                dict(month=3, status=INPUT),
                dict(month=121, keys=(), status=INPUT),
                dict(growth=-1, status=INPUT),
                dict(growth=float("nan"), status=INPUT),
                dict(opening=1e308, growth=10, status=NUMERIC),
                dict(growth=.02, control=Control(1, 0, 0), status=CAPACITY),
                dict(control=Control(1, 0, 0), status=CAPACITY),
                dict(growth=.02, control=Control(0, 1, 0), status=DEPTH),
                dict(control=Control(0, 0, 1), status=DISABLED),
                dict(growth=.02, control=Control(0, 0, 2), status=CANCELLED),
            ]
            for params in negatives:
                before = artifact.evidence(session)
                artifact.call(session, **({"root": "pv", "month": 0} | params))
                assert artifact.evidence(session) == before
                CHECK.assert_amount(artifact.call(session, "pv", 0)[0], expected_cell(DERIVED, "pv", 0))
                assert artifact.evidence(session)["cache_hits"] == 1
                if params.get("root") == "overwrite":
                    CHECK.assert_amount(artifact.call(session, "fee", 1)[0], expected_cell(DERIVED, "fee", 1))
            assert artifact.call(session, "pv", 0, horizon=0) == (0.0,)
            assert {c[2] for c in artifact.coordinates(session, 1)} == {"pv"}
            with artifact.session(placement) as rebound:
                CHECK.assert_amount(artifact.call(rebound, "pv", 0, growth=.01)[0],
                                    expected_cell(DERIVED, "pv", 0, growth=Fraction(1, 100)))
            assert artifact.call(session, "pv", 0, horizon=0) == (0.0,)
            assert artifact.evidence(session)["cache_hits"] == 1
        artifact.cli(label, "pv", 0, status=DISABLED, extra=("--disable-launch",))


def verify_report(artifact, schedule, receipts):
    with artifact.session(0) as session:
        artifact.call(session, "overwrite", status=INPUT)
        for keys in ((DERIVED, BASE), (BASE, DERIVED, BASE)):
            values = artifact.call(session, "fee_pv", keys=keys)
            for key, value in zip(keys, values):
                CHECK.assert_amount(value, expected_cell(key, "pv", 0))
        ev = artifact.evidence(session)
        assert ev["cache_hits"] == ev["consumed"] == 3 and ev["launches"] == 0
        before = artifact.evidence(session)
        for name in ("audit", "fee", "pv", "precs", "preds", "precedents", "succs", "overwrite"):
            artifact.call(session, name, status=INPUT)
            assert artifact.evidence(session) == before
            CHECK.assert_amount(artifact.call(session, "fee_pv")[0], expected_cell(DERIVED, "pv", 0))
            before = artifact.evidence(session)
            artifact.cli("device", name, status=INPUT)
        for params in (dict(control=Control(0, 0, 1), status=DISABLED),
                       dict(keys=(DERIVED, ("Derived", -1)), status=INPUT),
                       dict(growth=.01, control=Control(1, 0, 0), status=CAPACITY),
                       dict(growth=.01, control=Control(0, 0, 2), status=CANCELLED)):
            artifact.call(session, "fee_pv", **params)
            assert artifact.evidence(session) == before
        rows = (Row * 2)(Row(b"Derived", 7, 100, 2, 0), Row(b"Derived", 7, 100, 2, .01))
        output = (ct.c_double * 2)(SENTINEL, SENTINEL)
        assert artifact.request(session, rows, 2, b"fee_pv", None, output) == INPUT
        assert tuple(output) == (SENTINEL, SENTINEL)
        assert artifact.evidence(session) == before
        assert artifact.call(session, "fee_pv", horizon=0) == (0.0,)
        assert artifact.evidence(session)["handoff_reads"] == 0
        assert artifact.evidence(session)["device_writes"] == 1
        for growth in (Fraction(1, 100), Fraction(0)):
            CHECK.assert_amount(artifact.call(session, "fee_pv", growth=float(growth))[0],
                                expected_cell(DERIVED, "pv", 0, growth=growth))
            ev = artifact.evidence(session)
            assert ev["launches"] == ev["syncs"] == (1 if schedule == "ordinary" else 2), ev
            assert ev["handoff_writes"] == ev["handoff_reads"] == (0 if schedule == "ordinary" else 2)
            assert ev["reverse_writes"] == (3 if schedule == "reverse" else 0)
        receipts.append(dict(path=schedule, client="ABI", root="fee_pv", **ev))
    artifact.cli("device", "fee_pv", status=INPUT, extra=("--overwrite=3",))
    value, ev = artifact.cli("device", "fee_pv")
    CHECK.assert_amount(value, expected_cell(DERIVED, "pv", 0))
    receipts.append(dict(path=schedule, client="CLI", root="fee_pv", value=value, **ev))
    artifact.cli("device", "fee_pv", status=INPUT, extra=("--fields=fee",))
    artifact.cli("device", "fee_pv", status=DISABLED, extra=("--disable-launch",))
    artifact.cli("device", "fee_pv", status=CANCELLED, extra=("--cancel",))


def cancellation_and_cache(artifact):
    with artifact.session(1) as session:
        value = artifact.call(session, "pv", 0)
        before = artifact.evidence(session)
        started = Event()
        result = []

        def request():
            rows = (Row * 1)(Row(b"Derived", 7, 100, 120, .02))
            output = (ct.c_double * 1)(SENTINEL)
            started.set()
            result.append((artifact.request(session, rows, 1, b"pv", 0, None, output), output[0]))

        worker = Thread(target=request)
        worker.start()
        assert started.wait(10)
        while worker.is_alive():
            artifact.cancel(session)
            worker.join(.001)
        assert result == [(CANCELLED, SENTINEL)] and artifact.evidence(session) == before
        assert artifact.call(session, "pv", 0) == value
        assert artifact.evidence(session)["cache_hits"] == 1
    with artifact.session(0) as session:
        keys = tuple(("Derived", key) for key in range(1025))
        assert artifact.call(session, "pv", 0, keys=keys, horizon=0) == (0.,) * len(keys)
        ev = artifact.evidence(session)
        assert ev["consumed"] == len(keys) and ev["retained"] == 1024 * 5 * 16
        assert artifact.call(session, "pv", 0, keys=keys[:1], horizon=0) == (0.,)
        assert artifact.evidence(session)["launches"] == 1
        assert artifact.call(session, "pv", 0, keys=keys[:1], horizon=0) == (0.,)
        assert artifact.evidence(session)["cache_hits"] == 1
    return {"external_cancellation": "passed", "retained_rows_at_capacity": 1024}


def process_memory():
    if WINDOWS:
        class Counters(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("page_faults", ct.c_uint32),
                        ("peak", ct.c_size_t), ("current", ct.c_size_t), ("other", ct.c_size_t * 6)]

        kernel = ct.WinDLL("kernel32", use_last_error=True)
        process = configure(kernel, "GetCurrentProcess", [], ct.c_void_p)
        read = configure(kernel, "K32GetProcessMemoryInfo",
                         [ct.c_void_p, ct.POINTER(Counters), ct.c_uint32])
        counters = Counters(ct.sizeof(Counters))
        if not read(process(), ct.byref(counters), counters.size):
            raise ct.WinError(ct.get_last_error())
        return counters.current, counters.peak // 1024
    import resource

    pages = Path("/proc/self/statm").read_text().split()[1]
    return int(pages) * os.sysconf("SC_PAGE_SIZE"), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def windows_driver():
    # The toolkit's cuda.lib can load the driver dynamically rather than import it in the PE.
    kernel = ct.WinDLL("kernel32")
    handle = configure(kernel, "GetModuleHandleW", [ct.c_wchar_p], ct.c_void_p)("nvcuda.dll")
    assert handle
    name = ct.create_unicode_buffer(32768)
    read = configure(kernel, "GetModuleFileNameW", [ct.c_void_p, ct.c_wchar_p, ct.c_uint32], ct.c_uint32)
    assert 0 < read(handle, name, len(name)) < len(name)
    return name.value


def memory_check(artifact):
    with artifact.session(0) as session:
        record = {}
        for horizon in (2, 20):
            CHECK.assert_amount(artifact.call(session, "fee_pv", horizon=horizon)[0],
                                expected_cell(DERIVED, "pv", 0, horizon=horizon))
            record[horizon] = artifact.evidence(session) | {"rss_bytes": process_memory()[0]}
        assert record[20]["workspace"] > record[2]["workspace"]
        _, peak = process_memory()
        for i in range(100):
            growth = Fraction(i, 10000)
            value, = artifact.call(session, "fee_pv", growth=float(growth))
            CHECK.assert_amount(value, expected_cell(DERIVED, "pv", 0, growth=growth))
            committed = artifact.evidence(session)
            artifact.call(session, "fee_pv", growth=.02, control=Control(0, 0, 2), status=CANCELLED)
            assert artifact.evidence(session) == committed
            assert committed["retained"] == record[2]["retained"]
        CHECK.assert_amount(artifact.call(session, "fee_pv", growth=.03)[0],
                            expected_cell(DERIVED, "pv", 0, growth=Fraction(3, 100)))
        current, final_peak = process_memory()
        final = artifact.evidence(session) | {"rss_bytes": current}
        return dict(horizons=record, repetitions=100, final=final, rss_peak_before_kib=peak,
                    rss_peak_after_kib=final_peak)


def mutations(folder):
    mixed = make()
    try:
        mixed.Derived.pv.formula = "lambda t: balance(t) if t == H else fee(t + 1) + pv(t + 1)"
        build(prepare(mixed, "report", native=True), folder / "mixed-terminal")
        artifact = Artifact(folder / "mixed-terminal", "report")
        with artifact.session(0) as session:
            assert artifact.call(session, "fee_pv", keys=(BASE, DERIVED), horizon=0) == (0, 100)
            artifact.call(session, "fee_pv", keys=(BASE,))
            assert artifact.evidence(session)["handoff_writes"] == 2
    finally:
        mixed.close()
    model = make()
    try:
        spec = model.spec
        spec["report"]["forward"].reverse()
        model.spec = spec
        with CHECK.assertRaisesRegex(ValueError, "scheduled coordinate read before completion"):
            prepare(model, "report", native=True)
        spec["report"]["forward"].reverse()
        model.spec = spec
        model.Base.fee.formula = "lambda t: (balance(t) + (0 if t == H else balance(t + 1))) * rate()"
        broken = prepare(model, "report", native=True)
        build(broken, folder / "unfinished")
        artifact = Artifact(folder / "unfinished", "report")
        with artifact.session(0) as session:
            artifact.call(session, "fee_pv", keys=(BASE,), status=UNFINISHED)
            assert artifact.evidence(session)["consumed"] == 0
        model.Base.fee.formula = "lambda t: balance(t + 1) * rate()"
        broken = prepare(model, "recursive", native=True)
        build(broken, folder / "padding")
        artifact = Artifact(folder / "padding", "recursive")
        for placement in (0, 1, 2):
            with artifact.session(placement) as session:
                artifact.call(session, "fee", 2, keys=(BASE,), status=UNFINISHED)
                assert artifact.evidence(session)["consumed"] == 0
        del broken["receivers"]["Derived"]["audit"]
        with CHECK.assertRaisesRegex(ValueError, "complete coverage"):
            emit_cuda(broken)
    finally:
        model.close()


def check(folder):
    folder.mkdir(parents=True, exist_ok=True)
    receipts = {"device": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"],
        text=True).strip()}
    accepted, rejected = 0, 0
    for profile in (False, True):
        for variant in VARIANTS:
            for contract in ("recursive", "report"):
                model = make(variant)
                label = f"{variant}-{contract}-{int(profile)}"
                try:
                    try:
                        plan = prepare(model, contract, native=True, profile=profile)
                    except ValueError as exc:
                        assert variant == "F2" or (variant == "F1" and contract == "recursive")
                        assert "line" in str(exc) and "via" in str(exc) and "adjust" in str(exc)
                        receipts[label] = {"rejection": str(exc)}
                        rejected += 1
                        continue
                    assert variant == "F0" or (variant == "F1" and contract == "report")
                    accepted += 1
                    entries = []
                    manifest = build(plan, folder / label)
                    receipts[label] = {"manifest": manifest, "execution": entries}
                    artifact = Artifact(folder / label, contract)
                    if contract == "recursive":
                        cpu = cpu_control(plan, folder / f"{label}-cpu")
                        verify_recursive(artifact, model, cpu, entries)
                        if WINDOWS and "driver_library" not in receipts:
                            receipts["driver_library"] = windows_driver()
                        if not profile:
                            receipts["cancellation_and_cache"] = cancellation_and_cache(artifact)
                    else:
                        verify_report(artifact, "forward", entries)
                        if variant == "F0":
                            for schedule in ("ordinary", "reverse"):
                                tuned = prepare(model, contract, native=True, profile=profile,
                                                schedule=schedule)
                                path = folder / f"{label}-{schedule}"
                                manifest = build(tuned, path)
                                scheduled = receipts[path.name] = {"manifest": manifest, "execution": []}
                                verify_report(Artifact(path, contract), schedule, scheduled["execution"])
                            if not profile:
                                receipts["memory"] = memory_check(artifact)
                finally:
                    model.close()
    assert accepted == rejected == 6
    mutations(folder)
    (folder / "cuda-evidence.json").write_text(json.dumps(receipts, indent=2), encoding="utf8")
    print("CUDA fixture checks passed: 6 preparations, 6 rejections, 24 declared cold requests, "
          "12 explicit stack requests, 4 supplementary report preparations, 2 validity mutations.")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
