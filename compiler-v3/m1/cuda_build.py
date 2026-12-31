"""Lower a shared logical plan to an isolated, Python-free CUDA package."""

import ctypes as ct
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import subprocess

from .cpp import _literal, lower_formula, needs_ordered_discovery
from .planner import verify

SOURCE = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
LIBRARY = "mx_cuda.dll" if WINDOWS else "libmx_cuda.so"
CLIENT = "mx_cuda.exe" if WINDOWS else "mx_cuda"


def emit(plan):
    domains = plan["domains"]
    cells = {cell: i for i, cell in enumerate(domains)}
    receivers = plan["receivers"]
    if any(formulas.keys() != domains.keys() for formulas in receivers.values()):
        raise ValueError("CUDA requires complete coverage for the selected contract")
    is_report = plan["contract"] == "report"
    schedule = plan["schedule"] if is_report else "ordinary"
    report = plan["report"] if is_report else None
    forward = report["forward"] if schedule != "ordinary" else []
    reverse = [cells[name] for name in report["reverse"]] if schedule == "reverse" else []
    forward_order = [cells[name] for receiver in receivers
                     for name in plan["regions"].get(receiver, {}).get("order", forward)]
    handoff = [f"(receiver == {i} && cell == {cells[name]})"
               for i, receiver in enumerate(receivers)
               for name in plan["regions"].get(receiver, {}).get("handoff", [])]

    def name(ident):
        return "t" if ident == "t" else f"in.{ident}"

    def call(ident, args):
        return f"read({cells[ident]}, {args[0] if args else '-1'})"

    def dependencies(sites):
        for target, shift, guards in sites:
            if target is None:
                continue
            conditions = [f"t {'!=' if g.startswith('!') else '=='} {'in.H' if g[-1] == 'H' else '0'}"
                          for g in guards]
            prefix = f"if ({' && '.join(conditions)}) " if conditions else ""
            at = "-1" if shift is None else f"t + ({shift})"
            yield f"            {prefix}(void)read({cells[target]}, {at});"

    def table(function, rows, default):
        if not rows:
            return f"MX_FN int {function}(int) {{ return {default}; }}"
        return "\n".join([f"MX_FN int {function}(int i) {{", "    switch (i) {",
                          *(f"    case {i}: return {value};" for i, value in enumerate(rows)),
                          f"    default: return {default};", "    }", "}"])

    def predicate(function, members):
        body = " || ".join(f"cell == {i}" for i in sorted(members))
        return f"MX_FN bool {function}(int cell) {{ return {body or 'cell < 0'}; }}"

    def names(values):
        return "{" + ", ".join(map(_literal, values)) + "}"

    code = [
        "#ifdef __CUDACC_RTC__", "#define MX_FN __device__ __forceinline__",
        "#else", "#define MX_FN inline", "#endif",
        f"constexpr int cell_count = {len(cells)};",
        table("skip_empty_forward", [int(plan["regions"].get(r, {}).get("skip_empty_forward", False))
                                     for r in receivers], 0),
        f"constexpr int schedule_mode = {dict(ordinary='ordinary', forward='consumer', reverse='reverse')[schedule]};",
        table("min_month", [v if v is not None else -1 for v in domains.values()], -2),
        predicate("forward_cell", [cells[name] for name in forward]),
        predicate("reverse_cell", reverse),
        ("MX_FN bool crosses_handoff(int receiver, int cell) { return " + " || ".join(handoff) + "; }"
         if handoff else "MX_FN bool crosses_handoff(int, int) { return false; }"),
        table("forward_at", forward_order, -1), table("reverse_at", reverse, -1),
        f"MX_FN int region_size(int phase) {{ return phase == producer ? {len(forward)} : {len(reverse)}; }}",
        "MX_FN int region_cell(int phase, int receiver, int i) {",
        f"    return phase == producer ? forward_at(receiver * {len(forward)} + i) : reverse_at(i);",
        "}",
        "MX_FN bool valid_month(int cell, int t, int H) {",
        "    const int minimum = min_month(cell);",
        "    return minimum == -1 ? t == -1 : minimum >= 0 && t >= minimum && t <= H;",
        "}",
        "template<class Dependency>",
        "MX_FN double method(const Inputs &in, int cell, int t, Dependency read) {",
        "    (void)t; (void)read;",
        "    switch (in.receiver) {",
    ]
    for receiver, formulas in enumerate(receivers.values()):
        code += [f"    case {receiver}:", "        switch (cell) {"]
        for cell, formula in formulas.items():
            lowered = lower_formula(formula, name, call, check=lambda value: f"read.checked({value})",
                                    stopped="read.stopped()")
            code += [f"        case {cells[cell]}: return {lowered};"]
        code += ["        }", "        break;"]
    code += [
        "    }", "    return 0;", "}", "#ifndef __CUDACC_RTC__",
        f"constexpr bool is_report = {str(is_report).lower()};",
        f"const char *const receiver_names[] = {names(receivers)};",
        f"const char *const cell_names[] = {names(cells)};",
    ]
    if report:
        code += [f"constexpr const char *report_name = {_literal(report['name'])};",
                 f"constexpr int report_cell = {cells[report['root']]}, report_month = {report['at']};"]
    code += [
        "#endif",
        "template<class Dependency>",
        "MX_FN void dependencies(const Inputs &in, int cell, int t, Dependency read) {",
        "    (void)t; (void)read;",
        "    switch (in.receiver) {",
    ]
    for index, (receiver, formulas) in enumerate(receivers.items()):
        code += [f"    case {index}:", "        switch (cell) {"]
        for cell, sites in plan["reads"][receiver].items():
            body = (["            (void)method(in, cell, t, read);"]
                    if needs_ordered_discovery(formulas[cell]) else dependencies(sites))
            code += [f"        case {cells[cell]}:", *body, "            return;"]
        code += ["        }", "        break;"]
    return "\n".join([*code, "    }", "}", "#undef MX_FN", ""])


def cubin(source, architecture):
    library = os.environ.get("MX_CUDA_NVRTC") or ctypes.util.find_library("nvrtc")
    if not library:
        raise RuntimeError("CUDA build requires NVRTC. Set MX_CUDA_NVRTC to its library.")
    if WINDOWS:
        library = Path(library).resolve()
        with os.add_dll_directory(str(library.parent)):
            return compile_cubin(ct.WinDLL(str(library)), source, architecture)
    return compile_cubin(ct.CDLL(library), source, architecture)


def compile_cubin(nvrtc, source, architecture):
    pointer, size, string = ct.c_void_p, ct.c_size_t, ct.c_char_p
    nvrtc.nvrtcCreateProgram.argtypes = [ct.POINTER(pointer), string, string, ct.c_int,
                                        ct.POINTER(string), ct.POINTER(string)]
    nvrtc.nvrtcCompileProgram.argtypes = [pointer, ct.c_int, ct.POINTER(string)]
    for kind in ("CUBIN", "ProgramLog"):
        getattr(nvrtc, f"nvrtcGet{kind}Size").argtypes = [pointer, ct.POINTER(size)]
        getattr(nvrtc, f"nvrtcGet{kind}").argtypes = [pointer, pointer]
    nvrtc.nvrtcDestroyProgram.argtypes = [ct.POINTER(pointer)]
    nvrtc.nvrtcVersion.argtypes = [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]

    def check(code):
        if code:
            raise RuntimeError(f"NVRTC error {code}")

    def retrieve(kind):
        length = size()
        check(getattr(nvrtc, f"nvrtcGet{kind}Size")(program, ct.byref(length)))
        buffer = ct.create_string_buffer(length.value)
        check(getattr(nvrtc, f"nvrtcGet{kind}")(program, buffer))
        return buffer.raw

    program = pointer()
    major, minor = ct.c_int(), ct.c_int()
    check(nvrtc.nvrtcVersion(ct.byref(major), ct.byref(minor)))
    check(nvrtc.nvrtcCreateProgram(ct.byref(program), source.encode(), b"model.cu", 0, None, None))
    try:
        options = (string * 3)(f"--gpu-architecture={architecture}".encode(),
                               b"--std=c++17", b"--fmad=false")
        status = nvrtc.nvrtcCompileProgram(program, len(options), options)
        log = retrieve("ProgramLog").rstrip(b"\0").decode()
        if status:
            raise RuntimeError(log)
        return retrieve("CUBIN"), log, f"{major.value}.{minor.value}"
    finally:
        check(nvrtc.nvrtcDestroyProgram(ct.byref(program)))


def compile_host(folder, contract):
    definition = f"MX_CUDA_{contract}"
    runtime, cli = SOURCE / "cuda_runtime.cpp", SOURCE / "cuda_cli.cpp"
    if WINDOWS:
        compiler = os.environ.get("CXX", "cl")
        driver_dir = os.environ.get("MX_CUDA_DRIVER_DIR")
        if not driver_dir:
            raise RuntimeError("Set MX_CUDA_DRIVER_DIR to the x64 directory containing cuda.lib.")
        driver = Path(driver_dir).resolve() / "cuda.lib"
        flags = ["/nologo", "/std:c++17", "/O2", "/EHsc", "/fp:strict", "/W4", "/WX",
                 f"/D{definition}"]
        subprocess.run([compiler, *flags, "/DMX_CUDA_BUILD_DLL", "/LD", "/I.", runtime, driver,
                        f"/Fe{LIBRARY}"],
                       cwd=folder, check=True)
        subprocess.run([compiler, *flags, cli, "mx_cuda.lib", f"/Fe{CLIENT}"],
                       cwd=folder, check=True)
        version = subprocess.check_output([compiler, "/?"], stderr=subprocess.STDOUT,
                                          text=True, errors="replace")
    else:
        flags = ["-std=c++17", "-O2", "-ffp-contract=off", "-pthread", "-Wall", "-Wextra", "-Werror"]
        compiler = os.environ.get("CXX", "c++")
        link = ["-L", os.environ.get("MX_CUDA_DRIVER_DIR", "/usr/lib/wsl/lib"), "-l:libcuda.so.1"]
        subprocess.run([compiler, *flags, "-shared", "-fPIC", "-fvisibility=hidden",
                        f"-D{definition}", "-I", str(folder), runtime,
                        *link, "-o", folder / LIBRARY], check=True)
        subprocess.run([compiler, *flags, f"-D{definition}", cli,
                        "-L", str(folder), "-lmx_cuda", "-Wl,-rpath,$ORIGIN",
                        "-o", folder / CLIENT], check=True)
        version = subprocess.check_output([compiler, "--version"], text=True)
    return version.strip().splitlines()[0]


def build(plan, folder, architecture="sm_86"):
    verify(plan)
    if plan["callback"] is not None:
        raise ValueError("CUDA requires a plan closed over native operations")
    if plan.get("uncached"):
        raise ValueError("CUDA cannot package an uncached Cell")
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    host = emit(plan)
    placement = "recursive" if plan["contract"] == "recursive" else plan["schedule"]
    device = "\n".join([f"#define MX_DEVICE_{placement.upper()}",
                        (SOURCE / "cuda_layout.h").read_text(), host,
                        (SOURCE / "cuda_device.cuh").read_text()])
    (folder / "model.hpp").write_text(host, encoding="utf8")
    (folder / "model.cu").write_text(device, encoding="utf8")
    binary, compiler_log, nvrtc_version = cubin(device, architecture)
    (folder / "device.cubin").write_bytes(binary)
    (folder / "nvrtc.log").write_text(compiler_log, encoding="utf8")
    parts = [",".join(map(str, binary[i:i + 32])) for i in range(0, len(binary), 32)]
    (folder / "cubin.hpp").write_text("static const unsigned char cubin[] = {\n" +
                                    ",\n".join(parts) + "\n};\n", encoding="utf8")
    contract = plan["contract"].upper()
    abi = (SOURCE / "cuda_api.h").read_text(encoding="utf8")
    (folder / "cuda_api.h").write_text(f"#define MX_CUDA_{contract}\n" + abi, encoding="utf8")
    manifest = {k: plan[k] for k in ("contract", "identity", "schedule", "profile", "samples")}
    manifest["nvrtc"] = nvrtc_version
    manifest["compiler"] = compile_host(folder, contract)
    manifest["architecture"] = architecture
    manifest["placements"] = ["device"] if contract == "REPORT" else ["device", "host", "stack"]
    manifest["exports"] = ["report"] if contract == "REPORT" else ["cells"]
    manifest["sha256"] = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("model.cu", "model.hpp", "device.cubin", LIBRARY, CLIENT)
    }
    manifest["source_sha256"] = {
        name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
        for name in ("cuda_build.py", "cuda_api.h", "cuda_cli.cpp", "cuda_runtime.cpp",
                     "cuda_layout.h", "cuda_driver.hpp", "cuda_device.cuh", "cpp.py",
                     "fixture.py", "planner.py")
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest
