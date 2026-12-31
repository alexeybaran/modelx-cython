# Native delivery smoke test

Run `bash check.sh` on Linux with GCC/G++, OpenMP, binutils and standard shell tools.
The build is serial. The probe runs in a temporary directory and returns nonzero on failure.
To keep the binaries, pass a new directory to the script.

```bash
bash check.sh out
# CLI input consists of worker count, monthly growth, row count, then opening and months per row.
printf '2 0.01 2\n100 3\n500 12\n' | out/forecast
# Each event gives latest selected revision, completing job revision and that job's growth.
printf '1 1 -0.01\n3 3 0.01\n3 2 0.02\n' | out/dashboard
```

On Windows, use an x64 Visual Studio 2022 Developer PowerShell with the C++
Build Tools and the OpenMP redistributable. Pass a new directory for the
installed executables, DLL, and verification outputs. Run from `compiler-v3`.

```powershell
$out = Join-Path $env:TEMP "mx-probe-$PID"
& ./native/check.ps1 $out
node native/web/check.mjs (Join-Path $out 'dashboard.exe')
node native/check-access.mjs $out
```

The Windows check builds the CLI with the fixture embedded and links the C
clients against `mxprobe.dll`. It checks the export and imports with DUMPBIN.
The executables run with only System32 on PATH and load OpenMP from the
app-local `vcomp140.dll`.

This is a loop-enabled artifact with one preselected fee-PV report. Only
`mx_project_v1` is exported. Its declared outputs are per-policy present values.
The dashboard displays their sum. Internal fee values and recursive calls remain
private. Neither dependency tracing nor Cell overwrites are available. The separate
recursive product contract will require a different artifact in M1.

A single C++17 object implements a synthetic model. The forward loop computes a monthly
fee of 1% of the closing balance. A bounded recursive present value method consumes that
same array and discounts by 1.002 per month. The independent C oracle instead sums
`opening × 0.01 × ((1 + growth) / 1.002)^t` for months 1 through the active horizon.
It checks five rows and four scenarios at each of 1, 2, 4 and 8 workers. The tolerance
is `1e-6 + 1e-10 × abs(reference)`. The script compares the CLI rows and displayed sum too.

The C11 event consumer uses the C ABI in `mx.h`. It simulates out-of-order
completions on a fixed book. Every successful response carries its revision.
Only the current revision is displayed. On Linux, the C11 clients link to
`libmxprobe.so.1`, and all three programs run with an empty executable search
path. The Linux script inspects ELF symbols and runtime dependencies. Delivery
requires normal Linux runtime libraries including libgomp.

The synchronous call borrows disjoint, valid buffers until return. The caller publishes
them after success. A private scratch array prevents failed calls from changing the
result. This fixture accepts up to 1,024 rows, 0–120 months, 1–8 workers and finite
growth above −1. Its single-worker path bypasses OpenMP. Eight is a per-request cap.
A production host needs an aggregate worker budget across concurrent requests.

The fixture is handwritten. The first compiler milestone must replace the implementation
behind the ABI with generated code and keep the oracle independent. Production dashboards,
asynchronous cancellation, production data adapters, GPU execution, isolation on a
Python-free image and performance qualification remain separate tests.

The browser example is under [web/](web/README.md). This synthetic fixture has only five rows. Eight OpenMP team members in a correctness check do not demonstrate useful eight-core scaling. Use the full books for performance.

Optional on Linux with static GCC libraries, run `bash static-check.sh`. It verifies the statically linked CLI has no ELF NEEDED entries and agrees with the ordinary CLI on five rows. A libgomp warning about glibc and dlopen is possible. No target offload is requested. Verify every supported runtime image separately.
