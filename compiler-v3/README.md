# modelx compiler redesign

This directory contains the design, handover and executable checks for a clean rebuild. Production compiler implementation starts after reference qualification. The historical results describe earlier prototypes.

## Which interface should I use?

| Need | Interface | What the caller can do |
|---|---|---|
| Understand a dependency or change a Cell value | Live modelx | Read Cells, trace `precs` and `succs`, and overwrite Cell values |
| Inspect arbitrary model results quickly | Recursive execution | Request any Cell on the resolved model at valid keys, including intermediate Cells absent from all reports and samples |
| Run agreed calculations in batches | Loop-enabled execution | Request only reports selected at preparation, with declared inputs and outputs |

Both execution contracts work in memory or as exported artifacts. Neither exposes dependency tracing or Cell value overwrites. A loop-enabled report may call recursive methods internally. Those methods and cached intermediates remain private. Compiler sample profiling is optional and cannot change the caller's rights.

## Start development

1. Read the [architecture and twenty design principles](ARCHITECTURE.md).
2. Review the [milestones, reference implementations and 90% performance floor](MILESTONES.md).
3. Set up [development, delegation and independent review](DEVELOPMENT.md).
4. Open the [first local Codex assignment](START_CODEX.md) and the [project instructions](AGENTS.md).
5. Run the [evidence checker](gate/README.md), [native report example](native/README.md) and [dashboard](native/web/README.md).

## Local smoke checks

Run inside `compiler-v3` on Linux with Bash, Python 3.10+, GCC/G++, OpenMP, binutils and Node.js 22+. These examples need no third-party Python or npm packages.

```bash
set -eu
python3 -B gate/test_check.py
tmp=$(mktemp -d)
bash native/check.sh "$tmp/build"
node native/web/check.mjs "$tmp/build/dashboard"
# Optional with static GCC libraries
bash native/static-check.sh
# Optional interactive demo, stop with Ctrl+C
node native/web/server.mjs "$tmp/build/dashboard"
```

Open the [local dashboard](http://127.0.0.1:8080). One C client calls the C++ library. A growth change from −1% to +1% moves the total from 136.61 to 310.69. This path runs without Python. The handwritten implementation exposes one fixed report, with a recursive consumer of an internal loop. At M1 replace it with generated code and also exercise the separate recursive interface.

The evidence checker rejects incomplete results against a frozen inventory and distinguishes synthetic fixtures from measurements. Complete reference sources, actual timings and controlled data live separately. The public checks alone do not qualify a milestone.

Use English for all GitHub content, including code comments, docs, reports, commits and review discussions.
