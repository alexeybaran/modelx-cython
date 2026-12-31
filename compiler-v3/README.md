# modelx compiler redesign

This directory contains the design, handover and executable checks for a clean rebuild. The [M1 experiment](m1/README.md) is available for local evaluation. Broader production work awaits review. The historical results describe earlier prototypes.

The compiler must run natively on Windows, Linux and macOS with one shared implementation. See the [architecture](ARCHITECTURE.md) and [native checks](DEVELOPMENT.md).

## Which interface should I use?

| Need | Interface | What the caller can do |
|---|---|---|
| Understand a dependency or change a Cell value | Live modelx | Read Cells, trace `precs` and `succs`, and overwrite Cell values |
| Explore the whole model | Ordinary exported Python | Read every valid Cell, including unseen keys and Cells outside reports |
| Run compiled queries | Dense recursive artifact | Call declared Cells with admitted receiver and argument keys, including unseen keys within the declared dimensions |
| Run agreed calculations in batches | Loop-enabled execution | Request only reports selected at preparation, with declared inputs and outputs |

Preparation selects a contract. Only live modelx can inspect dependencies or overwrite Cell values. A loop may call private methods. It never exposes them through a cache, fallback, binding or CLI. A sample can help discover types. A sample-restricted build must publish its narrower Cell inventory and check every admitted axis.

## Start development

Start with the [Claude handover](HANDOVER.md), the [handbook locator](START_CODEX.md#primary-development-instructions), the [M1 work order](M1_PLAN.md) and the [current checkpoint](STATUS.md). The private Compiler Guide 3.0 and the public work order are the primary development instructions. Use the records below for supporting detail.

| Question | Authoritative record |
|---|---|
| What behavior must the compiler preserve? | [Architecture and owner decisions](ARCHITECTURE.md), including [financial integer arithmetic](ARCHITECTURE.md#financial-integer-arithmetic) and [numerical acceptance](ARCHITECTURE.md#numerical-acceptance) |
| What is due and what blocks progress? | [Milestones and measurement protocol](MILESTONES.md) |
| What was authorized for M1? | [Revision 6 authorization](M1_COMPLETION.md) and [historical selection](M1_SCOPE.md) |
| What should I implement and how will it be judged? | [M1 execution plan](M1_PLAN.md) and [formula, configuration and compiler decisions](ARCHITECTURE.md#guide-22-design) |
| What should we take from previous systems? | [Prototype map](PROTOTYPES.md) and [one owner and test per claim](TRANSFER.md) |
| Which revisions should I use? | [Source pins](SOURCE_PINS.md) and the local lock described in the [handover](HANDOVER.md) |
| How do we plan, challenge, run and review? | [Development process](DEVELOPMENT.md), [local setup](START_CODEX.md) and [repository instructions](AGENTS.md) |
| How can I reproduce a check? | [M1 build and runtime](m1/README.md), [gate](gate/README.md), [native client](native/README.md) and [dashboard](native/web/README.md) |
| What did earlier checkpoints recommend? | [Initial M1 checkpoint](history/M1_INITIAL.md), [basis review](history/M1_BASIS.md) and [original M0 assignment](history/M0_ASSIGNMENT.md) |

The plans use `precs` for predecessor tracing. The pinned live Python API exposes `preds()` and `precedents()` alongside `succs()`. Test the actual methods. Deny all these names on prepared artifacts, including any alias.

## Local smoke checks

Use an x64 Visual Studio Developer PowerShell on Windows. Choose a new output folder outside the checkout. See [native delivery](native/README.md) and the [M1 test instructions](m1/README.md) for dependencies.

```powershell
python -B -m unittest discover -s gate -p "test_*.py"
$out = Join-Path $env:TEMP ("mx-native-" + [guid]::NewGuid())
& ./native/check.ps1 $out
node native/web/check.mjs "$out/dashboard"
node native/check-access.mjs $out
```

For a Linux CI worker use the following commands.

Run inside `compiler-v3` on Linux with Bash, Python 3.10+, GCC/G++, OpenMP, binutils and Node.js 22+. These examples need no third-party Python or npm packages.

```bash
set -eu
python3 -B -m unittest discover -s gate
tmp=$(mktemp -d)
bash native/check.sh "$tmp/build"
node native/web/check.mjs "$tmp/build/dashboard"
node native/check-access.mjs "$tmp/build"
# Optional with static GCC libraries
bash native/static-check.sh
# Optional interactive demo, stop with Ctrl+C
node native/web/server.mjs "$tmp/build/dashboard"
```

Open the [local dashboard](http://127.0.0.1:8080). One C client calls the C++ library. A growth change from −1% to +1% moves the total from 136.61 to 310.69. This path runs without Python. The handwritten implementation exposes one fixed report, with a recursive consumer of an internal loop. At M1 replace it with generated code and also exercise the separate recursive interface.

The evidence checker rejects incomplete results against a frozen inventory and distinguishes synthetic fixtures from measurements. Complete reference sources, actual timings and controlled data live separately. The public checks alone do not qualify a milestone.

Use English for all GitHub content, including code comments, docs, reports, commits and review discussions.
