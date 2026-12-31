# Local setup and resumption

Open the public project with the working directory set to `compiler-v3`. Read the [project index](README.md#start-development), [current checkpoint](STATUS.md) and [repository instructions](AGENTS.md). Check the authorized milestone and the latest reviewed evidence before making changes. On this laptop use native Windows processes, PowerShell, x64 MSVC and CUDA. Record the actual toolchain and power state. Keep historical measurements separate from newly adapted builds.

## Primary development instructions

Read the private **Compiler Guide 3.0** and the [M1 execution plan](M1_PLAN.md) before substantive development. Use the handbook for project decisions, prototype recipes and evidence. Use the public plan for the current sequence and the [checkpoint](STATUS.md) for the actual state. The owner’s approved scope and gates remain controlling. Older guides, the initial assignment and earlier plans preserve provenance. Where a historical selection conflicts with current instructions, preserve it for replay and use the current selection for new work.

Run this from the public `compiler-v3` directory in PowerShell. An explicit `MX_COMPILER_GUIDE` must be the absolute path of the authorized handbook file. Otherwise use the sibling toolkit. This is separate from the reference restoration directory.

```powershell
$guide = $env:MX_COMPILER_GUIDE
if ([string]::IsNullOrWhiteSpace($guide)) {
    $siblings = Split-Path -Parent (Resolve-Path ..).Path
    $guide = Join-Path $siblings 'modelx-benchmark-toolkit/compiler-v3/integration/COMPILER_GUIDE.md'
}
if (-not [IO.Path]::IsPathFullyQualified($guide) -or -not (Test-Path -LiteralPath $guide -PathType Leaf)) {
    throw 'Locate the authorized Compiler Guide 3.0 or set MX_COMPILER_GUIDE to its absolute filename.'
}
$handbook = Get-Content -LiteralPath $guide -Raw -Encoding utf8
if ($handbook -notmatch '(?m)^\*\*Guide 3\.0 · ' -or $handbook -notmatch '(?m)^## Appendix B\. Complete historical SEC recipes') {
    throw 'Verify the current complete handbook before substantive compiler work.'
}
Get-FileHash -LiteralPath $guide
$handbook
Get-Content -LiteralPath .\M1_PLAN.md -Encoding utf8
```

Record the actual handbook hash with the work order. Do not substitute an old HTML edition or copy private content into public Git. If unavailable, keep substantive compiler changes and qualification on hold. Public documentation, installation and self-contained smoke tests remain usable.

## References

Use a separate local checkout of the authorized reference project. Set `MX_REFERENCES` to the absolute directory containing its `restore.sh`, `trees.json` and `coverage.py`. Read its private README. If the variable is unset, check for those three files in an authorized sibling checkout. An ambiguous or incomplete source leaves the affected claim blocked. Never guess a baseline.

Keep the reference checkout, restored trees, models, generated builds, host records and measurements outside public Git. Run the [smoke checks](README.md#local-smoke-checks) from the public project. Follow the private instructions for the protected controls.

## Resume

Use the [milestone process](DEVELOPMENT.md#operating-procedure-for-each-milestone). Reconcile the selection and its private ledger, verify pinned dependencies and resume incomplete work by ID. Preserve failed attempts. The [original assignment](history/M0_ASSIGNMENT.md) is historical. Only the owner can authorize the next milestone, a changed gate or publication.
