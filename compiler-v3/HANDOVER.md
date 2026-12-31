# Claude handover

Open `compiler-v3` on `codex/compiler-v3-upstream` in the public modelx-cython fork. **M0 is accepted with recorded blockers. M1 is open at Gate 1.** Follow [startup](START_CODEX.md) to locate the private Compiler Guide 3.0 and authorized references. Read the [status](STATUS.md), [M1 work order](M1_PLAN.md), [architecture](ARCHITECTURE.md), and [development process](DEVELOPMENT.md). The local companion handover identifies the actual checkouts, artifact paths, benchmark recipes and independent reviews.

## Where the work lives

| Repository | Responsibility |
|---|---|
| modelx-cython | Compiler design, fixtures, execution contracts, shared planning seams and functional CI. |
| modelx | Live runtime and Python export. Use the upstream pin recorded in [upstream.py](upstream.py). |
| lifelib | Authored models and the model register in `devnotes/compiler-models`. Check the selected source for each mode and precision. |
| modelx-benchmark-toolkit | Local guide, authorized reference restoration, experimental adapters, source locks, workload definitions and private evidence. |

The [source pin index](SOURCE_PINS.md) gives the exact upstream controls, model register and selected prototype commits. The current guide and work order supersede execution instructions archived with the earlier reference kit. An experimental success leaves qualification and rollout subject to owner review.

## What to carry forward

- The MYGA fixture and financial experiment exercised C++ and Cython recursive and report-only routes at one and four workers. Keep the primary reports and the 16-column PoC 7 control distinct. Recursive Cython versus Direct remains blocked. Qualify the changed paths from original inputs with the applicable controls and both clocks.
- The private ISL and PoC 7 integration exercised the 28 fixed SEC report plans. The C++ and Cython throughput tables combine results from several campaigns. Use matched runs for promotion decisions. Retain the earlier failures and verify the distinct PoC 7, device and delivery obligations.
- Both private renderers now consume the same decision for a certified positive-zero tail during checked replay. Whole Life Japan passes with the original model in both backends. Migrate the Cython adapter to a supported emitter hook before production integration. A private model guard changed direct validation and remains an experiment.
- The C++ power-cache lookup rewrite helped Cancer Japan and UK Whole of Life and slowed other products. Keep it experimental. The existing Cython implementation stays within the ISL floor on those two cases.
- Policy-level conditional demand is a proposed planner improvement. Prove that all consumers, including future history reads, permit skipping a region. Test active and inactive cohorts and demanded errors. The model guard only measures the potential of that proposal.

See the [executable checks](m1/README.md), [prototype map](PROTOTYPES.md), and [transfer matrix](TRANSFER.md) for implementation and verification details.

## How to resume

1. Verify the source identities and authorized reference roots before building. Keep inputs, data, generated workers and timings outside public Git.
2. Run the [public smoke checks](README.md#local-smoke-checks) and the [M1 fixture suite](m1/README.md). The workflow includes the pinned upstream suites and portable checks. macOS is separately dispatchable.
3. Follow the active plan for targeted performance checks with scaled books, one and four physical cores, A/A and mirrored pairs. Keep the existing numerical tolerances and the owner-approved DV01 time-zero aggregate rule. A single required throughput loss above 10% against an applicable anchor blocks promotion.
4. Verify both allowed and forbidden operations. Only live modelx traces dependencies and overwrites Cells. Exported Python answers all valid Cell calls. Compiled recursion admits declared Cells and valid dense keys. Loop builds expose preselected reports, including after replay. Rebinding an input location must avoid recompilation.
5. Use the [milestone procedure](DEVELOPMENT.md#operating-procedure-for-each-milestone) for the plan, independent challenge and post-run reviews. Update the private evidence and public status. Ask the owner to review M1 before broad rollout.
