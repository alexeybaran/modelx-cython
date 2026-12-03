# Faster native table reads: four items, one commit each

Round 5, branch `r5/tables-only-fast-reads`, from `r5/tables-only-power-kinds` (a461f03). This is an evaluation
branch. `r5/tables-only` stays at 8d7f6e3. Each item is one commit, so it can be measured and dropped on its own.
Generated values and the errors of missing keys are unchanged.

## Where the cost was

The model session's helper split, one dump of 210 projections:
- **MYGA_US:** `code_ll` 13.23M, `asof_at` 8.98M, `position` 4.97M.
- **RILA_US:** `asof_at` 22.45M, `code_ll` 19.82M, `f64_c` 9.75M, `position` 8.99M.

The causes, from the `-O3` objects of MYGA_US_SECH and VA_US_SECH:
- `code_ll` and `f64_c` are `cdef inline`, but gcc kept one out-of-line copy of each in the class module and called
  it at every read.
- `asof_at` and `position` are imported cdef functions, called through a pointer into the helper module, so gcc can
  never inline them.

## Items

| Commit | Item | Non-test | Test |
|---|---|---:|---:|
| 7b32e59 | (1) `code_ll`: the LEVEL_DENSE offset inline, the LEVEL_SORTED search in `PreparedTable.code_sorted` (not inline); the dense range check unsigned | +27 / −17 | +20 |
| 821bb99 | (2) `X.index.asof(x)` with x a C long long reads `asof_at_ll` (inline, integer); `position` inline; errors raised out of line (`asof_missing`, `position_error`) | +54 / −21 | +28 |
| 818e7ce | (3) one coding of a stable key part per evaluation of the formula (`code_memo`) | +42 / −1 | +41 |
| 9e851df | (4) two-part readers `f64_2`, `i64_2`, `contains_2`, `row_2` | +55 / −7 | +40 / −3 |

Totals: non-test +178 / −46; test +129 / −3.

## Equivalence

**(1) `code_ll`.**
- The dense path is the same expression as before.
- The sorted path is the same search, moved into `code_sorted`. An object level returns −1, as before.
- The range check is now unsigned. Before, `key - first` overflowed for a key near 2**63 when the first label was
  below 0. Callers took the negative code as an absent label only because CPython's `-fno-strict-overflow` makes
  the subtraction wrap. The unsigned check is exact and gives the same result for every key in range.
- `test_int_key_codes_on_every_level_kind` compares `code_ll` with `code_obj` on dense, sorted and text levels,
  including misses and keys of ±2**63.

**(2) asof and position.**
- A C long long argument cannot be NaN, so dropping the NaN test changes nothing.
- The integer search compares the int64 labels as integers. pandas compares them the same way. `asof_at` compared
  them as doubles, which differs from pandas only past 2**53.
- When no label is at or below the argument, `asof_missing` raises what `asof_at` raised: ValueError('cannot
  convert float NaN to integer') under `int()`, and KeyError(nan) as a key.
- The only C long long arguments are a parameter typed `long long` and an int64 literal. `key_facts.is_int` is not
  used, because it also accepts Python-int locals that can exceed int64.
- `position_error` raises the same IndexError text as before.
- The existing keyed-asof use of `asof_at_ll` passes error 1, which is its old KeyError.

**(3) Code memo.**
- A part is stable only if it is one of these (`FrameReads.stable_part`):
  - an int literal;
  - a parameter the formula never binds again;
  - a local with exactly one binding in the formula, that binding a plain assignment with no `for`/`while` among
    its ancestors, read where no comprehension or nested function binds the name again (`formula.loads`, not
    nested).
- Such a name has one value from its assignment on, for the whole evaluation.
- The memo is a C local set to −3 on entry. Every read of the part on the same table and level emits
  `memo if memo != -3 else (memo := code)`. Whichever read runs first fills it, and no read assumes another ran.
- The coding sits in the native branch, so a fallback never fills the memo.
- Parts not proven stable keep their per-read coding: calls, expressions, and parts that need a run-time label test.
- The test covers a shared local, a parameter, a local bound twice and a local bound in a loop (neither shared),
  with misses.
- Not done: sharing the row itself (row_codes and the grid load) between a membership test and a read. That is
  about 30–40 more lines across four emitters, for a few inline instructions per read.

**(4) Two-part readers.**
- `_row_2` is `row_codes` for count 2: the table must have 2 levels, and both codes must be within their level
  sizes. Then it reads the grid or calls `row_search`.
- A miss calls `missing_2`, which builds the two codes and calls `missing_codes`, so the KeyError is the same.
- The probe test compares every `_2` reader with its `_c` reader, on a table with the grid and one without it. It
  covers out-of-range codes, absent combinations and present rows, and checks values, rows, membership, and the
  error's type and arguments.

## Known limits

- **(1)** The offset is inline only for LEVEL_DENSE levels (contiguous int labels). A sparse int level, such as step
  months 0, 12, 24, is searched out of line as before, now through `code_sorted` instead of a larger `code_ll`.
- **(2)** Only a `long long` parameter or an int64 literal takes the integer path. A local proven int by
  `key_facts.is_int` (a range loop variable, for example) still converts to double and calls `asof_at`. Extending
  that needs a proof that the local is a C long long, not a Python int, for Cython. The two-part key
  `T.loc[(k, T.index.asof(t))]` is unchanged.
- **(3)** No calls, attributes or expressions are memoized, only literals and names. For example,
  `surr_charge_year(t)` and `policy_id % 2` are still coded per read.
  - Item-constant parts (`self.policy_id`, zero-argument cells) were already held per item by `hold_code`.
  - A name bound once inside an `if` branch is accepted. On the path where it is unbound, Python raises
    UnboundLocalError at the read before any coding.
- **(4)** Three parts or more still use `_c`. Tables of one part keep `_1`.
- **All four:** what gcc inlines depends on the whole class module's inline budget (below). The gains therefore
  differ by model and must be measured. They cannot be read off this code.

## How to check

- Each item's tests run alone:
  - `modelx_cython/tests/test_prepared_tables.py`: `test_int_key_codes_on_every_level_kind` and
    `test_two_part_readers_equal_the_general_ones`;
  - `integration_tests/test_forms_asof_int_key.py`;
  - `integration_tests/test_forms_key_code_memo.py`.
- The forms tests compare compiled values and error types with live modelx over ids that include misses.
- For the generated code of a text, translate it and search `_mx_classes.py` for `asof_at_ll(`, `_mx_kc_`, `f64_2(`
  and `contains_2(`.
- For what gcc keeps out of line: `nm build/temp*/<pkg>/_mx_classes.o | grep _mx_helper_`, and
  `objdump -d --no-show-raw-insn` for the call sites.

## What gcc still keeps out of line (MYGA_US_SECH, 9e851df, -O3)

- `code_ll`: one copy, 10 call sites. It was 15 before (1).
- `asof_at_ll`: one constprop copy, a direct call within the class module.
- `f64_2`: one copy for 2 of its 5 sites.
- `contains_2` and `position` are fully inlined.

gcc's reason for every remaining site is `--param inline-unit-growth limit reached`: the class module has used its
whole-unit inline budget. Raising that limit for model modules would be one flag in `build.py`. It would affect every
model's code size, compile time and inlining elsewhere, so it is left to the owner.

## Suites

All with the test directories on `PYTHONPATH`, before the CI-command fix (R8b, on `r5/tables-only`):
- **Unit, per commit:** 7b32e59, 821bb99 and 818e7ce each 565 passed, 7 skipped. 9e851df: 567 passed, 7 skipped
  (the parametrised two-part test).
- **Compiled and integration, 9e851df:** 912 passed, 1 skipped, 1 failed. The failure is `test_fuzz_vector_keys`
  (SIGSEGV), as on the base.

The SIGSEGV and the CI-command suites are part of the review fixes on `r5/tables-only` (R8, R8b), which are merged
into this branch afterwards.
