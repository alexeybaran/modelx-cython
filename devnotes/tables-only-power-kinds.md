# Lowered table reads keep their C type for the local-kind passes

Round 5, branch `r5/tables-only-power-kinds`, from the `r5/tables-only` tip `8d7f6e3`. This is built for the owner to
evaluate. It is not on `r5/tables-only`, and whether it is merged is the owner's decision.

## The defect it addresses

DIA_US `guarantee_mths_pricing`, tables-only text. The released text and the tables text both have this line:

    a += (1.0 / m) * v ** ((s - tk) / 12.0) * max(cert, lf)

The released text compiles it to the memoized `_mx_sys._mx_memo_pow`. The tables text leaves it as a power on Python
objects, which costs 1.47 times the released text on the same compiler.

The cause is the loop bound. Only the bound differs between the two texts:

- **Released:** `prem_last = data.premium_last()[idx]`. This is an element of a typed memoryview, which the
  classifier in `powers` proves to be an integer.
- **Tables:** `prem_last = int(keys[len(keys) - 1])`. In the source text, `int()` of an unknown value is unknown. The
  table pass lowers the read to `label_ll(...) if <guard> else _mx_cy.cast(_mx_cy.longlong, <pandas>)`.
  - The classifier knows the cast fallback.
  - It does not know the native branch, a call into the table provider. So the IfExp is unknown.
  - From there `prem_last` is unknown, then `tk` (from range), then the exponent, and the power is declined.

It was not caused by any of these:

- the fallback branch;
- the try/bind blocks of the table pass: a cell that keeps them and has an integer bound memoizes;
- a cell-level exclusion;
- the pass order: with `prepared_tables: False` the text is declined the same way.

The decline is silent at the default log level. It is logged at INFO only, and the admission report shows
`power_memo: false` with no slow-path entry. That is the base behaviour (0cb1cb7). The `power-on-objects-in-loop`
report of the full compiler (c04ca11) is not on this branch.

## The change

| File | Lines | Content |
|---|---:|---|
| `frame_reads.py` | +13 | `READ_C_TYPES`: the C return type of each provider function that returns a value: `f64_1`, `f64_c`, `f64_row` and `field_f64` return `double`; `i64_1`, `i64_c`, `i64_row`, `label_ll`, `max_ll`, `min_ll`, `max_part_ll`, `min_part_ll`, `level_max_ll` and `level_min_ll` return `long long` (as declared in `runtime/_tables.pxd`). `read_c_type(call)` gives that type for a call into the table provider's module alias, `module_name(PROVIDER)`, and None otherwise. |
| `powers.py` | +4 | `_LocalKind._call_kind` classifies such a call by `read_c_type`, as it already does the compiler's own `_mx_cy.cast(<C type>, ...)`. It imports `read_c_type` at module level. |

**Where the map lives.** It lives in `frame_reads`, beside `VALUE_READS`, `PROVIDER` and `CTYPE`, and `powers`
imports one function at module level. There is no import cycle: the module-level imports of `frame_reads` are
`holds`, `native_sources`, `syntax`, `typedefs` and `consts`, and none of them imports `powers`.

- The function names and the module alias belong to the table pass, which emits these calls. A provider function
  added or renamed is then changed in one file.
- The match is on the table provider's own alias, so another native helper module (the numeric caches) is never
  taken for a table read.
- The prototype kept the map in `powers.py`. It was 9 lines but matched any `_mx_helper_*` module, and it repeated
  the table pass's names in the power pass. Matching the exact alias from `powers.py` would need `PROVIDER` and
  `module_name` imported from the table side all the same, at about the same size as this change.
- The coupling that remains is one function, `read_c_type`, imported by `powers`.

## Equivalence

**1. The kind is the C type the generated expression already has.**
- The native branch is a cdef function whose declared return is that type.
- The table pass casts the pandas fallback of a value read to the same type (`_cast(CTYPE[kind], fallback)`).
- If either half is not of the type, the IfExp stays unknown and nothing changes. That covers a fallback without
  the cast, and a read kept boxed for numpy semantics (`i64_box` or `f64_box`, used where the consumer is not
  numpy-neutral).
- With `infer_types` on (the default), Cython already types such a local as that C scalar. The change declares no C
  variable. It only lets the passes that classify locals know what Cython already knows.

**2. Its consumers are the passes that read `formula_local_kinds`.** Each one treats the local exactly as it already
treats a local assigned from a Cell with that C return.

- **powers.** A power with a known base and a floating exponent, flowing into a double sink, becomes
  `_mx_pow`/`_mx_memo_pow`.
  - This is the existing sink argument: the sink is a C double, so a complex result could not be stored, and
    `_mx_pow` raises where Python would give a complex number.
  - It is the same form the released text gets from its array-element bound.
- **ordered_arguments, integer exponent.** In a Cell with a native result, a power whose exponent is a proven
  integer keeps Cython's native power instead of the object operator.
  - The tip already does this for integer parameters and Cells.
  - Examples: `y = 1.05 ** n` and `y = 2 ** (-n)`, with `n = int(<int column read>)`. The values equal live,
    including the negative exponent.
- **ordered_arguments, `int(n)`.** `int(n)` of a proven integer becomes `n`, so arithmetic on it becomes C integer
  arithmetic.
  - The tip already does this for `n = int((last - start) // step)`.
  - The values are int64 column values. C overflow past `2**63 - 1` is the caveat that applies to every C integer
    local, unchanged.
- **space_results.** A proven-double local is a native argument of a held ItemSpace item's Cell.
  - The call takes the existing native arm. It is guarded by the exact receiver type and the cache flag, with the
    unchanged fallback.
  - The local is a C double, so passing it to the method's double parameter is the conversion the generic call
    makes on entry.

**Which reads are unboxed.** Only an unboxed read is classified, so the unboxed reads bound the behaviour change.
In `frame_reads`, a lowered read is `native if guard else _mx_cy.cast(<C type>, pandas)` and is classified, except
in three cases:

- **Value reads boxed for numpy.** A cell value read (`f64_*`/`i64_*`, `.loc[key, col]` or `.at`, a row field) is
  boxed by `FrameReads.numpy_use` when its value reaches a use where a numpy scalar and a C number differ without
  raising. It is then `f64_box`/`i64_box` with an uncast fallback: an object, not classified. Those uses are:
  - `round` or a method of the value;
  - a container;
  - an argument of any call other than `float`, `int`, `bool`, `math.*` or a Cell of the model;
  - the return of a Cell whose result is not a C type;
  - for an `i64` read, a power, unless the read is the base and the exponent an integer literal.

  The value is followed through `+ - * / // %`, unary minus, `abs`/`min`/`max`/`sum`, conditionals and locals. A
  comparison, a truth test, a key part, `float()`/`int()` or a C result ends the use. So `n = T.loc[k, "n"]`
  followed by `1.05 ** n` stays boxed and unchanged, while `n = int(T.loc[k, "n"])` is unboxed.
- **Key labels checked at run time.** A read whose key part is checked at run time to name one label (`_mx_okey_`)
  stays an object, since its pandas branch may be a selection.
- **Reads that are never boxed.** Labels and extrema (`label_ll`, `max_ll`/`min_ll`, `*_part_ll`,
  `level_*_ll`) are never boxed. Their fallback is cast to `long long`.

**C overflow.** A newly classified integer local can now have C integer arithmetic around it: `int(n)` becomes `n`,
and an integer exponent keeps Cython's native power.
- The local itself holds an int64 column value or label, so it is in range.
- An expression on it that leaves the int64 range wraps in C, where Python would give a big integer. Cython's
  `overflowcheck` is off. Examples: `n + 1` at `2**63 - 1`, or `2 ** n` for large `n` in integer arithmetic.
- This is the caveat that already applies on the tip to every proven C integer: integer parameters, integer Cells
  and `int((last - start) // step)`. The change extends it to these locals.
- An `f64` read is never boxed for a power. A negative base with a fractional exponent therefore gives `nan` live
  (numpy), while the compiled code raises: a TypeError storing a complex number on the tip, and `_mx_pow`'s error
  when the power is now lowered. Both raise. This is inherited from the tip's unboxing rule.

**3. Where generated code can change.** Generated code changes only where a local is assigned from an unboxed typed
read and then used in one of:
- the operand of a `**`;
- the argument of `int()`;
- an argument of a held item's Cell.

There is no other change.

## Tests

- `modelx_cython/tests/test_powers.py::test_loop_bound_from_a_lowered_table_read_proves_the_power` (+18 lines). It
  covers:
  - a `label_ll` bound with a cast fallback, which proves the accumulated power;
  - an `f64_1` local as the base, which proves it too;
  - a fallback without the cast, and the same function in another module, which do not.

  It fails on 8d7f6e3.
- `integration_tests/test_forms_power_table_kinds.py` (new, 88 lines). It fails on 8d7f6e3 and passes on this branch.
  - The reproduction: a bound read from the table, with a membership test in the loop. The test asserts
    `power_memo` and the `_mx_memo_pow` line.
  - The ordered_arguments cases above, with the generated lines asserted.
  - The space_results case: `r = float(<double column read>)` passed to `market().rate(t, r)` takes the held native
    call.
  - Values equal live in every case.

## Generated sources of the texts built here

MYGA_US_SECH, VUL_US_SECH and the released MYGA_US_SEC, translated with their specs, are byte-identical to the
8d7f6e3 tip in every generated file, including `_mx_admission.json`. None of them assigns a typed read to a local
used in one of the three places above. The model session builds the 19 texts and DIA with the inline bound.

## Suites

The suites ran on a9fb25e, which has the import inside `_LocalKind._call_kind`.
- **Unit:** 564 passed, 7 skipped. That is the tip's 563 plus the new unit test.
- **Compiled and integration:** 910 passed, 1 skipped, 1 failed. That is the tip's 908 plus the two new tests. The
  failure is the known `test_fuzz_vector_keys` SIGSEGV, as on the tip.

The commit after it moves the import to module level, with no other code change. After that move:
- `test_powers` and `test_ordered_arguments`: 132 passed.
- The new integration tests: 2 passed.
- `powers`, `frame_reads`, `space_results`, `transformer` and `cli` each import first in a fresh interpreter.

## Lines (`git diff --numstat 8d7f6e3`)

- **Non-test:** 17 added, 0 deleted (`frame_reads.py` 13, `powers.py` 4), plus this note.
- **Test:** 106 added, 0 deleted (`test_powers.py` 18, `test_forms_power_table_kinds.py` 88).
